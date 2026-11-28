"""工作三外部 DRL 共享变长动作头、图构建缓存与断点精确续训管理器。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.models.work3.graph_builder import GRAPH_FEATURE_DIMS, MultiAircraftGraphBuilder
from apal.utils.work3.multi_aircraft_baseline import MultiAircraftBaseline

WORK3_NODE_DIMS: dict[str, int] = dict(GRAPH_FEATURE_DIMS)


class Work3GraphCache:
    """按基线 JSON 路径缓存静态 MultiAircraftGraphBuilder，避免重复构建静态图骨架。"""

    def __init__(self) -> None:
        self._builders: dict[Path, MultiAircraftGraphBuilder] = {}

    def get_builder(self, proxy: VisibleOnlyEnvProxy) -> MultiAircraftGraphBuilder:
        """返回与当前环境匹配的 MultiAircraftGraphBuilder。"""
        base_path = proxy.baseline_json_path.resolve()
        builder = self._builders.get(base_path)
        if builder is None:
            baseline = MultiAircraftBaseline.load_from_json(base_path)
            builder = MultiAircraftGraphBuilder(baseline=baseline, config=None)
            self._builders[base_path] = builder
        return builder

    def build_observation(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        include_role_facts: bool = False,
    ) -> tuple[Any, MultiAircraftGraphBuilder]:
        """仅基于 VisibleOnlyEnvProxy 构造零未来泄露异构图与当前建造器。"""
        builder = self.get_builder(proxy)
        data = proxy.build_graph_observation(builder, include_role_facts=include_role_facts)
        assert "task" in data.node_types and "worker" in data.node_types and "station" in data.node_types
        return data, builder


@dataclass(frozen=True)
class MacroCandidate:
    """工作三宏观动作候选项描述（纯变量长度，无节点数上限）。"""

    branch: str  # "execute" | "postpone" | "advance"
    task_key: str | None
    task_idx: int
    station_idx: int
    demand: int = 0


def extract_macro_candidates(
    proxy: VisibleOnlyEnvProxy,
    builder: MultiAircraftGraphBuilder,
) -> list[MacroCandidate]:
    """根据当前可见环境候选与掩码生成完整合法宏观动作列表。"""
    candidates: list[MacroCandidate] = []
    raw_cands = proxy.get_candidates_with_masks()
    for task_state, (can_exec, can_postpone) in raw_cands:
        t_idx = int(builder.task_key_to_idx[task_state.task_key])
        s_idx = int(task_state.current_station)
        dem = int(task_state.demand)
        if can_exec:
            candidates.append(
                MacroCandidate(
                    branch="execute",
                    task_key=str(task_state.task_key),
                    task_idx=t_idx,
                    station_idx=s_idx,
                    demand=dem,
                )
            )
        if can_postpone:
            candidates.append(
                MacroCandidate(
                    branch="postpone",
                    task_key=str(task_state.task_key),
                    task_idx=t_idx,
                    station_idx=s_idx,
                    demand=dem,
                )
            )
    if proxy.advance_available():
        candidates.append(
            MacroCandidate(
                branch="advance",
                task_key=None,
                task_idx=-1,
                station_idx=-1,
                demand=0,
            )
        )
    assert len(candidates) > 0, "当前状态下合法宏观候选列表为空"
    return candidates


class Work3VariableLengthActionHeads(nn.Module):
    """维度无关的双层变长动作打分头（宏观动作 + 自回归变长工人指针 + 状态价值）。

    关键保证：
    - 严禁依赖固定 N_t、固定站点数或 max_w=16 截断；
    - 对任意规模合法工人列表（如 24、64 人）直接按候选工人节点切片打分；
    - 所有张量变形通过显式 shape 断言与 einops 约束。
    """

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        # 宏观执行打分: concat([h_t, h_s, g]) -> 3 * D
        self.execute_head = nn.Sequential(
            nn.Linear(3 * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )
        # 宏观延迟打分: concat([h_t, h_s, g]) -> 3 * D
        self.postpone_head = nn.Sequential(
            nn.Linear(3 * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )
        # 宏观推进时间线打分: concat([g, s_mean]) -> 2 * D
        self.advance_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )
        # 变长选人查询与打分头: concat([h_t, h_s, g, selected_mean]) -> 4 * D
        self.worker_query_proj = nn.Linear(4 * self.hidden_dim, self.hidden_dim)
        self.worker_key_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.worker_pair_mlp = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )
        # 状态价值估计头: g -> 1
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def score_macro_candidates(
        self,
        h_task: torch.Tensor,
        h_station: torch.Tensor,
        g: torch.Tensor,
        candidates: Sequence[MacroCandidate],
    ) -> torch.Tensor:
        """为全部合法宏观动作打分，返回 [M] 对数尺度 logits。"""
        assert h_task.ndim == 2 and h_task.shape[1] == self.hidden_dim
        assert h_station.ndim == 2 and h_station.shape[1] == self.hidden_dim
        assert g.shape == (1, self.hidden_dim)
        assert len(candidates) > 0

        dev = h_task.device
        dtype = h_task.dtype
        g_vec = g[0]  # [D]
        s_mean = h_station.mean(dim=0)  # [D]

        exec_indices: list[int] = []
        exec_tasks: list[int] = []
        exec_stations: list[int] = []
        post_indices: list[int] = []
        post_tasks: list[int] = []
        post_stations: list[int] = []
        adv_indices: list[int] = []

        for idx, cand in enumerate(candidates):
            if cand.branch == "execute":
                exec_indices.append(idx)
                exec_tasks.append(cand.task_idx)
                exec_stations.append(cand.station_idx)
            elif cand.branch == "postpone":
                post_indices.append(idx)
                post_tasks.append(cand.task_idx)
                post_stations.append(cand.station_idx)
            elif cand.branch == "advance":
                adv_indices.append(idx)
            else:
                raise ValueError(f"未知宏观动作分支: {cand.branch}")

        logits = torch.zeros(len(candidates), device=dev, dtype=torch.float32)
        if exec_indices:
            t_emb = h_task[torch.as_tensor(exec_tasks, device=dev, dtype=torch.long)]  # [M_e, D]
            s_emb = h_station[torch.as_tensor(exec_stations, device=dev, dtype=torch.long)]  # [M_e, D]
            g_exp = g_vec.unsqueeze(0).expand(len(exec_indices), self.hidden_dim)  # [M_e, D]
            feat_e = torch.cat([t_emb, s_emb, g_exp], dim=-1)  # [M_e, 3D]
            sc_e = rearrange(self.execute_head(feat_e), "m 1 -> m").float()
            logits[torch.as_tensor(exec_indices, device=dev, dtype=torch.long)] = sc_e

        if post_indices:
            t_emb = h_task[torch.as_tensor(post_tasks, device=dev, dtype=torch.long)]  # [M_p, D]
            s_emb = h_station[torch.as_tensor(post_stations, device=dev, dtype=torch.long)]  # [M_p, D]
            g_exp = g_vec.unsqueeze(0).expand(len(post_indices), self.hidden_dim)  # [M_p, D]
            feat_p = torch.cat([t_emb, s_emb, g_exp], dim=-1)  # [M_p, 3D]
            sc_p = rearrange(self.postpone_head(feat_p), "m 1 -> m").float()
            logits[torch.as_tensor(post_indices, device=dev, dtype=torch.long)] = sc_p

        if adv_indices:
            adv_feat = torch.cat([g_vec, s_mean], dim=-1).unsqueeze(0)  # [1, 2D]
            adv_score = self.advance_head(adv_feat)[0, 0].float()
            logits[torch.as_tensor(adv_indices, device=dev, dtype=torch.long)] = adv_score

        assert logits.shape == (len(candidates),)
        return logits

    def score_worker_candidates(
        self,
        h_task: torch.Tensor,
        h_worker: torch.Tensor,
        h_station: torch.Tensor,
        g: torch.Tensor,
        *,
        task_idx: int,
        station_idx: int,
        candidate_worker_indices: Sequence[int],
        selected_worker_indices: Sequence[int] = (),
    ) -> torch.Tensor:
        """在任意长度候选工人索引集合上计算 logits，返回 [K]（严禁 max_w 截断）。"""
        assert h_task.ndim == 2 and h_worker.ndim == 2 and h_station.ndim == 2
        assert g.shape == (1, self.hidden_dim)
        assert len(candidate_worker_indices) > 0

        dev = h_worker.device
        t_emb = h_task[int(task_idx)]  # [D]
        s_emb = h_station[int(station_idx)]  # [D]
        g_vec = g[0]  # [D]
        if selected_worker_indices:
            sel_t = torch.as_tensor(list(selected_worker_indices), device=dev, dtype=torch.long)
            sel_emb = h_worker[sel_t].mean(dim=0)  # [D]
        else:
            sel_emb = torch.zeros_like(t_emb)  # [D]

        q_in = torch.cat([t_emb, s_emb, g_vec, sel_emb], dim=-1).unsqueeze(0)  # [1, 4D]
        query = self.worker_query_proj(q_in)  # [1, D]

        cand_t = torch.as_tensor(list(candidate_worker_indices), device=dev, dtype=torch.long)
        w_cand = h_worker[cand_t]  # [K, D]
        keys = self.worker_key_proj(w_cand)  # [K, D]
        attn_term = torch.matmul(keys, query.squeeze(0)) / math.sqrt(float(self.hidden_dim))  # [K]
        q_expand = query.expand(w_cand.shape[0], self.hidden_dim)  # [K, D]
        mlp_term = rearrange(self.worker_pair_mlp(torch.cat([w_cand, q_expand], dim=-1)), "k 1 -> k")
        logits = attn_term + mlp_term
        assert logits.shape == (len(candidate_worker_indices),)
        return logits

    def estimate_value(self, g: torch.Tensor) -> torch.Tensor:
        """从全局图表示 [1, D] 估计标量状态价值 []。"""
        assert g.shape == (1, self.hidden_dim)
        return self.value_head(g)[0, 0]


class ExactResumeCheckpointer:
    """原子化三文件检查点读写器（.pt + .json + .sha256），确保 Phase A -> Phase B 无缝续训。"""

    def __init__(self, ckpt_dir: Path, prefix: str) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = str(prefix)

    def paths(self, tag: str) -> tuple[Path, Path, Path]:
        """返回指定 tag 对应的 (.pt, .json, .sha256) 路径三元组。"""
        stem = f"{self.prefix}_{tag}"
        return (
            self.ckpt_dir / f"{stem}.pt",
            self.ckpt_dir / f"{stem}.json",
            self.ckpt_dir / f"{stem}.sha256",
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _capture_rng() -> dict[str, Any]:
        rng: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng["torch_cuda"] = torch.cuda.get_rng_state_all()
        return rng

    @staticmethod
    def _restore_rng(rng: Mapping[str, Any]) -> None:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch_cpu"].detach().cpu().to(torch.uint8))
        if torch.cuda.is_available() and "torch_cuda" in rng:
            torch.cuda.set_rng_state_all([t.detach().cpu().to(torch.uint8) for t in rng["torch_cuda"]])

    def save(
        self,
        tag: str,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler: Any | None = None,
        env_steps: int,
        updates: int,
        phase: str,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """原子写入检查点及 SHA-256 校验文件。"""
        pt_path, json_path, sha_path = self.paths(tag)
        tmp_pt = pt_path.with_suffix(".pt.tmp")
        tmp_json = json_path.with_suffix(".json.tmp")
        tmp_sha = sha_path.with_suffix(".sha256.tmp")

        payload: dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "rng_state": self._capture_rng(),
            "env_steps": int(env_steps),
            "updates": int(updates),
            "phase": str(phase),
            "extra": dict(extra or {}),
        }
        torch.save(payload, tmp_pt)
        os.replace(tmp_pt, pt_path)

        digest = self._sha256(pt_path)

        def _json_safe(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return f"<Tensor shape={tuple(obj.shape)} dtype={obj.dtype}>"
            if isinstance(obj, dict):
                return {str(k): _json_safe(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_json_safe(v) for v in obj]
            if isinstance(obj, (int, float, str, bool)) or obj is None:
                return obj
            return str(obj)

        meta = {
            "tag": tag,
            "phase": str(phase),
            "env_steps": int(env_steps),
            "updates": int(updates),
            "pt_sha256": digest,
            "extra": _json_safe(dict(extra or {})),
        }
        tmp_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_json, json_path)

        tmp_sha.write_text(f"{digest}  {pt_path.name}\n", encoding="utf-8")
        os.replace(tmp_sha, sha_path)
        return pt_path

    def load(
        self,
        pt_or_tag: Path | str,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        """校验 SHA-256 后加载模型、优化器、调度器与 RNG 状态。"""
        if isinstance(pt_or_tag, Path) or Path(str(pt_or_tag)).suffix == ".pt":
            pt_path = Path(pt_or_tag)
            sha_path = pt_path.with_suffix(".sha256")
        else:
            pt_path, _, sha_path = self.paths(str(pt_or_tag))

        assert pt_path.is_file(), f"检查点文件不存在: {pt_path}"
        if sha_path.is_file():
            expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
            actual_sha = self._sha256(pt_path)
            assert actual_sha == expected_sha, f"检查点 SHA-256 校验失败: {pt_path}"

        payload = torch.load(pt_path, map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if restore_rng and "rng_state" in payload:
            self._restore_rng(payload["rng_state"])
        return {
            "env_steps": int(payload["env_steps"]),
            "updates": int(payload["updates"]),
            "phase": str(payload["phase"]),
            "extra": dict(payload.get("extra", {})),
            "pt_path": str(pt_path),
        }
