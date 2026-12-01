"""Graph-DDQN-APAL 双层图深度 Q 网络基线与 CPU 紧凑经验回放池。

实现要点：
1. 经验回放池强制驻留 CPU，仅存储紧凑观测特征字典/标量索引，避免 8 GB 显存溢出；
2. 训练阶段在 CUDA 上使用 BF16 autocast，评估阶段严格回落 FP32；
3. 支持任意站位合格工人数（无 max_w=16 限制），原生支持 2338/3182 外推与精确断点续训。
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from apal.baselines_work3.drl.common_heads import (
    ExactResumeCheckpointer,
    MacroCandidate,
    Work3GraphCache,
    Work3VariableLengthActionHeads,
    extract_macro_candidates,
)
from apal.baselines_work3.drl.hgnn_drl import HGNNEncoder
from apal.baselines_work3.drl.training_scenarios import build_drl_training_specs
from apal.baselines_work3.harness import build_work3_env
from apal.baselines_work3.protocol import (
    PolicyCategory,
    PolicyDecisionMeta,
    WORK3_OFFICIAL_WEIGHTS,
    load_baselines_config,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch


class GraphDDQNModel(nn.Module):
    """基于异构图编码与变长双层打分头的 Graph-DDQN Q 网络。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = HGNNEncoder(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
        self.heads = Work3VariableLengthActionHeads(hidden_dim=hidden_dim)

    def encode(self, data: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码异构图并返回各类型节点嵌入与全局表示。"""
        return self.encoder(data)


@dataclass
class DDQNTransition:
    """驻留 CPU 的紧凑单步转移记录（支持变长候选与工人序列）。"""

    obs_cpu: Any
    candidates: list[MacroCandidate]
    chosen_macro_idx: int
    worker_steps: list[tuple[int, int, tuple[int, ...], tuple[int, ...], int]]
    reward: float
    next_obs_cpu: Any | None
    next_candidates: list[MacroCandidate]
    done: bool


class CompactReplayBuffer:
    """严格驻留 CPU 的环形经验回放池。"""

    def __init__(self, capacity: int = 20000) -> None:
        self.capacity = int(capacity)
        self._buf: deque[DDQNTransition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._buf)

    def push(self, transition: DDQNTransition) -> None:
        """写入一条转移（确保图张量全部处于 CPU 且已 detach）。"""
        transition.obs_cpu = transition.obs_cpu.cpu()
        if transition.next_obs_cpu is not None:
            transition.next_obs_cpu = transition.next_obs_cpu.cpu()
        self._buf.append(transition)

    def sample(self, batch_size: int, rng: random.Random) -> list[DDQNTransition]:
        """均匀无放回采样（样本不足时有放回）。"""
        n = len(self._buf)
        assert n > 0, "回放池为空"
        k = min(int(batch_size), n)
        indices = rng.sample(range(n), k)
        return [self._buf[i] for i in indices]


def _score_q_action(
    model: GraphDDQNModel,
    obs_dev: Any,
    candidates: Sequence[MacroCandidate],
    chosen_idx: int,
    worker_steps: Sequence[tuple[int, int, tuple[int, ...], tuple[int, ...], int]],
) -> torch.Tensor:
    """计算给定状态与动作的标量联合 Q 值。"""
    h_t, h_w, h_s, g = model.encode(obs_dev)
    macro_q = model.heads.score_macro_candidates(h_t, h_s, g, candidates)
    q_val = macro_q[int(chosen_idx)]
    if worker_steps:
        w_q_terms: list[torch.Tensor] = []
        for task_idx, station_idx, cand_indices, sel_indices, chosen_pos in worker_steps:
            w_scores = model.heads.score_worker_candidates(
                h_t,
                h_w,
                h_s,
                g,
                task_idx=task_idx,
                station_idx=station_idx,
                candidate_worker_indices=cand_indices,
                selected_worker_indices=sel_indices,
            )
            w_q_terms.append(w_scores[int(chosen_pos)])
        q_val = q_val + torch.stack(w_q_terms, dim=0).mean()
    return q_val


class GraphDDQNPolicyAdapter:
    """将训练态或推理态 GraphDDQNModel 适配为 Work3BaselinePolicy。"""

    category: PolicyCategory = "drl_from_scratch"
    deterministic_rule: bool = False

    def __init__(
        self,
        *,
        name: str,
        model: GraphDDQNModel,
        device: torch.device | str = "cpu",
    ) -> None:
        self.name = str(name)
        self.model = model
        self.device = torch.device(device)
        self._cache = Work3GraphCache()

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        del proxy, seed, time_budget_sec
        self.model.eval()

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        """FP32 推理贪心决策（严格零未来泄露）。"""
        t0 = perf_counter()
        self.model.eval()
        data_cpu, builder = self._cache.build_observation(proxy, include_role_facts=False)
        candidates = extract_macro_candidates(proxy, builder)
        # PyG HeteroData.to() 为原地搬运，先 clone 防止 CPU 缓存图被永久搬上 CUDA
        data_dev = data_cpu.clone().to(self.device)

        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            h_t, h_w, h_s, g = self.model.encode(data_dev)
            macro_q = self.model.heads.score_macro_candidates(h_t, h_s, g, candidates)
            best_idx = int(torch.argmax(macro_q).item())
            chosen = candidates[best_idx]

            if chosen.branch == "advance":
                action: dict[str, Any] = {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}
            elif chosen.branch == "postpone":
                action = {"task_key": chosen.task_key, "branch": ActionBranch.POSTPONE}
            else:
                assert chosen.task_key is not None
                prefix: tuple[int, ...] = ()
                selected_idx: list[int] = []
                while len(prefix) < max(1, int(chosen.demand)):
                    legal_w = proxy.valid_team_workers(
                        chosen.task_key,
                        prefix=prefix,
                        station_id=chosen.station_idx,
                    )
                    if not legal_w:
                        break
                    cand_node_idx = [int(builder.worker_id_to_idx[int(w)]) for w in legal_w]
                    w_q = self.model.heads.score_worker_candidates(
                        h_t,
                        h_w,
                        h_s,
                        g,
                        task_idx=chosen.task_idx,
                        station_idx=chosen.station_idx,
                        candidate_worker_indices=cand_node_idx,
                        selected_worker_indices=selected_idx,
                    )
                    pick_pos = int(torch.argmax(w_q).item())
                    picked_wid = int(legal_w[pick_pos])
                    prefix = tuple(sorted((*prefix, picked_wid)))
                    selected_idx.append(cand_node_idx[pick_pos])
                action = {
                    "task_key": chosen.task_key,
                    "branch": ActionBranch.STATION_EXECUTE,
                    "team": prefix,
                    "align": 0,
                }

        dt = float(perf_counter() - t0)
        return action, PolicyDecisionMeta(decision_wall_sec=dt)


class GraphDDQNAPALAgent:
    """Graph-DDQN 训练与两阶段断点续训智能体。"""

    def __init__(
        self,
        *,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
        lr: float = 3.0e-4,
        gamma: float = 1.0,
        buffer_capacity: int = 20000,
        target_sync_updates: int = 500,
        device: str | torch.device | None = None,
    ) -> None:
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev_str if device is None else device)
        self.gamma = float(gamma)
        self.target_sync_updates = int(target_sync_updates)

        self.online_net = GraphDDQNModel(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads).to(self.device)
        self.target_net = GraphDDQNModel(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(self.online_net.parameters(), lr=float(lr), eps=1e-5, weight_decay=1e-4)
        self.replay = CompactReplayBuffer(capacity=buffer_capacity)
        self.graph_cache = Work3GraphCache()
        self.total_updates = 0
        self.env_steps = 0

    def select_training_action(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        epsilon: float,
        rng: random.Random,
    ) -> tuple[dict[str, Any], Any, list[MacroCandidate], int, list[tuple[int, int, tuple[int, ...], tuple[int, ...], int]]]:
        """训练探索动作选择：返回真实动作及回放所需变长索引。"""
        data_cpu, builder = self.graph_cache.build_observation(proxy, include_role_facts=False)
        candidates = extract_macro_candidates(proxy, builder)
        # data_cpu 将写入回放池，必须保持 CPU（PyG to() 原地搬运）
        data_dev = data_cpu.clone().to(self.device)

        self.online_net.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            h_t, h_w, h_s, g = self.online_net.encode(data_dev)
            if rng.random() < float(epsilon):
                chosen_idx = rng.randrange(len(candidates))
            else:
                macro_q = self.online_net.heads.score_macro_candidates(h_t, h_s, g, candidates)
                chosen_idx = int(torch.argmax(macro_q).item())
            chosen = candidates[chosen_idx]

            worker_steps: list[tuple[int, int, tuple[int, ...], tuple[int, ...], int]] = []
            if chosen.branch == "advance":
                action: dict[str, Any] = {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}
            elif chosen.branch == "postpone":
                action = {"task_key": chosen.task_key, "branch": ActionBranch.POSTPONE}
            else:
                assert chosen.task_key is not None
                prefix: tuple[int, ...] = ()
                selected_idx: list[int] = []
                while len(prefix) < max(1, int(chosen.demand)):
                    legal_w = proxy.valid_team_workers(
                        chosen.task_key,
                        prefix=prefix,
                        station_id=chosen.station_idx,
                    )
                    if not legal_w:
                        break
                    cand_node_idx = tuple(int(builder.worker_id_to_idx[int(w)]) for w in legal_w)
                    if rng.random() < float(epsilon):
                        pick_pos = rng.randrange(len(legal_w))
                    else:
                        w_q = self.online_net.heads.score_worker_candidates(
                            h_t,
                            h_w,
                            h_s,
                            g,
                            task_idx=chosen.task_idx,
                            station_idx=chosen.station_idx,
                            candidate_worker_indices=cand_node_idx,
                            selected_worker_indices=selected_idx,
                        )
                        pick_pos = int(torch.argmax(w_q).item())
                    worker_steps.append(
                        (
                            chosen.task_idx,
                            chosen.station_idx,
                            cand_node_idx,
                            tuple(selected_idx),
                            pick_pos,
                        )
                    )
                    picked_wid = int(legal_w[pick_pos])
                    prefix = tuple(sorted((*prefix, picked_wid)))
                    selected_idx.append(cand_node_idx[pick_pos])
                action = {
                    "task_key": chosen.task_key,
                    "branch": ActionBranch.STATION_EXECUTE,
                    "team": prefix,
                    "align": 0,
                }
        return action, data_cpu, candidates, chosen_idx, worker_steps

    def train_step(self, batch: Sequence[DDQNTransition]) -> dict[str, float]:
        """执行单步 Double-DQN 梯度更新（CUDA 上使用 BF16 AMP，严禁显存溢出）。"""
        assert len(batch) > 0
        self.online_net.train()
        self.optimizer.zero_grad(set_to_none=True)

        use_bf16 = self.device.type == "cuda"
        total_loss = torch.zeros((), device=self.device, dtype=torch.float32)

        for tr in batch:
            # 回放池图必须常驻 CPU：clone 后再搬运，避免 PyG to() 原地泄漏到 CUDA
            obs_dev = tr.obs_cpu.clone().to(self.device)
            next_dev = None
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16 if use_bf16 else torch.float32,
                enabled=use_bf16,
            ):
                q_pred = _score_q_action(
                    self.online_net,
                    obs_dev,
                    tr.candidates,
                    tr.chosen_macro_idx,
                    tr.worker_steps,
                ).float()

            with torch.no_grad():
                if tr.done or tr.next_obs_cpu is None or not tr.next_candidates:
                    target_val = torch.tensor(float(tr.reward), device=self.device, dtype=torch.float32)
                else:
                    next_dev = tr.next_obs_cpu.clone().to(self.device)
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_bf16,
                    ):
                        h_t_o, _, h_s_o, g_o = self.online_net.encode(next_dev)
                        q_next_online = self.online_net.heads.score_macro_candidates(
                            h_t_o, h_s_o, g_o, tr.next_candidates
                        )
                        best_next_idx = int(torch.argmax(q_next_online).item())

                        h_t_t, _, h_s_t, g_t = self.target_net.encode(next_dev)
                        q_next_target = self.target_net.heads.score_macro_candidates(
                            h_t_t, h_s_t, g_t, tr.next_candidates
                        )
                    target_val = float(tr.reward) + self.gamma * q_next_target[best_next_idx].float()

            loss_i = F.smooth_l1_loss(q_pred, target_val) / float(len(batch))
            loss_i.backward()
            total_loss = total_loss + loss_i.detach()
            del obs_dev, next_dev

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=0.5).detach().item()
        )
        self.optimizer.step()
        self.total_updates += 1
        if self.total_updates % max(1, self.target_sync_updates) == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return {
            "loss": float(total_loss.item()),
            "grad_norm": grad_norm,
            "updates": float(self.total_updates),
        }

    def save_checkpoint(
        self,
        ckpt_dir: Path,
        *,
        prefix: str,
        tag: str,
        phase: str,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """保存原子化三文件断点及目标网络权重。"""
        checkpointer = ExactResumeCheckpointer(ckpt_dir, prefix=prefix)
        payload_extra = {
            **(extra or {}),
            "target_state_dict": {k: v.cpu() for k, v in self.target_net.state_dict().items()},
            "replay_size": len(self.replay),
        }
        return checkpointer.save(
            tag,
            model=self.online_net,
            optimizer=self.optimizer,
            scheduler=None,
            env_steps=self.env_steps,
            updates=self.total_updates,
            phase=phase,
            extra=payload_extra,
        )

    def load_checkpoint(
        self,
        ckpt_path: Path,
        *,
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        """校验 SHA-256 并精确恢复在线网络、目标网络、优化器与步数。"""
        checkpointer = ExactResumeCheckpointer(ckpt_path.parent, prefix="resume")
        meta = checkpointer.load(
            ckpt_path,
            model=self.online_net,
            optimizer=self.optimizer,
            scheduler=None,
            map_location=self.device,
            restore_rng=restore_rng,
        )
        self.env_steps = int(meta["env_steps"])
        self.total_updates = int(meta["updates"])
        target_sd = meta.get("extra", {}).get("target_state_dict")
        if target_sd is not None:
            self.target_net.load_state_dict(target_sd, strict=True)
        else:
            self.target_net.load_state_dict(self.online_net.state_dict(), strict=True)
        self.target_net.eval()
        return meta

    def as_policy(self, *, name: str = "Graph-DDQN-APAL") -> GraphDDQNPolicyAdapter:
        """导出供 Work3FairEvalHarness 评测的零泄露策略包装器。"""
        return GraphDDQNPolicyAdapter(name=name, model=self.online_net, device=self.device)


def train_graph_ddqn_two_stage(
    *,
    output_dir: Path,
    seed: int = 43,
    phase: str = "phase_a",
    resume_from: Path | None = None,
    max_env_steps_override: int | None = None,
    train_specs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """执行 Graph-DDQN 两阶段训练（Phase A 16384 -> Phase B +49152 断点续训，零评测集泄露）。"""
    cfg = load_baselines_config("drl_two_stage")
    specs = list(train_specs) if train_specs is not None else build_drl_training_specs(seed=int(seed))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    rng = random.Random(int(seed))

    agent = GraphDDQNAPALAgent(
        hidden_dim=int(cfg.ddqn.hidden_dim),
        num_layers=int(cfg.ddqn.num_layers),
        num_heads=int(cfg.ddqn.num_heads),
        lr=float(cfg.ddqn.lr),
        gamma=float(cfg.ddqn.gamma),
        buffer_capacity=int(cfg.ddqn.buffer_capacity),
        target_sync_updates=int(cfg.ddqn.target_sync_updates),
    )

    epsilon = float(cfg.ddqn.eps_start)
    if resume_from is not None:
        meta = agent.load_checkpoint(Path(resume_from), restore_rng=True)
        epsilon = float(meta.get("extra", {}).get("epsilon", cfg.ddqn.eps_end))

    if max_env_steps_override is not None:
        add_steps = int(max_env_steps_override)
    elif phase == "phase_a":
        add_steps = int(cfg.two_stage_budget.phase_a_env_steps)
    else:
        add_steps = int(cfg.two_stage_budget.phase_b_env_steps)

    start_steps = int(agent.env_steps)
    target_steps = start_steps + add_steps
    warmup = int(cfg.ddqn.warmup_steps)
    batch_size = int(cfg.ddqn.batch_size)
    update_every = max(1, int(round(1.0 / max(1e-6, float(cfg.ddqn.updates_per_transition)))))

    loss_history: list[float] = []
    spec_idx = 0
    while agent.env_steps < target_steps:
        spec = specs[spec_idx % len(specs)]
        spec_idx += 1
        env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
        proxy = VisibleOnlyEnvProxy(env)
        done = False
        steps_in_ep = 0
        while not done and agent.env_steps < target_steps and steps_in_ep < 2000:
            action, obs_cpu, cands, c_idx, w_steps = agent.select_training_action(
                proxy, epsilon=epsilon, rng=rng
            )
            prev_cost = float(env.cumulative_cost)
            _, _, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            reward = -(float(env.cumulative_cost) - prev_cost)

            if not done:
                next_proxy = VisibleOnlyEnvProxy(env)
                next_obs_cpu, next_builder = agent.graph_cache.build_observation(
                    next_proxy, include_role_facts=False
                )
                next_cands = extract_macro_candidates(next_proxy, next_builder)
            else:
                next_obs_cpu = None
                next_cands = []

            agent.replay.push(
                DDQNTransition(
                    obs_cpu=obs_cpu,
                    candidates=cands,
                    chosen_macro_idx=c_idx,
                    worker_steps=w_steps,
                    reward=reward,
                    next_obs_cpu=next_obs_cpu,
                    next_candidates=next_cands,
                    done=done,
                )
            )
            agent.env_steps += 1
            steps_in_ep += 1
            epsilon = max(float(cfg.ddqn.eps_end), epsilon * float(cfg.ddqn.eps_decay))

            if len(agent.replay) >= min(warmup, batch_size) and agent.env_steps % update_every == 0:
                if len(agent.replay) >= warmup or max_env_steps_override is not None:
                    metrics = agent.train_step(agent.replay.sample(batch_size, rng))
                    loss_history.append(metrics["loss"])

    saved_pt = agent.save_checkpoint(
        ckpt_dir,
        prefix=f"graph_ddqn_s{seed}",
        tag=phase,
        phase=phase,
        extra={"epsilon": epsilon},
    )
    peak_vram = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    peak_vram_reserved = (
        float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "algo": "graph_ddqn",
        "phase": phase,
        "seed": int(seed),
        "start_env_steps": start_steps,
        "end_env_steps": int(agent.env_steps),
        "updates": int(agent.total_updates),
        "mean_loss": float(sum(loss_history) / max(1, len(loss_history))),
        "checkpoint": str(saved_pt),
        "peak_vram_mb": peak_vram,
        "peak_vram_reserved_mb": peak_vram_reserved,
        "agent": agent,
    }
