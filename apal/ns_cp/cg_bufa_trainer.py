"""From-Scratch CG-BUFA 训练框架与强端到端对标（E2E-PPO-Tuned / E2E-PCGrad-PPO）。

严格遵守工程与学术红线：
1. 100% 复用未修改的 ActorCriticWork3(condition_queries=True, query_injection_scope="worker") 随机初始化；
2. 零测试集泄露：训练情景严格复用 build_drl_training_specs；
3. 防 PyG 原地 .to() 显存泄漏：所有缓冲图常驻 CPU，送 GPU 前一律 .clone().to(device)；
4. 全程双显存口径记录（peak_vram_allocated_mb + peak_vram_reserved_mb）与完整断点续训。
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from apal.baselines_work3.drl.training_scenarios import build_drl_training_specs
from apal.baselines_work3.harness import build_work3_env
from apal.baselines_work3.protocol import (
    WORK3_OFFICIAL_WEIGHTS,
    configure_rtx4060_runtime,
    lock_all_seeds,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, TaskStatus
from apal.models.work3.actor_critic import ActorCriticWork3
from apal.ns_cp.apal_plugin import APALConstraintPlugin
from apal.ns_cp.meta import NSCPInterface
from apal.utils.work3.objective_evaluator import evaluate_trajectory_objective

TrainMode = Literal["cg_bufa", "e2e_ppo_tuned", "e2e_pcgrad_ppo"]
VALID_TRAIN_MODES: tuple[str, ...] = ("cg_bufa", "e2e_ppo_tuned", "e2e_pcgrad_ppo")

# ActorCriticWork3 顶层子模块四分组映射（严禁修改 actor_critic.py）
_ENCODER_PREFIXES: frozenset[str] = frozenset({"graph_encoder", "encoder"})
_UPPER_PREFIXES: frozenset[str] = frozenset(
    {"task_graph_proj", "hierarchical_task_fusion", "task_score_fc", "task_proj", "window_task"}
)
_LOWER_QUERY_PREFIXES: frozenset[str] = frozenset(
    {
        "query_worker_score",
        "query_alignment_score",
        "query_branch_score",
    }
)
_LOWER_PREFIXES: frozenset[str] = frozenset(
    {
        "worker_score_fc",
        "worker_graph_score",
        "query_worker_score",
        "query_alignment_score",
        "branch_head",
        "query_branch_score",
        "align_head",
        "window_advance",
    }
)


@dataclass
class CGBUFAConfig:
    """From-Scratch CG-BUFA 及 E2E 对标统一超参配置。"""

    mode: TrainMode = "cg_bufa"
    seed: int = 43
    total_env_steps: int = 16384
    stage1_ratio: float = 0.25
    stage1_max_steps: int = 1536
    lr: float = 3e-4
    reg_lambda: float = 1e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    potential_shaping_coef: float = 0.0
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef_start: float = 0.02
    ent_coef_end: float = 0.002
    grounding_coef_stage1: float = 2.0
    grounding_coef_stage2: float = 0.5
    task_grounding_coef_stage2: float = 0.50
    stage1_query_lr: float = 0.08
    stage1_query_lr_min: float = 0.005
    stage1_grounding_epochs: int = 16
    stage1_upper_temp: float = 1.50
    stage2_warmup_updates: int = 10
    stage2_min_lr_ratio: float = 0.2
    val_every_steps: int = 8192
    rollout_steps: int = 256
    ppo_epochs: int = 4
    minibatch_size: int = 32
    micro_batch_size: int = 8
    save_every_steps: int = 4096
    max_grad_norm: float = 0.50
    use_bf16: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_TRAIN_MODES:
            raise ValueError(f"不支持的训练模式 {self.mode!r}，可选 {VALID_TRAIN_MODES}")
        if int(self.total_env_steps) < 1:
            raise ValueError("total_env_steps 必须为正整数")
        if not (0.0 <= float(self.stage1_ratio) <= 1.0):
            raise ValueError("stage1_ratio 必须在 [0, 1] 内")
        if int(self.stage1_max_steps) < 0:
            raise ValueError("stage1_max_steps 不得为负")
        if not (0.0 < float(self.gamma) <= 1.0):
            raise ValueError("gamma 必须在 (0, 1] 内")
        if float(self.potential_shaping_coef) < 0.0:
            raise ValueError("potential_shaping_coef 不得为负")
        if float(self.reg_lambda) < 0.0:
            raise ValueError("reg_lambda 不得为负")
        if float(self.task_grounding_coef_stage2) < 0.0:
            raise ValueError("task_grounding_coef_stage2 不得为负")
        if float(self.stage1_query_lr) <= 0.0:
            raise ValueError("stage1_query_lr 必须为正数")
        if not (0.0 < float(self.stage1_query_lr_min) <= float(self.stage1_query_lr)):
            raise ValueError("stage1_query_lr_min 必须落在 (0, stage1_query_lr] 内")
        if int(self.stage1_grounding_epochs) < 1:
            raise ValueError("stage1_grounding_epochs 必须为正整数")
        if int(self.micro_batch_size) < 1:
            raise ValueError("micro_batch_size 必须为正整数")
        if int(self.save_every_steps) < 0:
            raise ValueError("save_every_steps 不得为负")
        if not (0.0 < float(self.stage2_min_lr_ratio) <= 1.0):
            raise ValueError("stage2_min_lr_ratio 必须落在 (0, 1] 内")
        if int(self.val_every_steps) < 0:
            raise ValueError("val_every_steps 不得为负")


def split_actor_param_groups(actor: ActorCriticWork3) -> dict[str, list[nn.Parameter]]:
    """将 ActorCriticWork3 全部可训练参数无漏无重地划分为 encoder / upper / lower / critic 四组。"""
    groups: dict[str, list[nn.Parameter]] = {
        "encoder": [],
        "upper": [],
        "lower": [],
        "critic": [],
    }
    seen_ids: set[int] = set()
    for name, param in actor.named_parameters():
        pid = id(param)
        assert pid not in seen_ids, f"检测到重复参数引用: {name}"
        seen_ids.add(pid)
        top = name.split(".")[0]
        if top in _ENCODER_PREFIXES:
            groups["encoder"].append(param)
        elif top in _UPPER_PREFIXES:
            groups["upper"].append(param)
        elif top in _LOWER_PREFIXES:
            groups["lower"].append(param)
        else:
            groups["critic"].append(param)

    all_params = list(actor.parameters())
    grouped_count = sum(len(v) for v in groups.values())
    assert grouped_count == len(all_params), (
        f"参数分组数量不匹配: grouped={grouped_count} vs total={len(all_params)}"
    )
    assert all(len(v) > 0 for v in groups.values()), (
        f"存在空参数分组: { {k: len(v) for k, v in groups.items()} }"
    )
    return groups


def pcgrad_project(
    g_upper: torch.Tensor,
    g_lower: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """双向 PCGrad 冲突梯度投影（当 <g_upper, g_lower> < 0 时严格消除冲突分量）。

    Returns:
        (merged_grad, projected_upper, raw_cosine)
    """
    assert g_upper.shape == g_lower.shape and g_upper.ndim == 1
    dot = torch.dot(g_upper, g_lower)
    nu = g_upper.norm().clamp_min(eps)
    nl = g_lower.norm().clamp_min(eps)
    cosine = float((dot / (nu * nl)).detach().item())

    gu_proj = g_upper.clone()
    gl_proj = g_lower.clone()
    if float(dot.item()) < 0.0:
        gu_proj = gu_proj - (dot / (nl * nl)) * g_lower
        gl_proj = gl_proj - (dot / (nu * nu)) * g_upper
    return gu_proj + gl_proj, gu_proj, cosine


class _RunningRewardRMS:
    """轻量在线奖励标准化器（Welford 稳定方差估计，支持断点序列化）。"""

    def __init__(self, eps: float = 1e-4) -> None:
        self.mean: float = 0.0
        self.var: float = 1.0
        self.count: float = eps

    def update(self, values: Sequence[float]) -> None:
        if not values:
            return
        arr = np.asarray(values, dtype=np.float64)
        b_mean = float(arr.mean())
        b_var = float(arr.var())
        b_count = float(arr.size)
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * b_count / tot
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + (delta * delta) * self.count * b_count / tot
        self.mean = new_mean
        self.var = max(1e-6, m2 / tot)
        self.count = tot

    def normalize(self, reward: float) -> float:
        return float(np.clip(reward / math.sqrt(self.var + 1e-8), -10.0, 10.0))

    def state_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict[str, float]) -> None:
        self.mean = float(d["mean"])
        self.var = float(d["var"])
        self.count = float(d["count"])


@dataclass
class _RolloutItem:
    """单步 CPU 轨迹记录（graph_snapshot 与条件特征严禁常驻 CUDA）。"""

    state_feat_cpu: torch.Tensor
    time_feat_cpu: torch.Tensor
    record_cpu: dict[str, Any]
    old_log_prob_total: float
    old_log_prob_lower: float
    old_log_prob_upper: float
    old_value: float
    reward_norm: float
    reward_raw: float
    reward_shaped: float
    done: bool
    target_branch: int | None
    frontier_worker_indices: tuple[int, ...]
    frontier_worker_steps: tuple[
        tuple[tuple[int, ...], tuple[int, ...], torch.Tensor, tuple[bool, ...]],
        ...,
    ]
    frontier_matched: bool | None
    advantage: float = 0.0
    returns: float = 0.0


def _compute_makespan_potential(proxy: VisibleOnlyEnvProxy) -> float:
    """严格零未来泄露的只读完工下界势能函数 Phi(s) = -lb / max(h0, 1e-3)。

    仅访问 proxy.state_readonly（当前时刻、已排/在制/已完工任务已知时刻与已揭示 material_ready_time）
    与 proxy.static_cache.remaining_cp_work（静态关键路径剩余尾长）。
    """
    state = proxy.state_readonly
    now = float(state.current_time)
    h0 = max(float(proxy.h0), 1e-3)
    cp_tails = proxy.static_cache.remaining_cp_work
    lb = now

    for tk, task in state.tasks.items():
        status = task.status
        if status == TaskStatus.COMPLETED:
            if task.actual_end is not None:
                lb = max(lb, float(task.actual_end))
        elif status in (TaskStatus.RUNNING, TaskStatus.RESERVED):
            start_t = task.actual_start if task.actual_start is not None else task.scheduled_start
            dur = (
                task.execution_duration
                if task.execution_duration is not None
                else (task.standard_duration if task.standard_duration is not None else task.duration)
            )
            if start_t is not None:
                lb = max(lb, float(start_t) + max(0.0, float(dur)))
        else:
            # UNREADY / READY / POSTPONED 未排任务：已知最早可开工时刻 + 静态剩余关键路径尾长
            est_start = max(now, float(task.material_ready_time))
            lb = max(lb, est_start + max(0.0, float(cp_tails.get(tk, 0.0))))

    phi = float(-lb / h0)
    assert math.isfinite(phi), f"势能函数产生非有限值: phi={phi}, lb={lb}, h0={h0}"
    return phi


def _flatten_grads(
    grads: Sequence[torch.Tensor | None],
    params: Sequence[nn.Parameter],
    device: torch.device,
) -> torch.Tensor:
    parts = [
        g.detach().reshape(-1).float()
        if g is not None
        else torch.zeros(p.numel(), dtype=torch.float32, device=device)
        for g, p in zip(grads, params, strict=True)
    ]
    return torch.cat(parts) if parts else torch.zeros(1, dtype=torch.float32, device=device)


def _unflatten_add_grad(flat: torch.Tensor, params: Sequence[nn.Parameter]) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        chunk = flat[offset : offset + n].view_as(p).to(dtype=p.dtype)
        offset += n
        if p.grad is None:
            p.grad = chunk.clone()
        else:
            p.grad.add_(chunk)


def _record_to_device_safe(rec_cpu: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """将 CPU 采样记录浅拷贝并安全搬运图快照到目标设备（严格 clone().to()，绝不原地修改 CPU 缓冲）。"""
    out = dict(rec_cpu)
    gs = rec_cpu.get("graph_snapshot")
    if gs is not None:
        out["graph_snapshot"] = gs.clone().to(device)
    return out


class CGBUFATrainer:
    """From-Scratch CG-BUFA 与 E2E-PPO-Tuned / E2E-PCGrad-PPO 统一训练器。"""

    def __init__(
        self,
        config: CGBUFAConfig,
        *,
        out_dir: Path,
        device: str | torch.device | None = None,
        train_specs: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        self.config = config
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.out_dir / "train_metrics.jsonl"

        configure_rtx4060_runtime(vram_fraction=0.85)
        lock_all_seeds(int(config.seed), deterministic_torch=True)

        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev_str if device is None else device)
        self.use_bf16 = bool(config.use_bf16) and self.device.type == "cuda"

        # 100% From-Scratch 随机初始化（绝不加载 C43 权重，绝不修改 actor_critic.py）
        self.actor = ActorCriticWork3(
            condition_queries=True,
            query_feature_injection=True,
            query_injection_scope="worker",
        ).to(self.device)
        self.param_groups = split_actor_param_groups(self.actor)

        # 保存初始随机权重锚点（供 Stage 2 Regenerative Regularization 抗塑性丧失使用）
        self.init_params: dict[str, torch.Tensor] = {
            name: p.detach().clone().to(self.device) for name, p in self.actor.named_parameters()
        }

        self.nscp = NSCPInterface(APALConstraintPlugin())
        self.specs = (
            list(train_specs)
            if train_specs is not None
            else build_drl_training_specs(seed=int(config.seed))
        )
        self.reward_rms = _RunningRewardRMS()

        self.env_steps: int = 0
        self.updates: int = 0
        self.stage2_updates: int = 0
        self._spec_idx: int = 0
        self._spec_epoch: int = 0
        self._spec_order: list[int] = self._build_spec_order(epoch=0)
        self._current_stage: int = 1 if config.mode == "cg_bufa" else 2
        self._completed_ep_rewards: list[float] = []
        self.best_val_j: float = float("inf")
        self.best_checkpoint_path: str | None = None

        self.optimizer = self._build_optimizer(stage=self._current_stage)
        self._apply_stage_freeze(stage=self._current_stage)

    def _build_spec_order(self, epoch: int) -> list[int]:
        """按确定性种子分规模打乱并轮流交错混合，消除连续同规模切换导致的价值尖峰。"""
        n = len(self.specs)
        if n <= 1:
            return list(range(n))
        rng = random.Random(int(self.config.seed) * 10007 + int(epoch) * 7919 + 31)
        by_scale: dict[str, list[int]] = {}
        for idx, spec in enumerate(self.specs):
            scale = str(spec.get("dataset_scale", "default"))
            by_scale.setdefault(scale, []).append(idx)
        buckets: list[list[int]] = []
        for scale in sorted(by_scale.keys()):
            idxs = list(by_scale[scale])
            rng.shuffle(idxs)
            buckets.append(idxs)
        rng.shuffle(buckets)
        interleaved: list[int] = []
        max_len = max(len(b) for b in buckets)
        for pos in range(max_len):
            for b in buckets:
                if pos < len(b):
                    interleaved.append(b[pos])
        return interleaved

    def _next_spec(self) -> dict[str, Any]:
        """按确定性交错打乱序列取出下一个训练场景，每满一轮自动重排。"""
        n = len(self.specs)
        if self._spec_idx >= n or len(self._spec_order) != n:
            self._spec_epoch += 1
            self._spec_order = self._build_spec_order(epoch=self._spec_epoch)
            self._spec_idx = 0
        idx = self._spec_order[self._spec_idx]
        self._spec_idx += 1
        return self.specs[idx]

    @property
    def stage1_end_steps(self) -> int:
        if self.config.mode != "cg_bufa":
            return 0
        raw = int(round(self.config.total_env_steps * self.config.stage1_ratio))
        if int(self.config.stage1_max_steps) > 0:
            return min(raw, int(self.config.stage1_max_steps))
        return raw

    def _split_lower_query_and_mlp(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """将 lower 参数无漏无重拆分为物理日历投影组 lower_query 与神经网络隐层组 lower_mlp。"""
        lower_ids = {id(p) for p in self.param_groups["lower"]}
        lower_query: list[nn.Parameter] = []
        lower_mlp: list[nn.Parameter] = []
        for name, param in self.actor.named_parameters():
            if id(param) not in lower_ids:
                continue
            if name.split(".")[0] in _LOWER_QUERY_PREFIXES:
                lower_query.append(param)
            else:
                lower_mlp.append(param)
        assert len(lower_query) > 0 and len(lower_mlp) > 0
        assert len(lower_query) + len(lower_mlp) == len(self.param_groups["lower"])
        return lower_query, lower_mlp

    def _build_optimizer(self, *, stage: int) -> torch.optim.AdamW:
        lr = float(self.config.lr)
        if self.config.mode == "cg_bufa" and stage == 1:
            # Stage 1 纯净 NS-CP 物理接地：物理投影层按量纲匹配快尺度 stage1_query_lr，其余三组冻结
            lower_query, lower_mlp = self._split_lower_query_and_mlp()
            pg = [
                {"name": "upper", "params": self.param_groups["upper"], "lr": lr, "weight_decay": 0.0},
                {"name": "encoder", "params": self.param_groups["encoder"], "lr": lr, "weight_decay": 0.0},
                {
                    "name": "lower_query",
                    "params": lower_query,
                    "lr": float(self.config.stage1_query_lr),
                    "weight_decay": 0.0,
                },
                {"name": "lower_mlp", "params": lower_mlp, "lr": 5.0 * lr, "weight_decay": 0.0},
                {"name": "critic", "params": self.param_groups["critic"], "lr": lr, "weight_decay": 0.0},
            ]
        elif self.config.mode == "cg_bufa" and stage == 2:
            # Stage 2 双时间尺度联合微调：lower_query 保持 0.01 且零衰减，防止物理投影被拉回
            lower_query, lower_mlp = self._split_lower_query_and_mlp()
            pg = [
                {"name": "upper", "params": self.param_groups["upper"], "lr": lr, "weight_decay": 0.0},
                {"name": "encoder", "params": self.param_groups["encoder"], "lr": 0.5 * lr, "weight_decay": 0.0},
                {"name": "lower_query", "params": lower_query, "lr": 0.01, "weight_decay": 0.0},
                {"name": "lower_mlp", "params": lower_mlp, "lr": 0.5 * lr, "weight_decay": 0.0},
                {"name": "critic", "params": self.param_groups["critic"], "lr": lr, "weight_decay": 0.0},
            ]
        else:
            pg = [
                {"name": "upper", "params": self.param_groups["upper"], "lr": lr},
                {"name": "encoder", "params": self.param_groups["encoder"], "lr": lr},
                {"name": "lower", "params": self.param_groups["lower"], "lr": lr},
                {"name": "critic", "params": self.param_groups["critic"], "lr": lr},
            ]
        return torch.optim.AdamW(pg, eps=1e-5, weight_decay=0.0)

    def _apply_stage_freeze(self, *, stage: int) -> None:
        self._current_stage = int(stage)
        pure_stage1 = self.config.mode == "cg_bufa" and stage == 1
        for grp_name in ("upper", "encoder", "critic"):
            for p in self.param_groups[grp_name]:
                p.requires_grad_(not pure_stage1)
                if pure_stage1:
                    p.grad = None
        for p in self.param_groups["lower"]:
            p.requires_grad_(True)

    def _maybe_transition_to_stage2(self) -> None:
        if (
            self.config.mode == "cg_bufa"
            and self._current_stage == 1
            and self.env_steps >= self.stage1_end_steps
        ):
            self._apply_stage_freeze(stage=2)
            # 切换 Stage 2 时以双时间尺度重建优化器，避免 Stage 1 动量污染刚解冻的 upper_params
            self.optimizer = self._build_optimizer(stage=2)
            self.stage2_updates = 0

    def _update_stage1_query_lr(self, *, progress: float) -> float:
        """Stage 1 内对物理日历投影组 lower_query 施加平滑余弦退火（0.08 -> 0.005），防 qwn 超调。"""
        if self.config.mode != "cg_bufa" or self._current_stage != 1:
            return float(self.config.stage1_query_lr)
        p = min(1.0, max(0.0, float(progress)))
        lr_max = float(self.config.stage1_query_lr)
        lr_min = float(self.config.stage1_query_lr_min)
        cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * p))
        for group in self.optimizer.param_groups:
            if str(group.get("name", "")) == "lower_query":
                group["lr"] = cur_lr
        return cur_lr

    def _update_stage2_warmup_lr(self) -> None:
        if self.config.mode != "cg_bufa" or self._current_stage != 2:
            return
        warmup = max(1, int(self.config.stage2_warmup_updates))
        warmup_scale = min(1.0, float(self.stage2_updates + 1) / float(warmup))
        s1 = self.stage1_end_steps
        s2_total = max(1, int(self.config.total_env_steps) - s1)
        p2 = min(1.0, max(0.0, float(self.env_steps - s1) / float(s2_total)))
        min_ratio = float(self.config.stage2_min_lr_ratio)
        decay = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * p2))
        base_lr = float(self.config.lr)
        mults = {"upper": 1.0, "encoder": 0.5, "lower_mlp": 0.5, "lower": 0.5, "critic": 1.0}
        for group in self.optimizer.param_groups:
            name = str(group.get("name", "upper"))
            if name == "lower_query":
                group["lr"] = 0.01 * decay
                continue
            group["lr"] = base_lr * mults.get(name, 1.0) * (
                warmup_scale * decay if name == "upper" else decay
            )

    def _current_ent_coef(self) -> float:
        progress = min(1.0, float(self.env_steps) / float(max(1, self.config.total_env_steps)))
        return float(
            self.config.ent_coef_start
            + progress * (self.config.ent_coef_end - self.config.ent_coef_start)
        )

    def _current_grounding_coef(self) -> float:
        if self.config.mode != "cg_bufa":
            return 0.0
        if self._current_stage == 1:
            return float(self.config.grounding_coef_stage1)
        s1 = self.stage1_end_steps
        rem = max(1, self.config.total_env_steps - s1)
        p2 = min(1.0, max(0.0, float(self.env_steps - s1) / float(rem)))
        # Stage 2 线性衰减，既防底层遗忘又不限制全局长程优化
        return float(self.config.grounding_coef_stage2 * (1.0 - 0.5 * p2))

    def compute_regenerative_loss(self) -> torch.Tensor:
        """Regenerative Regularization：reg_lambda * sum(||p - p_init||_2^2)，跳过物理日历投影层 lower_query。"""
        if float(self.config.reg_lambda) <= 0.0:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        reg = torch.zeros((), device=self.device, dtype=torch.float32)
        for name, p in self.actor.named_parameters():
            if not p.requires_grad or name.split(".")[0] in _LOWER_QUERY_PREFIXES:
                continue
            anchor = self.init_params[name]
            reg = reg + torch.sum((p - anchor) ** 2)
        return float(self.config.reg_lambda) * reg

    def _sample_action_stage_aware(
        self,
        snap: Any,
        *,
        upper_temp: float,
    ) -> tuple[dict[str, Any], float, float, dict[str, Any], float, float]:
        """复用原生 select_snapshot；Stage 1 通过临时前向 hook 对 task_score_fc 施加温度探索（零改 actor_critic.py）。"""
        hook = None
        if upper_temp > 1.0 + 1e-6:
            inv_t = 1.0 / float(upper_temp)
            hook = self.actor.task_score_fc.register_forward_hook(
                lambda _m, _inp, out: out * inv_t
            )
        try:
            with torch.no_grad():
                act, total_lp, val, rec = self.actor.select_snapshot(snap, deterministic=False)
        finally:
            if hook is not None:
                hook.remove()

        assert act is not None
        with torch.no_grad():
            # 立刻将 rec 内图快照克隆回 CPU（彻底杜绝任何 CUDA 残留）
            if rec.get("graph_snapshot") is not None:
                rec["graph_snapshot"] = rec["graph_snapshot"].clone().cpu()
            # 仅 e2e_pcgrad_ppo 需要拆解旧策略的 upper/lower 分量对数概率；
            # cg_bufa 与 e2e_ppo_tuned 直接复用 select_snapshot 的 total_lp，省去第二遍冗余图编码
            if self.config.mode == "e2e_pcgrad_ppo":
                rec_dev = _record_to_device_safe(rec, self.device)
                _, _, _, comps = self.actor.evaluate_action_log_probs(
                    snap.state_features.unsqueeze(0),
                    snap.time_features.unsqueeze(0),
                    [rec_dev],
                    return_components=True,
                )
                del rec_dev
                parts = comps[0]
                lp_upper = float(parts.get("task", torch.zeros((), device=self.device)).item())
                lp_lower = float(
                    (
                        parts.get("branch", torch.zeros((), device=self.device))
                        + parts.get("team", torch.zeros((), device=self.device))
                        + parts.get("align", torch.zeros((), device=self.device))
                    ).item()
                )
            else:
                lp_upper = 0.0
                lp_lower = 0.0
            return act, float(total_lp), float(val), rec, lp_upper, lp_lower

    def collect_rollout(self, num_steps: int) -> list[_RolloutItem]:
        """在 build_drl_training_specs 开放训练集上采集轨迹（全程 lazy_worker_only=True，零测试泄露）。"""
        self.actor.eval()
        items: list[_RolloutItem] = []
        shaped_rewards_batch: list[float] = []
        upper_temp = self.config.stage1_upper_temp if (self.config.mode == "cg_bufa" and self._current_stage == 1) else 1.0
        shaping_coef = float(self.config.potential_shaping_coef)
        gamma = float(self.config.gamma)
        max_w = int(self.actor.max_station_workers)
        need_worker_steps = self.config.mode == "cg_bufa"

        while len(items) < int(num_steps):
            spec = self._next_spec()
            env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
            proxy = VisibleOnlyEnvProxy(env)
            done = False
            ep_steps = 0
            ep_raw_ret = 0.0

            while not done and len(items) < int(num_steps) and ep_steps < 2000:
                phi_prev = _compute_makespan_potential(proxy) if shaping_coef > 0.0 else 0.0
                snap = proxy.build_model_snapshot(
                    self.actor, allow_postpone=True, lazy_worker_only=True
                )
                act, total_lp, val, rec, lp_upper, lp_lower = self._sample_action_stage_aware(
                    snap, upper_temp=upper_temp
                )

                # 计算 NS-CP 全序列条件前沿物理接地目标（直接复用 snap.query_tables[task_idx]，零重复 completions()）
                target_branch: int | None = None
                frontier_w_indices: tuple[int, ...] = ()
                frontier_w_steps: tuple[
                    tuple[tuple[int, ...], tuple[int, ...], torch.Tensor, tuple[bool, ...]],
                    ...,
                ] = ()
                frontier_matched: bool | None = None
                if rec.get("action_type") == "schedule" and rec.get("task_key"):
                    tk = str(rec["task_key"])
                    can_res = bool(rec.get("can_reserve", True))
                    target_branch = 0 if can_res else 1
                    if rec.get("branch") == int(ActionBranch.STATION_EXECUTE) and can_res:
                        t_idx = int(rec.get("task_idx", -1))
                        q_tables = getattr(snap, "query_tables", ())
                        cached_tbl = (
                            q_tables[t_idx] if (q_tables and 0 <= t_idx < len(q_tables)) else None
                        )
                        proj = self.nscp.project_frontier(
                            proxy, tk, lazy=True, cached_table=cached_tbl
                        )
                        st_wids = tuple(int(w) for w in rec.get("station_worker_ids", ()))
                        if proj.best_team and st_wids:
                            idx_map = {w: idx for idx, w in enumerate(st_wids)}
                            # 按 st_wids 索引顺序固定排列目标班组，保证多人条件前缀确定可复现
                            target_team = tuple(
                                sorted(
                                    (int(w) for w in proj.best_team if int(w) in idx_map),
                                    key=lambda w: idx_map[w],
                                )
                            )
                            frontier_w_indices = tuple(idx_map[w] for w in target_team)
                            chosen_team = tuple(int(w) for w in rec.get("chosen_team", ()))
                            frontier_matched = set(chosen_team) == set(proj.best_team)

                            if need_worker_steps:
                                steps_buf: list[
                                    tuple[tuple[int, ...], tuple[int, ...], torch.Tensor, tuple[bool, ...]]
                                ] = []
                                for step_idx in range(len(target_team)):
                                    prefix_wids = target_team[:step_idx]
                                    prefix_indices = tuple(idx_map[w] for w in prefix_wids)
                                    rem_indices = tuple(idx_map[w] for w in target_team[step_idx:])
                                    raw_feat_s = (
                                        proj.raw_table.worker_features(
                                            st_wids,
                                            prefix_wids,
                                            float(snap.current_time),
                                            float(snap.h0),
                                            max_w,
                                        )
                                        .detach()
                                        .cpu()
                                        .clone()
                                    )
                                    valid_wids = set(proxy.valid_team_workers(tk, prefix_wids))
                                    valid_mask_s = tuple(
                                        (i < len(st_wids) and st_wids[i] in valid_wids)
                                        for i in range(max_w)
                                    )
                                    steps_buf.append(
                                        (prefix_indices, rem_indices, raw_feat_s, valid_mask_s)
                                    )
                                frontier_w_steps = tuple(steps_buf)

                prev_cost = float(env.cumulative_cost)
                _, _, terminated, truncated, _ = env.step(act)
                done = bool(terminated or truncated)
                raw_r = -(float(env.cumulative_cost) - prev_cost)
                ep_raw_ret += raw_r
                if shaping_coef > 0.0:
                    phi_next = _compute_makespan_potential(proxy)
                    shaped_r = raw_r + shaping_coef * (gamma * phi_next - phi_prev)
                else:
                    shaped_r = raw_r
                shaped_rewards_batch.append(shaped_r)

                items.append(
                    _RolloutItem(
                        state_feat_cpu=snap.state_features.detach().cpu().clone(),
                        time_feat_cpu=snap.time_features.detach().cpu().clone(),
                        record_cpu=rec,
                        old_log_prob_total=total_lp,
                        old_log_prob_lower=lp_lower,
                        old_log_prob_upper=lp_upper,
                        old_value=val,
                        reward_norm=0.0,
                        reward_raw=raw_r,
                        reward_shaped=shaped_r,
                        done=done,
                        target_branch=target_branch,
                        frontier_worker_indices=frontier_w_indices,
                        frontier_worker_steps=frontier_w_steps,
                        frontier_matched=frontier_matched,
                    )
                )
                del snap
                ep_steps += 1
                if done:
                    self._completed_ep_rewards.append(ep_raw_ret)

            # 计算本段截断末态 bootstrap 价值
            last_v = 0.0
            if not done and len(items) == int(num_steps):
                snap_end = proxy.build_model_snapshot(
                    self.actor, allow_postpone=True, lazy_worker_only=True
                )
                with torch.no_grad():
                    _, _, last_v, _ = self.actor.select_snapshot(snap_end, deterministic=True)
                del snap_end
            # 及时断开 env / proxy 引用（含 TaskRuntimeState._state_ref 循环引用），避免 CPU 内存驻留
            del proxy, env

        # 更新在线奖励标准化器并计算 GAE 优势与回报（使用塑形后奖励，ep_raw_ret 仍记录真实未塑形回报）
        self.reward_rms.update(shaped_rewards_batch)
        for it in items:
            it.reward_norm = self.reward_rms.normalize(it.reward_shaped)

        gae = 0.0
        next_val = float(last_v)
        for idx in range(len(items) - 1, -1, -1):
            it = items[idx]
            non_term = 0.0 if it.done else 1.0
            delta = it.reward_norm + self.config.gamma * next_val * non_term - it.old_value
            gae = delta + self.config.gamma * self.config.gae_lambda * non_term * gae
            it.advantage = float(gae)
            it.returns = float(gae + it.old_value)
            next_val = it.old_value

        advs = np.asarray([it.advantage for it in items], dtype=np.float64)
        if advs.size > 1:
            std = float(advs.std())
            mean = float(advs.mean())
            if std > 1e-8:
                for it in items:
                    it.advantage = float((it.advantage - mean) / (std + 1e-8))
        return items

    @staticmethod
    def _count_grounding_terms(
        batch: Sequence[_RolloutItem],
        *,
        lower_coef: float,
        task_coef: float,
    ) -> tuple[int, int]:
        """纯 CPU 预计数整批物理接地项数 (total_lower_terms, total_task_terms)，确保梯度累积与全批 100% 数学等价。"""
        total_lower = 0
        total_task = 0
        for it in batch:
            rec = it.record_cpu
            if rec.get("action_type") != "schedule" or it.target_branch is None:
                continue
            if lower_coef > 0.0:
                total_lower += 1
                if it.frontier_worker_steps and rec.get("branch") == int(ActionBranch.STATION_EXECUTE):
                    has_nontrivial = False
                    for _p, rem_idx, _rf, vm in it.frontier_worker_steps:
                        num_valid = sum(1 for v in vm if v)
                        if num_valid <= 0:
                            continue
                        n_legal = sum(1 for idx in rem_idx if vm[idx])
                        if n_legal > 0 and n_legal < num_valid:
                            has_nontrivial = True
                            break
                    if has_nontrivial:
                        total_lower += 1
            if task_coef > 0.0:
                branch_masks = rec.get("candidate_branch_masks")
                cand_feats = rec.get("cand_feats")
                if branch_masks and cand_feats is not None and len(branch_masks) == int(len(cand_feats)):
                    trap_flags = [not bool(m[0]) for m in branch_masks]
                    if any(trap_flags) and not all(trap_flags):
                        total_task += 1
        return total_lower, total_task

    def _compute_grounding_loss(
        self,
        batch: Sequence[_RolloutItem],
        *,
        total_lower_terms: int | None = None,
        total_task_terms: int | None = None,
    ) -> torch.Tensor:
        """计算 NS-CP 物理接地加权损失（支持传入全批精确分母以实现无偏微批梯度累积）。"""
        lower_coef = self._current_grounding_coef()
        task_coef = (
            float(self.config.task_grounding_coef_stage2)
            if (self.config.mode == "cg_bufa" and self._current_stage == 2)
            else 0.0
        )
        freeze_enc_in_stage1 = self.config.mode == "cg_bufa" and self._current_stage == 1
        lower_losses: list[torch.Tensor] = []
        task_losses: list[torch.Tensor] = []
        for it in batch:
            rec = it.record_cpu
            if rec.get("action_type") != "schedule" or it.target_branch is None:
                continue
            gs = rec.get("graph_snapshot")
            gs_dev = gs.clone().to(self.device) if gs is not None else None
            cand_feats = rec["cand_feats"].to(self.device)
            task_idx = int(rec["task_idx"])
            if freeze_enc_in_stage1:
                # Stage 1 下 encoder 与 upper 严格冻结，no_grad 编码大幅降低 16 轮内循环耗时与显存
                with torch.no_grad():
                    _, e_ctx, task_nodes, worker_nodes, hier_dict = (
                        self.actor._encode_state_components(
                            it.state_feat_cpu.to(self.device),
                            it.time_feat_cpu.to(self.device),
                            gs_dev,
                        )
                    )
                    cand_embed = self.actor._candidate_embeddings(
                        cand_feats, task_nodes, hier_dict, rec, rec.get("query_task_features")
                    )
            else:
                _, e_ctx, task_nodes, worker_nodes, hier_dict = self.actor._encode_state_components(
                    it.state_feat_cpu.to(self.device),
                    it.time_feat_cpu.to(self.device),
                    gs_dev,
                )
                cand_embed = self.actor._candidate_embeddings(
                    cand_feats, task_nodes, hier_dict, rec, rec.get("query_task_features")
                )
            del gs_dev
            chosen_task_embed = cand_embed[task_idx]

            # 1. branch_head 零后移物理对齐（can_reserve=True -> 0, False -> 1）
            if lower_coef > 0.0:
                b_logits = self.actor.branch_head(torch.cat([e_ctx, chosen_task_embed], dim=-1))
                b_target = torch.tensor(int(it.target_branch), dtype=torch.long, device=self.device)
                lower_losses.append(F.cross_entropy(b_logits.unsqueeze(0), b_target.unsqueeze(0)))

                # 2. worker_head 与 NS-CP project_frontier.best_team 的全序列条件前沿集合对数似然对齐
                if (
                    it.frontier_worker_steps
                    and rec.get("branch") == int(ActionBranch.STATION_EXECUTE)
                ):
                    num_st = int(rec["num_st_workers"])
                    w_node_ids = rec.get("worker_node_indices", ())
                    w_bias = (
                        self.actor.worker_graph_score(
                            worker_nodes[torch.as_tensor(w_node_ids, device=self.device)]
                        ).squeeze(-1)
                        if (worker_nodes is not None and w_node_ids)
                        else None
                    )
                    step_nlls: list[torch.Tensor] = []
                    for prefix_indices, rem_indices, raw_feat_s, valid_mask_s in it.frontier_worker_steps:
                        selected_mask = torch.zeros(
                            self.actor.max_station_workers,
                            dtype=e_ctx.dtype,
                            device=self.device,
                        )
                        if prefix_indices:
                            selected_mask[list(prefix_indices)] = 1.0
                        w_logits = self.actor._worker_logits(
                            e_ctx,
                            chosen_task_embed,
                            selected_mask,
                            raw_feat_s,
                            w_bias,
                            num_st,
                        )
                        valid_mask = torch.as_tensor(
                            valid_mask_s, dtype=torch.bool, device=self.device
                        )
                        if not bool(valid_mask.any().item()):
                            continue
                        w_logits = self.actor._apply_worker_selection_mask(
                            w_logits,
                            valid_mask,
                            task_key=str(rec["task_key"]),
                            step_index=len(prefix_indices),
                        )
                        log_probs_w = F.log_softmax(w_logits.float(), dim=-1)
                        legal_targets = [idx for idx in rem_indices if bool(valid_mask[idx])]
                        num_valid = int(valid_mask.sum().item())
                        if legal_targets and len(legal_targets) < num_valid:
                            target_lps = log_probs_w[
                                torch.as_tensor(legal_targets, device=self.device)
                            ]
                            # 置换不变前缀集合概率 P(w in T^* \ prefix) 的负对数似然
                            step_nlls.append(-torch.logsumexp(target_lps, dim=0))
                    if step_nlls:
                        lower_losses.append(torch.stack(step_nlls).mean())

            # 3. Stage 2 上层 task_head 零被迫后移违约边界接地（仅混合安全/陷阱候选步触发，独立加权）
            if task_coef > 0.0:
                branch_masks = rec.get("candidate_branch_masks")
                if branch_masks and len(branch_masks) == int(cand_embed.size(0)):
                    trap_flags = [not bool(m[0]) for m in branch_masks]
                    if any(trap_flags) and not all(trap_flags):
                        task_logits = self.actor._task_logits(
                            e_ctx, cand_embed, rec.get("window_tasks")
                        )
                        trap_mask = torch.tensor(trap_flags, dtype=torch.bool, device=self.device)
                        p_trap = F.softmax(task_logits.float(), dim=-1)[trap_mask].sum()
                        task_losses.append(-torch.log((1.0 - p_trap).clamp(min=1e-6)))

        total = torch.zeros((), device=self.device, dtype=torch.float32)
        if lower_losses and lower_coef > 0.0:
            denom_l = float(total_lower_terms) if total_lower_terms is not None else float(len(lower_losses))
            total = total + lower_coef * (torch.stack(lower_losses).sum() / max(1.0, denom_l))
        if task_losses and task_coef > 0.0:
            denom_t = float(total_task_terms) if total_task_terms is not None else float(len(task_losses))
            total = total + task_coef * (torch.stack(task_losses).sum() / max(1.0, denom_t))
        return total

    def _forward_fused_ppo_and_grounding(
        self,
        micro_batch: Sequence[_RolloutItem],
        *,
        lower_coef: float,
        task_coef: float,
        total_batch_size: int,
        total_lower_terms: int,
        total_task_terms: int,
        use_pcgrad_surr: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """共享单遍图编码融合前向：每样本仅执行 1 次 _encode_state_components 与 _candidate_embeddings，
        同步产出按全批分母精确归一的 (loss_tot, loss_up, loss_lo, val_loss, ent_mean, grd_loss)。
        """
        device = self.device
        zero = torch.zeros((), device=device, dtype=torch.float32)
        values_list: list[torch.Tensor] = []
        lp_tot_list: list[torch.Tensor] = []
        lp_up_list: list[torch.Tensor] = []
        lp_lo_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        lower_losses: list[torch.Tensor] = []
        task_losses: list[torch.Tensor] = []

        for it in micro_batch:
            rec = it.record_cpu
            gs = rec.get("graph_snapshot")
            gs_dev = gs.clone().to(device) if gs is not None else None
            value_i, e_ctx, task_nodes, worker_nodes, hier_dict = (
                self.actor._encode_state_components(
                    it.state_feat_cpu.to(device),
                    it.time_feat_cpu.to(device),
                    gs_dev,
                )
            )
            del gs_dev
            values_list.append(value_i)

            act_type = rec.get("action_type")
            if act_type == "forced_advance":
                lp_tot_list.append(zero)
                lp_up_list.append(zero)
                lp_lo_list.append(zero)
                ent_list.append(zero)
                continue

            if act_type == "advance_to_next_event":
                dist_adv = self.actor._replay_advance_distribution(e_ctx, rec)
                lp_adv = dist_adv.log_prob(torch.as_tensor(1, device=device))
                lp_tot_list.append(lp_adv)
                lp_up_list.append(zero)
                lp_lo_list.append(zero)
                ent_list.append(dist_adv.entropy())
                continue

            lp_adv = zero
            ent_adv = zero
            if rec.get("advance_available", False):
                dist_adv = self.actor._replay_advance_distribution(e_ctx, rec)
                lp_adv = dist_adv.log_prob(torch.as_tensor(0, device=device))
                ent_adv = dist_adv.entropy()

            # 1. Head 1: 候选嵌入与工序打分（PPO + Stage 2 上层零后移接地共用同一份 task_logits）
            cand_feats = rec["cand_feats"].to(device)
            task_idx = int(rec["task_idx"])
            cand_embed = self.actor._candidate_embeddings(
                cand_feats, task_nodes, hier_dict, rec, rec.get("query_task_features")
            )
            task_logits = self.actor._task_logits(e_ctx, cand_embed, rec.get("window_tasks"))
            dist_task = Categorical(logits=task_logits)
            lp_task = dist_task.log_prob(torch.as_tensor(task_idx, device=device))
            ent_task = dist_task.entropy()

            if task_coef > 0.0 and it.target_branch is not None:
                branch_masks = rec.get("candidate_branch_masks")
                if branch_masks and len(branch_masks) == int(cand_embed.size(0)):
                    trap_flags = [not bool(m[0]) for m in branch_masks]
                    if any(trap_flags) and not all(trap_flags):
                        trap_mask = torch.tensor(trap_flags, dtype=torch.bool, device=device)
                        p_trap = F.softmax(task_logits.float(), dim=-1)[trap_mask].sum()
                        task_losses.append(-torch.log((1.0 - p_trap).clamp(min=1e-6)))

            # 2. Head 2: 站位分支头（PPO + 底层 branch 接地共用同一份 raw_branch_logits）
            chosen_task_embed = cand_embed[task_idx]
            raw_branch_logits = self.actor.branch_head(
                torch.cat([e_ctx, chosen_task_embed], dim=-1)
            )
            if lower_coef > 0.0 and it.target_branch is not None:
                b_target = torch.tensor(int(it.target_branch), dtype=torch.long, device=device)
                lower_losses.append(
                    F.cross_entropy(raw_branch_logits.unsqueeze(0), b_target.unsqueeze(0))
                )

            branch_logits = raw_branch_logits.clone()
            if self.actor.condition_queries:
                branch_logits = branch_logits + self.actor._query_projection(
                    self.actor.query_branch_score,
                    rec["query_branch_features"].to(device),
                ).squeeze(-1)
            can_reserve = bool(rec.get("can_reserve", True))
            can_postpone = bool(rec.get("can_postpone", True))
            if not can_reserve:
                branch_logits[0] = -1e4
            if not can_postpone:
                branch_logits[1] = -1e4
            dist_branch = Categorical(logits=branch_logits)
            branch_act = int(rec.get("branch", 0))
            lp_branch = dist_branch.log_prob(torch.as_tensor(branch_act, device=device))
            ent_branch = dist_branch.entropy()

            if branch_act == 1:
                lp_tot_list.append(lp_adv + lp_task + lp_branch)
                lp_up_list.append(lp_task)
                lp_lo_list.append(lp_branch)
                ent_list.append(ent_adv + ent_task + ent_branch)
                continue

            # 3. STAY 分支：PPO 选人/对齐重放 + 底层全序列前沿集合接地共用同一份 worker_bias
            chosen_worker_indices = rec.get("chosen_worker_indices", ())
            worker_valid_masks = rec.get("worker_valid_masks", ())
            num_st_workers = int(rec.get("num_st_workers", self.actor.max_station_workers))
            worker_node_indices = rec.get("worker_node_indices", ())
            worker_bias = (
                self.actor.worker_graph_score(
                    worker_nodes[torch.as_tensor(worker_node_indices, device=device)]
                ).squeeze(-1)
                if (worker_nodes is not None and worker_node_indices)
                else None
            )

            lp_workers = zero
            ent_workers = zero
            worker_mask = torch.zeros(self.actor.max_station_workers, dtype=e_ctx.dtype, device=device)
            for step_w, w_idx in enumerate(chosen_worker_indices):
                q_feat = rec["query_worker_features"][step_w] if self.actor.condition_queries else None
                w_logits = self.actor._worker_logits(
                    e_ctx, chosen_task_embed, worker_mask, q_feat, worker_bias, num_st_workers
                )
                saved_mask = torch.as_tensor(worker_valid_masks[step_w], dtype=torch.bool, device=device)
                w_logits = self.actor._apply_worker_selection_mask(
                    w_logits,
                    saved_mask,
                    task_key=str(rec.get("task_key", "<unknown>")),
                    step_index=step_w,
                )
                dist_w = Categorical(logits=w_logits)
                lp_workers = lp_workers + dist_w.log_prob(torch.as_tensor(w_idx, device=device))
                ent_workers = ent_workers + dist_w.entropy()
                worker_mask[int(w_idx)] = 1.0

            align_input = torch.cat([e_ctx, chosen_task_embed, worker_mask], dim=-1)
            align_logits = self.actor.align_head(align_input)
            if self.actor.condition_queries:
                align_logits = align_logits + self.actor._query_projection(
                    self.actor.query_alignment_score,
                    rec["query_alignment_features"].to(device),
                ).squeeze(-1)
            dist_align = Categorical(logits=align_logits)
            align_act = int(rec.get("align", 0))
            lp_align = dist_align.log_prob(torch.as_tensor(align_act, device=device))
            ent_align = dist_align.entropy()

            if lower_coef > 0.0 and it.target_branch is not None and it.frontier_worker_steps:
                step_nlls: list[torch.Tensor] = []
                for prefix_indices, rem_indices, raw_feat_s, valid_mask_s in it.frontier_worker_steps:
                    selected_mask = torch.zeros(
                        self.actor.max_station_workers,
                        dtype=e_ctx.dtype,
                        device=device,
                    )
                    if prefix_indices:
                        selected_mask[list(prefix_indices)] = 1.0
                    fw_logits = self.actor._worker_logits(
                        e_ctx, chosen_task_embed, selected_mask, raw_feat_s, worker_bias, num_st_workers
                    )
                    valid_mask = torch.as_tensor(valid_mask_s, dtype=torch.bool, device=device)
                    if not bool(valid_mask.any().item()):
                        continue
                    fw_logits = self.actor._apply_worker_selection_mask(
                        fw_logits,
                        valid_mask,
                        task_key=str(rec["task_key"]),
                        step_index=len(prefix_indices),
                    )
                    log_probs_w = F.log_softmax(fw_logits.float(), dim=-1)
                    legal_targets = [idx for idx in rem_indices if bool(valid_mask[idx])]
                    num_valid = int(valid_mask.sum().item())
                    if legal_targets and len(legal_targets) < num_valid:
                        target_lps = log_probs_w[torch.as_tensor(legal_targets, device=device)]
                        step_nlls.append(-torch.logsumexp(target_lps, dim=0))
                if step_nlls:
                    lower_losses.append(torch.stack(step_nlls).mean())

            lp_tot_list.append(lp_adv + lp_task + lp_branch + lp_workers + lp_align)
            lp_up_list.append(lp_task)
            lp_lo_list.append(lp_branch + lp_workers + lp_align)
            ent_list.append(ent_adv + ent_task + ent_branch + ent_workers + ent_align)

        values = torch.stack(values_list)
        lp_tot = torch.stack(lp_tot_list)
        lp_up = torch.stack(lp_up_list)
        lp_lo = torch.stack(lp_lo_list)
        entropies = torch.stack(ent_list)

        adv = torch.tensor([it.advantage for it in micro_batch], dtype=torch.float32, device=device)
        ret = torch.tensor([it.returns for it in micro_batch], dtype=torch.float32, device=device)
        old_tot = torch.tensor(
            [it.old_log_prob_total for it in micro_batch], dtype=torch.float32, device=device
        )
        inv_b = 1.0 / float(max(1, total_batch_size))

        def _clipped_surr_part(new_lp: torch.Tensor, old_lp: torch.Tensor) -> torch.Tensor:
            ratio = torch.exp(torch.clamp(new_lp.float() - old_lp, min=-20.0, max=20.0))
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv
            return -torch.min(s1, s2).sum() * inv_b

        loss_tot = _clipped_surr_part(lp_tot, old_tot)
        if use_pcgrad_surr:
            old_up = torch.tensor(
                [it.old_log_prob_upper for it in micro_batch], dtype=torch.float32, device=device
            )
            old_lo = torch.tensor(
                [it.old_log_prob_lower for it in micro_batch], dtype=torch.float32, device=device
            )
            loss_up = _clipped_surr_part(lp_up, old_up)
            loss_lo = _clipped_surr_part(lp_lo, old_lo)
        else:
            # 机理诊断用精确在线策略梯度方向（零需额外 old_up/old_lo 编码，且不受 clip 退化）
            loss_up = -(lp_up.float() * adv).sum() * inv_b
            loss_lo = -(lp_lo.float() * adv).sum() * inv_b

        # SmoothL1 / Huber 价值损失，削平跨规模切换离群回报引发的梯度尖峰
        val_loss = F.smooth_l1_loss(values.float(), ret, beta=1.0, reduction="sum") * inv_b
        ent_mean = entropies.float().sum() * inv_b

        grd_loss = zero
        if lower_losses and lower_coef > 0.0 and total_lower_terms > 0:
            grd_loss = grd_loss + lower_coef * (
                torch.stack(lower_losses).sum() / float(total_lower_terms)
            )
        if task_losses and task_coef > 0.0 and total_task_terms > 0:
            grd_loss = grd_loss + task_coef * (
                torch.stack(task_losses).sum() / float(total_task_terms)
            )
        return loss_tot, loss_up, loss_lo, val_loss, ent_mean, grd_loss

    def _measure_dormant_ratio(self, sample_items: Sequence[_RolloutItem]) -> float:
        """统计关键线性层后 LeakyReLU 休眠神经元占比（均值绝对激活 < 0.01 * 层均值）。"""
        if not sample_items:
            return 0.0
        activations: dict[int, list[torch.Tensor]] = {}
        hooks: list[Any] = []

        def _make_hook(key: int):
            def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                if isinstance(out, torch.Tensor):
                    activations.setdefault(key, []).append(out.detach().abs().float().reshape(-1, out.shape[-1]))
            return _hook

        for idx_m, mod in enumerate(self.actor.modules()):
            if isinstance(mod, nn.LeakyReLU):
                hooks.append(mod.register_forward_hook(_make_hook(idx_m)))

        try:
            self.actor.eval()
            subset = sample_items[: min(8, len(sample_items))]
            with torch.no_grad():
                s_feats = torch.stack([it.state_feat_cpu for it in subset])
                t_feats = torch.stack([it.time_feat_cpu for it in subset])
                recs_dev = [_record_to_device_safe(it.record_cpu, self.device) for it in subset]
                self.actor.evaluate_action_log_probs(s_feats, t_feats, recs_dev)
                del recs_dev
        finally:
            for h in hooks:
                h.remove()

        dormant = 0
        total_neurons = 0
        for mats in activations.values():
            cat = torch.cat(mats, dim=0)  # [B_tot, D]
            neuron_mean = cat.mean(dim=0)
            layer_mean = float(neuron_mean.mean().item())
            if layer_mean > 1e-12:
                dormant += int((neuron_mean < 0.01 * layer_mean).sum().item())
            total_neurons += int(neuron_mean.numel())
        return float(dormant / max(1, total_neurons))

    def _compute_batch_upper_lower_ppo_losses(
        self,
        batch: Sequence[_RolloutItem],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算单批 (total_ppo_loss, upper_ppo_loss, lower_ppo_loss, value_loss, entropy_mean)。"""
        s_feats = torch.stack([it.state_feat_cpu for it in batch])
        t_feats = torch.stack([it.time_feat_cpu for it in batch])
        recs_dev = [_record_to_device_safe(it.record_cpu, self.device) for it in batch]

        values, log_probs_tot, entropies, comps = self.actor.evaluate_action_log_probs(
            s_feats, t_feats, recs_dev, return_components=True
        )
        del recs_dev

        adv = torch.tensor([it.advantage for it in batch], dtype=torch.float32, device=self.device)
        ret = torch.tensor([it.returns for it in batch], dtype=torch.float32, device=self.device)
        old_tot = torch.tensor([it.old_log_prob_total for it in batch], dtype=torch.float32, device=self.device)
        old_up = torch.tensor([it.old_log_prob_upper for it in batch], dtype=torch.float32, device=self.device)
        old_lo = torch.tensor([it.old_log_prob_lower for it in batch], dtype=torch.float32, device=self.device)

        lp_up_list: list[torch.Tensor] = []
        lp_lo_list: list[torch.Tensor] = []
        for parts in comps:
            z = torch.zeros((), device=self.device, dtype=torch.float32)
            lp_up_list.append(parts.get("task", z))
            lp_lo_list.append(parts.get("branch", z) + parts.get("team", z) + parts.get("align", z))
        lp_up = torch.stack(lp_up_list)
        lp_lo = torch.stack(lp_lo_list)

        def _clipped_surr(new_lp: torch.Tensor, old_lp: torch.Tensor) -> torch.Tensor:
            ratio = torch.exp(torch.clamp(new_lp - old_lp, min=-20.0, max=20.0))
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv
            return -torch.min(s1, s2).mean()

        loss_tot = _clipped_surr(log_probs_tot, old_tot)
        loss_up = _clipped_surr(lp_up, old_up)
        loss_lo = _clipped_surr(lp_lo, old_lo)
        val_loss = F.smooth_l1_loss(values.float(), ret, beta=1.0)
        ent_mean = entropies.float().mean()
        return loss_tot, loss_up, loss_lo, val_loss, ent_mean

    def update_from_rollout(self, items: list[_RolloutItem]) -> dict[str, Any]:
        """执行多 epoch 融合前向 + 微批梯度累积 PPO 更新，返回机理诊断。"""
        self.actor.train()
        ent_coef = self._current_ent_coef()
        grounding_coef = self._current_grounding_coef()
        task_coef = (
            float(self.config.task_grounding_coef_stage2)
            if (self.config.mode == "cg_bufa" and self._current_stage == 2)
            else 0.0
        )
        enc_params = self.param_groups["encoder"]
        total_enc_elems = sum(p.numel() for p in enc_params)
        micro_bs_cfg = max(1, int(self.config.micro_batch_size))

        def _safe_enc_grad(loss_tensor: torch.Tensor) -> torch.Tensor:
            if not loss_tensor.requires_grad:
                return torch.zeros(total_enc_elems, device=self.device, dtype=torch.float32)
            g_raw = torch.autograd.grad(
                loss_tensor, enc_params, retain_graph=True, allow_unused=True
            )
            return _flatten_grads(g_raw, enc_params, self.device)

        pol_losses: list[float] = []
        val_losses: list[float] = []
        grd_losses: list[float] = []
        ent_vals: list[float] = []
        grad_cosines: list[float] = []

        rng = random.Random(int(self.config.seed) + self.updates * 31)
        indices = list(range(len(items)))
        is_stage1 = self.config.mode == "cg_bufa" and self._current_stage == 1
        n_epochs = (
            int(self.config.stage1_grounding_epochs)
            if is_stage1
            else int(self.config.ppo_epochs)
        )
        mb_size = max(1, int(self.config.minibatch_size))
        num_mbs_per_epoch = max(1, math.ceil(len(indices) / float(mb_size)))
        total_s1_loops = max(1, n_epochs * num_mbs_per_epoch)
        s1_steps_before = max(0, int(self.env_steps) - len(items))
        s1_end = max(1, self.stage1_end_steps)

        for ep in range(n_epochs):
            rng.shuffle(indices)
            for mb_i, start in enumerate(range(0, len(indices), mb_size)):
                mb_idx = indices[start : start + mb_size]
                if not mb_idx:
                    continue
                batch = [items[i] for i in mb_idx]
                batch_len = len(batch)
                micro_bs = min(micro_bs_cfg, batch_len)
                self.optimizer.zero_grad(set_to_none=True)

                if is_stage1:
                    # Stage 1 余弦退火物理投影学习率 + 微批纯净 NS-CP 物理接地
                    frac = float(ep * num_mbs_per_epoch + mb_i) / float(total_s1_loops)
                    s1_progress = min(1.0, float(s1_steps_before + frac * len(items)) / float(s1_end))
                    self._update_stage1_query_lr(progress=s1_progress)
                    tot_low, tot_task = self._count_grounding_terms(
                        batch, lower_coef=grounding_coef, task_coef=0.0
                    )
                    grd_accum = 0.0
                    has_grad = False
                    if grounding_coef > 0.0 and tot_low > 0:
                        for ms in range(0, batch_len, micro_bs):
                            mb = batch[ms : ms + micro_bs]
                            with torch.amp.autocast(
                                device_type=self.device.type,
                                dtype=torch.bfloat16 if self.use_bf16 else torch.float32,
                                enabled=self.use_bf16,
                            ):
                                grd_part = self._compute_grounding_loss(
                                    mb,
                                    total_lower_terms=tot_low,
                                    total_task_terms=tot_task,
                                )
                            grd_accum += float(grd_part.detach().item())
                            if grd_part.requires_grad:
                                grd_part.backward()
                                has_grad = True
                    if has_grad:
                        trainable = [p for p in self.actor.parameters() if p.requires_grad]
                        torch.nn.utils.clip_grad_norm_(
                            trainable, max_norm=float(self.config.max_grad_norm)
                        )
                        self.optimizer.step()
                    self.updates += 1
                    pol_losses.append(0.0)
                    val_losses.append(0.0)
                    grd_losses.append(grd_accum)
                    ent_vals.append(0.0)
                    continue

                self._update_stage2_warmup_lr()
                use_pcgrad = self.config.mode == "e2e_pcgrad_ppo"
                low_c = grounding_coef if self.config.mode == "cg_bufa" else 0.0
                tsk_c = task_coef if self.config.mode == "cg_bufa" else 0.0
                tot_low, tot_task = (
                    self._count_grounding_terms(batch, lower_coef=low_c, task_coef=tsk_c)
                    if (low_c > 0.0 or tsk_c > 0.0)
                    else (0, 0)
                )

                pol_accum = 0.0
                val_accum = 0.0
                grd_accum = 0.0
                ent_accum = 0.0
                gu_flat_accum: torch.Tensor | None = None
                gl_flat_accum: torch.Tensor | None = None

                for ms in range(0, batch_len, micro_bs):
                    mb = batch[ms : ms + micro_bs]
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16 if self.use_bf16 else torch.float32,
                        enabled=self.use_bf16,
                    ):
                        loss_tot, loss_up, loss_lo, val_loss, ent_mean, grd_loss = (
                            self._forward_fused_ppo_and_grounding(
                                mb,
                                lower_coef=low_c,
                                task_coef=tsk_c,
                                total_batch_size=batch_len,
                                total_lower_terms=tot_low,
                                total_task_terms=tot_task,
                                use_pcgrad_surr=use_pcgrad,
                            )
                        )

                    if use_pcgrad:
                        gu_part = _safe_enc_grad(loss_up)
                        gl_part = _safe_enc_grad(loss_lo)
                        gu_flat_accum = gu_part if gu_flat_accum is None else (gu_flat_accum + gu_part)
                        gl_flat_accum = gl_part if gl_flat_accum is None else (gl_flat_accum + gl_part)
                        pol_part = loss_up + loss_lo
                        mb_loss = (
                            pol_part + self.config.vf_coef * val_loss - ent_coef * ent_mean
                        )
                        if mb_loss.requires_grad:
                            mb_loss.backward()
                    else:
                        # 仅首个 minibatch 的首个 micro-batch 轻量采样 encoder 上下层梯度余弦
                        if not grad_cosines:
                            _, _, cos_val = pcgrad_project(
                                _safe_enc_grad(loss_up),
                                _safe_enc_grad(loss_lo),
                            )
                            grad_cosines.append(cos_val)
                        pol_part = loss_tot
                        mb_loss = (
                            pol_part
                            + self.config.vf_coef * val_loss
                            - ent_coef * ent_mean
                            + grd_loss
                        )
                        if mb_loss.requires_grad:
                            mb_loss.backward()

                    pol_accum += float(pol_part.detach().item())
                    val_accum += float(val_loss.detach().item())
                    grd_accum += float(grd_loss.detach().item())
                    ent_accum += float(ent_mean.detach().item())

                if use_pcgrad and gu_flat_accum is not None and gl_flat_accum is not None:
                    merged_enc_grad, _, cos_val = pcgrad_project(gu_flat_accum, gl_flat_accum)
                    grad_cosines.append(cos_val)
                    delta_enc = merged_enc_grad - (gu_flat_accum + gl_flat_accum)
                    _unflatten_add_grad(delta_enc, enc_params)
                elif self.config.mode == "cg_bufa" and self._current_stage == 2:
                    # Regenerative Regularization 与 batch 无关，每 minibatch 精确反传 1 次
                    reg_loss = self.compute_regenerative_loss()
                    if reg_loss.requires_grad:
                        reg_loss.backward()

                trainable = [p for p in self.actor.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(self.config.max_grad_norm))
                self.optimizer.step()
                self.updates += 1
                if self.config.mode == "cg_bufa" and self._current_stage == 2:
                    self.stage2_updates += 1

                pol_losses.append(pol_accum)
                val_losses.append(val_accum)
                grd_losses.append(grd_accum)
                ent_vals.append(ent_accum)

        # 汇总机理诊断指标
        matched = [1.0 if it.frontier_matched else 0.0 for it in items if it.frontier_matched is not None]
        postpones = [
            1.0 if it.record_cpu.get("branch") == int(ActionBranch.POSTPONE) else 0.0
            for it in items
            if it.record_cpu.get("action_type") == "schedule"
        ]
        dormant_ratio = self._measure_dormant_ratio(items)
        vram_alloc = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if torch.cuda.is_available()
            else 0.0
        )
        vram_res = (
            float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
            if torch.cuda.is_available()
            else 0.0
        )
        # 显存缓存超过 512 MB 时及时释放闲置块，防 Windows WDDM Backing Store 抬高 Private Commit 内存
        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 512 * 1024 * 1024:
            torch.cuda.empty_cache()
        mean_ep_r = (
            float(np.mean(self._completed_ep_rewards[-10:]))
            if self._completed_ep_rewards
            else float(sum(it.reward_raw for it in items))
        )
        qw_norm = float(self.actor.query_worker_score.weight.detach().float().norm().item())
        row = {
            "env_steps": int(self.env_steps),
            "updates": int(self.updates),
            "stage": int(self._current_stage),
            "mode": str(self.config.mode),
            "mean_ep_reward": mean_ep_r,
            "policy_loss": float(np.mean(pol_losses)) if pol_losses else 0.0,
            "value_loss": float(np.mean(val_losses)) if val_losses else 0.0,
            "grounding_loss": float(np.mean(grd_losses)) if grd_losses else 0.0,
            "entropy": float(np.mean(ent_vals)) if ent_vals else 0.0,
            "lower_frontier_align_acc": float(np.mean(matched)) if matched else 0.0,
            "postpone_rate": float(np.mean(postpones)) if postpones else 0.0,
            "grad_cosine_upper_lower": float(np.mean(grad_cosines)) if grad_cosines else 0.0,
            "dormant_ratio": float(dormant_ratio),
            "query_worker_weight_norm": qw_norm,
            "peak_vram_allocated_mb": vram_alloc,
            "peak_vram_reserved_mb": vram_res,
        }
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def _select_train_val_specs(self) -> list[dict[str, Any]]:
        """零测试泄露：仅从当前训练实例池 self.specs 中确定性选取固定 2 个不同规模的训练工况。"""
        by_scale: dict[str, list[dict[str, Any]]] = {}
        for spec in self.specs:
            scale = str(spec.get("dataset_scale", "default"))
            by_scale.setdefault(scale, []).append(spec)
        selected: list[dict[str, Any]] = []
        for scale in sorted(by_scale.keys()):
            selected.append(by_scale[scale][0])
            if len(selected) >= 2:
                break
        if len(selected) < 2:
            for spec in self.specs:
                if spec not in selected:
                    selected.append(spec)
                if len(selected) >= 2:
                    break
        return selected

    def run_train_validation(self, *, max_decisions: int = 3000) -> dict[str, Any]:
        """在训练池内固定 2 个不同规模变体上做 FP32 贪心轻量验证（严禁触碰评测套件）。"""
        val_specs = self._select_train_val_specs()
        was_training = self.actor.training
        self.actor.eval()
        j_list: list[float] = []
        post_list: list[float] = []
        conds: list[str] = []
        try:
            with torch.no_grad(), torch.amp.autocast(
                device_type=self.device.type, enabled=False
            ):
                for spec in val_specs:
                    env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
                    proxy = VisibleOnlyEnvProxy(env)
                    done = False
                    steps = 0
                    while not done and steps < int(max_decisions):
                        snap = proxy.build_model_snapshot(
                            self.actor, allow_postpone=True, lazy_worker_only=True
                        )
                        act, _, _, _ = self.actor.select_snapshot(snap, deterministic=True)
                        del snap
                        assert act is not None
                        _, _, terminated, truncated, _ = env.step(act)
                        done = bool(terminated or truncated)
                        steps += 1
                    breakdown = evaluate_trajectory_objective(
                        env.state, weights=WORK3_OFFICIAL_WEIGHTS
                    )
                    j_val = float(breakdown.j_total) if done else float(env.cumulative_cost)
                    j_list.append(j_val)
                    post_list.append(float(breakdown.total_postpone_count))
                    conds.append(str(spec.get("condition", "train_val")))
                    del proxy, env
        finally:
            self.actor.train(was_training)
            gc.collect()
        return {
            "val_j": float(np.mean(j_list)) if j_list else float("inf"),
            "val_postpones": float(np.mean(post_list)) if post_list else 0.0,
            "val_conditions": conds,
        }

    def save_checkpoint(self, tag: str = "latest") -> Path:
        """原子保存完整断点续训检查点（临时文件 + os.replace；tag='latest' 固定落盘 checkpoints/latest.pt）。"""
        ckpt_path = (
            self.ckpt_dir / "latest.pt"
            if tag == "latest"
            else self.ckpt_dir / f"{self.config.mode}_s{self.config.seed}_{tag}.pt"
        )
        tmp_path = ckpt_path.with_suffix(".pt.tmp")
        rng_state: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()

        payload = {
            "actor_critic_state_dict": self.actor.state_dict(),
            "init_state_dict": {k: v.detach().cpu() for k, v in self.init_params.items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "env_steps": int(self.env_steps),
            "updates": int(self.updates),
            "stage2_updates": int(self.stage2_updates),
            "current_stage": int(self._current_stage),
            "spec_idx": int(self._spec_idx),
            "spec_epoch": int(self._spec_epoch),
            "spec_order": list(self._spec_order),
            "best_val_j": float(self.best_val_j),
            "best_checkpoint_path": self.best_checkpoint_path,
            "reward_rms": self.reward_rms.state_dict(),
            "completed_ep_rewards": list(self._completed_ep_rewards[-50:]),
            "rng_state": rng_state,
            "config": asdict(self.config),
        }
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, ckpt_path: Path, *, restore_rng: bool = True) -> dict[str, Any]:
        """加载断点检查点并无缝恢复训练阶段、初始锚点、优化器、best_val_j 与 RNG 状态。"""
        payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        self.actor.load_state_dict(payload["actor_critic_state_dict"], strict=True)
        if "init_state_dict" in payload:
            self.init_params = {
                k: v.detach().clone().to(self.device) for k, v in payload["init_state_dict"].items()
            }
        self.env_steps = int(payload.get("env_steps", 0))
        self.updates = int(payload.get("updates", 0))
        self.stage2_updates = int(payload.get("stage2_updates", 0))
        self._spec_idx = int(payload.get("spec_idx", 0))
        self._spec_epoch = int(payload.get("spec_epoch", 0))
        self.best_val_j = float(payload.get("best_val_j", float("inf")))
        saved_best_ckpt = payload.get("best_checkpoint_path")
        self.best_checkpoint_path = str(saved_best_ckpt) if saved_best_ckpt else None
        saved_order = payload.get("spec_order")
        if isinstance(saved_order, list) and len(saved_order) == len(self.specs):
            self._spec_order = [int(i) for i in saved_order]
        else:
            self._spec_order = self._build_spec_order(epoch=self._spec_epoch)
        self._completed_ep_rewards = list(payload.get("completed_ep_rewards", []))
        if "reward_rms" in payload:
            self.reward_rms.load_state_dict(payload["reward_rms"])

        restored_stage = int(payload.get("current_stage", self._current_stage))
        self._apply_stage_freeze(stage=restored_stage)
        self.optimizer = self._build_optimizer(stage=restored_stage)
        if "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])

        if restore_rng and "rng_state" in payload:
            rs = payload["rng_state"]
            if "python" in rs:
                random.setstate(rs["python"])
            if "numpy" in rs:
                np.random.set_state(rs["numpy"])
            if "torch_cpu" in rs:
                torch.set_rng_state(rs["torch_cpu"])
            if torch.cuda.is_available() and "torch_cuda" in rs:
                torch.cuda.set_rng_state_all(rs["torch_cuda"])
        return payload

    def train(self, *, resume_from: Path | None = None) -> dict[str, Any]:
        """执行完整 From-Scratch 训练循环（支持周期原子断点落盘、零泄露验证选优与 --resume 无缝续训）。"""
        t0 = perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        if resume_from is not None:
            self.load_checkpoint(Path(resume_from), restore_rng=True)

        start_steps = int(self.env_steps)
        target_steps = int(self.config.total_env_steps)
        save_every = int(self.config.save_every_steps)
        val_every = int(self.config.val_every_steps)
        last_saved_step = start_steps
        last_val_step = start_steps
        last_metrics: dict[str, Any] = {}
        val_history: list[dict[str, Any]] = []

        while self.env_steps < target_steps:
            self._maybe_transition_to_stage2()
            # 防止单次 rollout 跨越 Stage 1 -> Stage 2 边界
            if self.config.mode == "cg_bufa" and self._current_stage == 1:
                remain_in_stage = max(1, self.stage1_end_steps - self.env_steps)
                step_budget = min(int(self.config.rollout_steps), remain_in_stage, target_steps - self.env_steps)
            else:
                step_budget = min(int(self.config.rollout_steps), target_steps - self.env_steps)

            items = self.collect_rollout(step_budget)
            self.env_steps += len(items)
            last_metrics = self.update_from_rollout(items)
            # 显式释放本轮 CPU 图轨迹与循环引用，稳控长程进程 RSS/Private 内存
            del items
            gc.collect()

            val_suffix = ""
            if (
                val_every > 0
                and self.env_steps >= self.stage1_end_steps
                and (self.env_steps - last_val_step) >= val_every
            ):
                vres = self.run_train_validation()
                val_j = float(vres["val_j"])
                val_post = float(vres["val_postpones"])
                improved = val_j < self.best_val_j
                if improved:
                    self.best_val_j = val_j
                    best_path = self.save_checkpoint(tag="best")
                    self.best_checkpoint_path = str(best_path)
                val_history.append(
                    {
                        "env_steps": int(self.env_steps),
                        "val_j": val_j,
                        "best_val_j": float(self.best_val_j),
                        "val_postpones": val_post,
                        "improved": improved,
                        "val_conditions": list(vres["val_conditions"]),
                    }
                )
                last_val_step = int(self.env_steps)
                val_suffix = (
                    f" val_J={val_j:.4f} best_val_J={self.best_val_j:.4f}"
                    f" val_post={val_post:.1f}"
                )

            if save_every > 0 and (self.env_steps - last_saved_step) >= save_every:
                self.save_checkpoint(tag="latest")
                last_saved_step = int(self.env_steps)

            print(
                f"[{self.config.mode}|S{self._current_stage}] steps={self.env_steps}/{target_steps} "
                f"upd={self.updates} pol={last_metrics['policy_loss']:.4f} val={last_metrics['value_loss']:.4f} "
                f"grd={last_metrics['grounding_loss']:.4f} align={last_metrics['lower_frontier_align_acc']:.3f} "
                f"qwn={last_metrics['query_worker_weight_norm']:.3f} "
                f"cos={last_metrics['grad_cosine_upper_lower']:+.3f} dorm={last_metrics['dormant_ratio']:.3f} "
                f"vram={last_metrics['peak_vram_allocated_mb']:.1f}/{last_metrics['peak_vram_reserved_mb']:.1f}MB"
                f"{val_suffix}",
                flush=True,
            )

        final_ckpt = self.save_checkpoint(tag="final")
        wall_sec = float(perf_counter() - t0)
        vram_alloc = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if torch.cuda.is_available()
            else 0.0
        )
        vram_res = (
            float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "mode": str(self.config.mode),
            "seed": int(self.config.seed),
            "start_env_steps": start_steps,
            "end_env_steps": int(self.env_steps),
            "updates": int(self.updates),
            "train_wall_sec": wall_sec,
            "checkpoint": str(final_ckpt),
            "best_checkpoint": self.best_checkpoint_path,
            "best_val_j": (
                float(self.best_val_j) if math.isfinite(self.best_val_j) else None
            ),
            "val_history": val_history,
            "metrics_jsonl": str(self.metrics_path),
            "peak_vram_allocated_mb": vram_alloc,
            "peak_vram_reserved_mb": vram_res,
            "last_metrics": last_metrics,
        }
