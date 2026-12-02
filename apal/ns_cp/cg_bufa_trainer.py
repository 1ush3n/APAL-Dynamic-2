"""From-Scratch CG-BUFA 训练框架与强端到端对标（E2E-PPO-Tuned / E2E-PCGrad-PPO）。

严格遵守工程与学术红线：
1. 100% 复用未修改的 ActorCriticWork3(condition_queries=True, query_injection_scope="worker") 随机初始化；
2. 零测试集泄露：训练情景严格复用 build_drl_training_specs；
3. 防 PyG 原地 .to() 显存泄漏：所有缓冲图常驻 CPU，送 GPU 前一律 .clone().to(device)；
4. 全程双显存口径记录（peak_vram_allocated_mb + peak_vram_reserved_mb）与完整断点续训。
"""
from __future__ import annotations

import json
import math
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
    stage1_grounding_epochs: int = 16
    stage1_upper_temp: float = 1.50
    stage2_warmup_updates: int = 10
    rollout_steps: int = 256
    ppo_epochs: int = 4
    minibatch_size: int = 32
    max_grad_norm: float = 0.50
    use_bf16: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_TRAIN_MODES:
            raise ValueError(f"不支持的训练模式 {self.mode!r}，可选 {VALID_TRAIN_MODES}")
        if int(self.total_env_steps) < 1:
            raise ValueError("total_env_steps 必须为正整数")
        if not (0.0 <= float(self.stage1_ratio) <= 1.0):
            raise ValueError("stage1_ratio 必须在 [0, 1] 内")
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
        if int(self.stage1_grounding_epochs) < 1:
            raise ValueError("stage1_grounding_epochs 必须为正整数")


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
        self._current_stage: int = 1 if config.mode == "cg_bufa" else 2
        self._completed_ep_rewards: list[float] = []

        self.optimizer = self._build_optimizer(stage=self._current_stage)
        self._apply_stage_freeze(stage=self._current_stage)

    @property
    def stage1_end_steps(self) -> int:
        if self.config.mode != "cg_bufa":
            return 0
        return int(round(self.config.total_env_steps * self.config.stage1_ratio))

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

    def _update_stage2_warmup_lr(self) -> None:
        if self.config.mode != "cg_bufa" or self._current_stage != 2:
            return
        warmup = max(1, int(self.config.stage2_warmup_updates))
        scale = min(1.0, float(self.stage2_updates + 1) / float(warmup))
        base_lr = float(self.config.lr)
        mults = {"upper": 1.0, "encoder": 0.5, "lower_mlp": 0.5, "lower": 0.5, "critic": 1.0}
        for group in self.optimizer.param_groups:
            name = str(group.get("name", "upper"))
            if name == "lower_query":
                group["lr"] = 0.01
                continue
            group["lr"] = base_lr * mults.get(name, 1.0) * (scale if name == "upper" else 1.0)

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
            with torch.inference_mode():
                act, total_lp, val, rec = self.actor.select_snapshot(snap, deterministic=False)
        finally:
            if hook is not None:
                hook.remove()

        assert act is not None
        with torch.inference_mode():
            # 立刻将 rec 内图快照克隆回 CPU（彻底杜绝任何 CUDA 残留）
            if rec.get("graph_snapshot") is not None:
                rec["graph_snapshot"] = rec["graph_snapshot"].clone().cpu()
            # 用 evaluate_action_log_probs(return_components=True) 精确拆解 old_lp_upper / old_lp_lower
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

        while len(items) < int(num_steps):
            spec = self.specs[self._spec_idx % len(self.specs)]
            self._spec_idx += 1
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

                # 计算 NS-CP 全序列条件前沿物理接地目标（仅针对当前选中的 1 道工序，零额外 completions() 开销）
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
                        proj = self.nscp.project_frontier(proxy, tk, lazy=True)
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
                ep_steps += 1
                if done:
                    self._completed_ep_rewards.append(ep_raw_ret)

            # 计算本段截断末态 bootstrap 价值
            last_v = 0.0
            if not done and len(items) == int(num_steps):
                snap_end = proxy.build_model_snapshot(
                    self.actor, allow_postpone=True, lazy_worker_only=True
                )
                with torch.inference_mode():
                    _, _, last_v, _ = self.actor.select_snapshot(snap_end, deterministic=True)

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

    def _compute_grounding_loss(
        self,
        batch: Sequence[_RolloutItem],
    ) -> torch.Tensor:
        """计算 NS-CP 物理接地加权损失（底层 branch/worker 对齐 + Stage 2 上层 task_head 零被迫后移边界对齐）。"""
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
            del gs_dev

        total = torch.zeros((), device=self.device, dtype=torch.float32)
        if lower_losses and lower_coef > 0.0:
            total = total + lower_coef * torch.stack(lower_losses).mean()
        if task_losses and task_coef > 0.0:
            total = total + task_coef * torch.stack(task_losses).mean()
        return total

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
            with torch.inference_mode():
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
        val_loss = F.mse_loss(values.float(), ret)
        ent_mean = entropies.float().mean()
        return loss_tot, loss_up, loss_lo, val_loss, ent_mean

    def update_from_rollout(self, items: list[_RolloutItem]) -> dict[str, Any]:
        """执行多 epoch PPO 更新（严格区分 cg_bufa / e2e_ppo_tuned / e2e_pcgrad_ppo），返回机理诊断。"""
        self.actor.train()
        ent_coef = self._current_ent_coef()
        grounding_coef = self._current_grounding_coef()
        enc_params = self.param_groups["encoder"]

        pol_losses: list[float] = []
        val_losses: list[float] = []
        grd_losses: list[float] = []
        ent_vals: list[float] = []
        grad_cosines: list[float] = []

        rng = random.Random(int(self.config.seed) + self.updates * 31)
        indices = list(range(len(items)))
        n_epochs = (
            int(self.config.stage1_grounding_epochs)
            if (self.config.mode == "cg_bufa" and self._current_stage == 1)
            else int(self.config.ppo_epochs)
        )

        for _ep in range(n_epochs):
            rng.shuffle(indices)
            for start in range(0, len(indices), int(self.config.minibatch_size)):
                mb_idx = indices[start : start + int(self.config.minibatch_size)]
                if not mb_idx:
                    continue
                batch = [items[i] for i in mb_idx]
                self._update_stage2_warmup_lr()
                self.optimizer.zero_grad(set_to_none=True)

                if self.config.mode == "cg_bufa" and self._current_stage == 1:
                    # Stage 1 纯净 NS-CP 物理接地：跳过 PPO/Critic/熵/梯度余弦，仅更新 lower_params
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16 if self.use_bf16 else torch.float32,
                        enabled=self.use_bf16,
                    ):
                        grd_loss = (
                            self._compute_grounding_loss(batch)
                            if grounding_coef > 0.0
                            else torch.zeros((), device=self.device, dtype=torch.float32)
                        )
                    total_loss = grd_loss
                    if total_loss.requires_grad:
                        total_loss.backward()
                        trainable = [p for p in self.actor.parameters() if p.requires_grad]
                        torch.nn.utils.clip_grad_norm_(
                            trainable, max_norm=float(self.config.max_grad_norm)
                        )
                        self.optimizer.step()
                    self.updates += 1
                    pol_losses.append(0.0)
                    val_losses.append(0.0)
                    grd_losses.append(float(grd_loss.detach().item()))
                    ent_vals.append(0.0)
                    continue

                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16 if self.use_bf16 else torch.float32,
                    enabled=self.use_bf16,
                ):
                    loss_tot, loss_up, loss_lo, val_loss, ent_mean = (
                        self._compute_batch_upper_lower_ppo_losses(batch)
                    )
                    need_grounding = self.config.mode == "cg_bufa" and (
                        grounding_coef > 0.0
                        or (
                            self._current_stage == 2
                            and float(self.config.task_grounding_coef_stage2) > 0.0
                        )
                    )
                    grd_loss = (
                        self._compute_grounding_loss(batch)
                        if need_grounding
                        else torch.zeros((), device=self.device, dtype=torch.float32)
                    )
                    reg_loss = (
                        self.compute_regenerative_loss()
                        if (self.config.mode == "cg_bufa" and self._current_stage == 2)
                        else torch.zeros((), device=self.device, dtype=torch.float32)
                    )

                if self.config.mode == "e2e_pcgrad_ppo":
                    # 计算共享 encoder 上的冲突梯度并执行 PCGrad 投影
                    g_up_raw = torch.autograd.grad(
                        loss_up, enc_params, retain_graph=True, allow_unused=True
                    )
                    g_lo_raw = torch.autograd.grad(
                        loss_lo, enc_params, retain_graph=True, allow_unused=True
                    )
                    gu_flat = _flatten_grads(g_up_raw, enc_params, self.device)
                    gl_flat = _flatten_grads(g_lo_raw, enc_params, self.device)
                    merged_enc_grad, _, cos_val = pcgrad_project(gu_flat, gl_flat)
                    grad_cosines.append(cos_val)

                    # 先对非 encoder 策略损失 + 价值损失 + 熵项正常反传，再用投影梯度覆盖 encoder 的策略梯度
                    total_loss = (
                        loss_up + loss_lo + self.config.vf_coef * val_loss - ent_coef * ent_mean
                    )
                    total_loss.backward()
                    # 单独提取 critic + entropy 对 encoder 的贡献，替换 encoder 梯度为 PCGrad 策略梯度 + 价值梯度
                    val_enc_raw = torch.autograd.grad(
                        self.config.vf_coef * val_loss - ent_coef * ent_mean,
                        enc_params,
                        retain_graph=False,
                        allow_unused=True,
                    ) if False else None
                    del val_enc_raw
                    # 减去未投影的 (gu_flat + gl_flat)，加上投影后的 merged_enc_grad，精确保留价值/熵梯度
                    delta_enc = merged_enc_grad - (gu_flat + gl_flat)
                    _unflatten_add_grad(delta_enc, enc_params)
                    pol_used = loss_up + loss_lo
                else:
                    # 机理诊断：在不干扰主梯度的情况下测量共享 encoder 上层与下层梯度余弦（首个 minibatch 采样以控开销）
                    if not grad_cosines:
                        g_up_d = torch.autograd.grad(
                            loss_up, enc_params, retain_graph=True, allow_unused=True
                        )
                        g_lo_d = torch.autograd.grad(
                            loss_lo, enc_params, retain_graph=True, allow_unused=True
                        )
                        _, _, cos_val = pcgrad_project(
                            _flatten_grads(g_up_d, enc_params, self.device),
                            _flatten_grads(g_lo_d, enc_params, self.device),
                        )
                        grad_cosines.append(cos_val)

                    pol_used = loss_tot
                    total_loss = (
                        pol_used
                        + self.config.vf_coef * val_loss
                        - ent_coef * ent_mean
                        + grd_loss
                        + reg_loss
                    )
                    total_loss.backward()

                trainable = [p for p in self.actor.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(self.config.max_grad_norm))
                self.optimizer.step()
                self.updates += 1
                if self.config.mode == "cg_bufa" and self._current_stage == 2:
                    self.stage2_updates += 1

                pol_losses.append(float(pol_used.detach().item()))
                val_losses.append(float(val_loss.detach().item()))
                grd_losses.append(float(grd_loss.detach().item()))
                ent_vals.append(float(ent_mean.detach().item()))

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

    def save_checkpoint(self, tag: str = "latest") -> Path:
        """保存完整断点续训检查点（含初始锚点、优化器与全套 RNG 状态）。"""
        ckpt_path = self.ckpt_dir / f"{self.config.mode}_s{self.config.seed}_{tag}.pt"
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
            "reward_rms": self.reward_rms.state_dict(),
            "completed_ep_rewards": list(self._completed_ep_rewards[-50:]),
            "rng_state": rng_state,
            "config": asdict(self.config),
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, ckpt_path: Path, *, restore_rng: bool = True) -> dict[str, Any]:
        """加载断点检查点并无缝恢复训练阶段、初始锚点、优化器与 RNG 状态。"""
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
        """执行完整 From-Scratch 训练循环（支持 --resume 续训）。"""
        t0 = perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        if resume_from is not None:
            self.load_checkpoint(Path(resume_from), restore_rng=True)

        start_steps = int(self.env_steps)
        target_steps = int(self.config.total_env_steps)
        last_metrics: dict[str, Any] = {}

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
            print(
                f"[{self.config.mode}|S{self._current_stage}] steps={self.env_steps}/{target_steps} "
                f"upd={self.updates} pol={last_metrics['policy_loss']:.4f} val={last_metrics['value_loss']:.4f} "
                f"grd={last_metrics['grounding_loss']:.4f} align={last_metrics['lower_frontier_align_acc']:.3f} "
                f"qwn={last_metrics['query_worker_weight_norm']:.3f} "
                f"cos={last_metrics['grad_cosine_upper_lower']:+.3f} dorm={last_metrics['dormant_ratio']:.3f} "
                f"vram={last_metrics['peak_vram_allocated_mb']:.1f}/{last_metrics['peak_vram_reserved_mb']:.1f}MB",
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
            "metrics_jsonl": str(self.metrics_path),
            "peak_vram_allocated_mb": vram_alloc,
            "peak_vram_reserved_mb": vram_res,
            "last_metrics": last_metrics,
        }
