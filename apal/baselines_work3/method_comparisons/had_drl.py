"""HAD-DRL 分层动作分解双资源 DRL 强对标（基于 2026 HAD-DRL 文献）。

结构设计：
1. 上层策略（Task-Station Dispatcher）：通过 SparseDanielEncoder + 宏观动作头决策 execute / postpone / advance；
2. 下层策略（Variable-Length Worker Allocator）：以上层动作嵌入与局部队列上下文为条件，通过变长注意力选择最优班组（零 max_w=16 截断）；
3. 低层训练期塑形奖励（仅限训练期，严禁污染评测账本）：依据 VisibleOnlyEnvProxy.query_fixed_team 即时完工工时差施加微弱梯度引导信号，
   全面覆盖 2338/3182 盲测外推与两阶段无缝续训。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from apal.baselines_work3.drl.common_heads import (
    ExactResumeCheckpointer,
    Work3GraphCache,
    Work3VariableLengthActionHeads,
    extract_macro_candidates,
)
from apal.baselines_work3.drl.daniel_sparse import SparseDanielEncoder
from apal.baselines_work3.drl.lightning_ppo import (
    Work3BaselinePPOLightningModule,
    Work3DRLPolicyWrapper,
    Work3RolloutBuffer,
    Work3RolloutStep,
    _RolloutIndexDataset,
)
from apal.baselines_work3.drl.training_scenarios import build_drl_training_specs
from apal.baselines_work3.harness import build_work3_env
from apal.baselines_work3.protocol import (
    WORK3_OFFICIAL_WEIGHTS,
    configure_rtx4060_runtime,
    load_baselines_config,
    lock_all_seeds,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy


class HADDRLModel(nn.Module):
    """分层解耦双资源 DRL 网络（共享编码 + 上层调度门控 + 下层变长工人头）。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = SparseDanielEncoder(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
        self.upper_context_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.heads = Work3VariableLengthActionHeads(hidden_dim=hidden_dim)

    def encode(self, data: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码异构图并用上层上下文门控调制全局与站位表征。"""
        h_t, h_w, h_s, g = self.encoder(data)
        gate = self.upper_context_gate(g)  # [1, D]
        h_w_mod = h_w * gate.expand_as(h_w)
        return h_t, h_w_mod, h_s, g


class HADDRLPolicyWrapper(Work3DRLPolicyWrapper):
    """HAD-DRL 闭环评估与采样适配器（继承零泄露策略协议）。"""

    def __init__(
        self,
        *,
        model: HADDRLModel,
        device: torch.device | str = "cpu",
        deterministic: bool = True,
    ) -> None:
        super().__init__(
            name="HAD-DRL-APAL",
            model=model,
            device=device,
            deterministic=deterministic,
        )


def _compute_visible_low_shaping(
    proxy: VisibleOnlyEnvProxy,
    action: dict[str, Any],
    shaping_coef: float,
) -> float:
    """仅利用可见代理已释放工时查询计算的低层班组快速响应塑形（仅供训练期使用）。"""
    if shaping_coef <= 0.0:
        return 0.0
    if "team" not in action or "task_key" not in action:
        return 0.0
    team = tuple(int(w) for w in action["team"])
    if not team:
        return 0.0
    res = proxy.query_fixed_team(str(action["task_key"]), team, align=int(action.get("align", 0)))
    if res.end is None:
        return 0.0
    # 局部工期越短、塑形微弱奖励越高（数量级 ~1e-2，绝不压倒主目标 J）
    span = max(0.0, float(res.end) - float(proxy.current_time))
    return -float(shaping_coef) * (span / 100.0)


def train_had_drl_two_stage(
    *,
    output_dir: Path,
    seed: int = 43,
    phase: str = "phase_a",
    resume_from: Path | None = None,
    max_env_steps_override: int | None = None,
    rollout_steps_override: int | None = None,
    micro_batch_size_override: int | None = None,
    train_specs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """HAD-DRL 两阶段 Lightning PPO 训练（严格保留低层塑形训练与官方无塑形评测隔离）。"""
    import lightning as L
    from torch.utils.data import DataLoader

    cfg = load_baselines_config("drl_two_stage")
    configure_rtx4060_runtime(vram_fraction=float(cfg.hardware.per_process_vram_fraction))
    lock_all_seeds(int(seed), deterministic_torch=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HADDRLModel(
        hidden_dim=int(cfg.ppo.hidden_dim),
        num_layers=int(cfg.ppo.num_layers),
        num_heads=int(cfg.ppo.num_heads),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.ppo.lr), eps=1e-5, weight_decay=1e-4)

    env_steps = 0
    updates = 0
    spec_idx = 0
    if resume_from is not None:
        resumer = ExactResumeCheckpointer(Path(resume_from).parent, prefix="resume")
        meta = resumer.load(
            Path(resume_from),
            model=model,
            optimizer=opt,
            map_location=device,
            restore_rng=True,
        )
        env_steps = int(meta["env_steps"])
        updates = int(meta["updates"])
        spec_idx = int(meta.get("extra", {}).get("spec_idx", 0))

    if max_env_steps_override is not None:
        add_steps = int(max_env_steps_override)
    elif phase == "phase_a":
        add_steps = int(cfg.two_stage_budget.phase_a_env_steps)
    else:
        add_steps = int(cfg.two_stage_budget.phase_b_env_steps)

    rollout_len = int(cfg.ppo.rollout_steps if rollout_steps_override is None else rollout_steps_override)
    micro_bs = int(cfg.ppo.micro_batch_size if micro_batch_size_override is None else micro_batch_size_override)
    shaping_coef = float(cfg.stage5.had_drl.low_shaping_coef)

    specs = list(train_specs) if train_specs is not None else build_drl_training_specs(seed=int(seed))
    policy = HADDRLPolicyWrapper(model=model, device=device, deterministic=False)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    start_steps = int(env_steps)
    target_steps = start_steps + add_steps
    all_losses: list[float] = []

    while env_steps < target_steps:
        cur_rollout = min(rollout_len, target_steps - env_steps)
        buf = Work3RolloutBuffer(gamma=float(cfg.ppo.gamma), gae_lambda=float(cfg.ppo.gae_lambda))
        while len(buf) < cur_rollout:
            spec = specs[spec_idx % len(specs)]
            spec_idx += 1
            env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
            proxy = VisibleOnlyEnvProxy(env)
            policy.reset_episode(proxy, seed=int(seed) + spec_idx)
            done = False
            ep_steps = 0
            while not done and len(buf) < cur_rollout and ep_steps < 2000:
                prev_cost = float(env.cumulative_cost)
                action, _, obs_cpu, cands, c_idx, w_steps, lp, val = policy.select_action_with_trace(
                    proxy, deterministic=False
                )
                r_low = _compute_visible_low_shaping(proxy, action, shaping_coef)
                _, _, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                r_main = -(float(env.cumulative_cost) - prev_cost)
                buf.add(
                    Work3RolloutStep(
                        obs_cpu=obs_cpu,
                        candidates=cands,
                        chosen_macro_idx=c_idx,
                        worker_steps=w_steps,
                        old_log_prob=lp,
                        old_value=val,
                        reward=r_main + r_low,
                        done=done,
                    )
                )
                ep_steps += 1
            if not done and len(buf) == cur_rollout:
                _, _, _, _, _, _, _, boot_v = policy.select_action_with_trace(proxy, deterministic=False)
                buf.finalize(last_value=boot_v)
                break
        else:
            buf.finalize(last_value=0.0)

        env_steps += len(buf)

        class _BoundHAD(Work3BaselinePPOLightningModule):
            def configure_optimizers(self) -> torch.optim.Optimizer:
                return opt

        pl_mod = _BoundHAD(
            model=model,
            lr=float(cfg.ppo.lr),
            clip_eps=float(cfg.ppo.clip_eps),
            vf_coef=float(cfg.ppo.vf_coef),
            ent_coef=float(cfg.ppo.ent_coef),
            max_grad_norm=float(cfg.ppo.max_grad_norm),
            grad_accum_steps=int(cfg.ppo.grad_accum_steps),
            use_bf16=(device.type == "cuda"),
        )
        pl_mod.optimization_updates = updates
        pl_mod.bind_rollout(buf.steps)

        ds = _RolloutIndexDataset(list(range(len(buf))))
        loader = DataLoader(ds, batch_size=min(micro_bs, len(ds)), shuffle=True, num_workers=0)
        trainer = L.Trainer(
            max_epochs=int(cfg.ppo.ppo_epochs),
            accelerator="gpu" if device.type == "cuda" else "cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(pl_mod, train_dataloaders=loader)
        model.to(device)
        updates = int(pl_mod.optimization_updates)
        all_losses.extend(pl_mod.last_epoch_losses)

    checkpointer = ExactResumeCheckpointer(ckpt_dir, prefix=f"had_drl_s{seed}")
    saved_pt = checkpointer.save(
        phase,
        model=model,
        optimizer=opt,
        scheduler=None,
        env_steps=env_steps,
        updates=updates,
        phase=phase,
        extra={"spec_idx": spec_idx},
    )
    peak_vram = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "algo": "had_drl",
        "phase": phase,
        "seed": int(seed),
        "start_env_steps": start_steps,
        "end_env_steps": int(env_steps),
        "updates": int(updates),
        "mean_loss": float(sum(all_losses) / max(1, len(all_losses))),
        "checkpoint": str(saved_pt),
        "peak_vram_mb": peak_vram,
        "model": model,
    }
