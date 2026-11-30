"""基于 PyTorch Lightning 的工作三外部 PPO 图神经网络训练管线与统一策略适配器。

工程特性严格遵循用户规则：
1. 强制使用 lightning.LightningModule + lightning.Trainer 解耦模型、优化、损失与训练步，禁止百行裸训练循环；
2. RTX 4060 显存优化：训练阶段 CUDA 强制 BF16 AMP，micro_batch_size=16 × grad_accum_steps=4，评估阶段回落 FP32；
3. 精确两阶段（Phase A -> Phase B）无缝断点续训（保留模型、AdamW 动量与全部 RNG 状态）；
4. Rollout 与策略评估完全经由 VisibleOnlyEnvProxy，严格零未来泄露。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.data import DataLoader, Dataset

from apal.baselines_work3.drl.common_heads import (
    ExactResumeCheckpointer,
    MacroCandidate,
    Work3GraphCache,
    extract_macro_candidates,
)
from apal.baselines_work3.drl.daniel_sparse import DanielAPALModel
from apal.baselines_work3.drl.hgnn_drl import HGNNDRLModel
from apal.baselines_work3.drl.l2d_ppo import L2DAPALModel
from apal.baselines_work3.drl.training_scenarios import build_drl_training_specs
from apal.baselines_work3.harness import build_work3_env
from apal.baselines_work3.protocol import (
    PolicyCategory,
    PolicyDecisionMeta,
    WORK3_OFFICIAL_WEIGHTS,
    configure_rtx4060_runtime,
    load_baselines_config,
    lock_all_seeds,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch


def build_drl_model(
    algo: str,
    *,
    hidden_dim: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
) -> nn.Module:
    """按算法名构造变长图神经网络策略-价值模型。"""
    key = algo.strip().lower()
    if key == "l2d_ppo":
        return L2DAPALModel(hidden_dim=hidden_dim, num_layers=num_layers)
    if key == "hgnn_drl":
        return HGNNDRLModel(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
    if key == "daniel_apal":
        return DanielAPALModel(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
    raise ValueError(f"未知 PPO 图网络算法: {algo}")


@dataclass
class Work3RolloutStep:
    """单步轨迹缓存（图观测驻留 CPU，确保显存极低）。"""

    obs_cpu: Any
    candidates: list[MacroCandidate]
    chosen_macro_idx: int
    worker_steps: list[tuple[int, int, tuple[int, ...], tuple[int, ...], int]]
    old_log_prob: float
    old_value: float
    reward: float
    done: bool
    advantage: float = 0.0
    returns: float = 0.0


class Work3RolloutBuffer:
    """驻留 CPU 的 GAE 轨迹缓冲与优势标准化器。"""

    def __init__(self, *, gamma: float = 1.0, gae_lambda: float = 0.95) -> None:
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.steps: list[Work3RolloutStep] = []

    def __len__(self) -> int:
        return len(self.steps)

    def add(self, step: Work3RolloutStep) -> None:
        """追加单步（保证 obs_cpu 留在 CPU）。"""
        step.obs_cpu = step.obs_cpu.cpu()
        self.steps.append(step)

    def finalize(self, last_value: float = 0.0) -> None:
        """计算 GAE(lambda) 优势并做批内标准化。"""
        if not self.steps:
            return
        gae = 0.0
        next_val = float(last_value)
        for idx in range(len(self.steps) - 1, -1, -1):
            st = self.steps[idx]
            non_terminal = 0.0 if st.done else 1.0
            delta = float(st.reward) + self.gamma * next_val * non_terminal - float(st.old_value)
            gae = delta + self.gamma * self.gae_lambda * non_terminal * gae
            st.advantage = float(gae)
            st.returns = float(gae + float(st.old_value))
            next_val = float(st.old_value)

        advs = torch.tensor([s.advantage for s in self.steps], dtype=torch.float32)
        if advs.numel() > 1:
            std = float(advs.std(unbiased=False).item())
            mean = float(advs.mean().item())
            if std > 1e-8:
                for s in self.steps:
                    s.advantage = (float(s.advantage) - mean) / (std + 1e-8)


class _RolloutIndexDataset(Dataset[int]):
    """基于索引切分轨迹步的轻量 Dataset（避免 DataLoader 拼接变长异构图）。"""

    def __init__(self, indices: Sequence[int]) -> None:
        self._indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> int:
        return self._indices[idx]


def evaluate_step_log_prob_value_entropy(
    model: nn.Module,
    obs_dev: Any,
    candidates: Sequence[MacroCandidate],
    chosen_macro_idx: int,
    worker_steps: Sequence[tuple[int, int, tuple[int, ...], tuple[int, ...], int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """重新前向评估给定步的联合对数概率、状态价值与熵。"""
    h_t, h_w, h_s, g = model.encode(obs_dev)
    macro_logits = model.heads.score_macro_candidates(h_t, h_s, g, candidates)
    macro_dist = Categorical(logits=macro_logits.float())
    log_prob = macro_dist.log_prob(torch.tensor(int(chosen_macro_idx), device=macro_logits.device))
    entropy = macro_dist.entropy()

    for task_idx, station_idx, cand_indices, sel_indices, chosen_pos in worker_steps:
        w_logits = model.heads.score_worker_candidates(
            h_t,
            h_w,
            h_s,
            g,
            task_idx=task_idx,
            station_idx=station_idx,
            candidate_worker_indices=cand_indices,
            selected_worker_indices=sel_indices,
        )
        w_dist = Categorical(logits=w_logits.float())
        log_prob = log_prob + w_dist.log_prob(torch.tensor(int(chosen_pos), device=w_logits.device))
        entropy = entropy + w_dist.entropy()

    value = model.heads.estimate_value(g).float()
    return log_prob, value, entropy


class Work3BaselinePPOLightningModule(L.LightningModule):
    """符合工作三规范的 PyTorch Lightning PPO 训练模块（BF16 + 梯度累积）。"""

    def __init__(
        self,
        *,
        model: nn.Module,
        lr: float = 3.0e-4,
        clip_eps: float = 0.20,
        vf_coef: float = 0.50,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.50,
        grad_accum_steps: int = 4,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = float(lr)
        self.clip_eps = float(clip_eps)
        self.vf_coef = float(vf_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.use_bf16 = bool(use_bf16)
        self.automatic_optimization = False

        self._rollout_steps: list[Work3RolloutStep] = []
        self._accum_counter = 0
        self.optimization_updates = 0
        self.last_epoch_losses: list[float] = []

    def bind_rollout(self, steps: list[Work3RolloutStep]) -> None:
        """注入最新采集的 CPU 轨迹缓冲。"""
        self._rollout_steps = steps
        self._accum_counter = 0
        self.last_epoch_losses.clear()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.model.parameters(), lr=self.lr, eps=1e-5, weight_decay=1e-4)

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        del batch_idx
        opt = self.optimizers()
        step_indices = [int(i) for i in batch.tolist()]
        assert len(step_indices) > 0

        dev = self.device
        amp_enabled = self.use_bf16 and dev.type == "cuda"
        loss_sum = torch.zeros((), device=dev, dtype=torch.float32)

        for idx in step_indices:
            st = self._rollout_steps[idx]
            # 轨迹缓冲图必须常驻 CPU：clone 后再搬运，避免 PyG to() 原地泄漏到 CUDA
            obs_dev = st.obs_cpu.clone().to(dev)
            with torch.amp.autocast(
                device_type=dev.type,
                dtype=torch.bfloat16 if amp_enabled else torch.float32,
                enabled=amp_enabled,
            ):
                new_lp, new_v, entropy = evaluate_step_log_prob_value_entropy(
                    self.model,
                    obs_dev,
                    st.candidates,
                    st.chosen_macro_idx,
                    st.worker_steps,
                )

            old_lp = torch.tensor(float(st.old_log_prob), device=dev, dtype=torch.float32)
            adv = torch.tensor(float(st.advantage), device=dev, dtype=torch.float32)
            ret = torch.tensor(float(st.returns), device=dev, dtype=torch.float32)

            ratio = torch.exp(torch.clamp(new_lp - old_lp, min=-20.0, max=20.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2)
            value_loss = F.mse_loss(new_v, ret)
            step_loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
            loss_sum = loss_sum + step_loss

        micro_loss = loss_sum / float(len(step_indices))
        scaled_loss = micro_loss / float(self.grad_accum_steps)
        self.manual_backward(scaled_loss)
        self._accum_counter += 1
        self.last_epoch_losses.append(float(micro_loss.detach().item()))

        if self._accum_counter % self.grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)
            self.optimization_updates += 1

        self.log("train/ppo_loss", micro_loss.detach(), on_step=True, on_epoch=False, prog_bar=False)
        return micro_loss.detach()

    def on_train_epoch_start(self) -> None:
        self.model.train()

    def on_train_epoch_end(self) -> None:
        if self._accum_counter % self.grad_accum_steps != 0:
            opt = self.optimizers()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)
            self.optimization_updates += 1
            self._accum_counter = 0


class Work3DRLPolicyWrapper:
    """统一工作三图网络策略包装器（同时支持确定性评测与随机轨迹采样）。"""

    category: PolicyCategory = "drl_from_scratch"
    deterministic_rule: bool = False

    def __init__(
        self,
        *,
        name: str,
        model: nn.Module,
        device: torch.device | str = "cpu",
        deterministic: bool = True,
    ) -> None:
        self.name = str(name)
        self.model = model
        self.device = torch.device(device)
        self.deterministic = bool(deterministic)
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

    def select_action_with_trace(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        deterministic: bool | None = None,
    ) -> tuple[
        dict[str, Any],
        PolicyDecisionMeta,
        Any,
        list[MacroCandidate],
        int,
        list[tuple[int, int, tuple[int, ...], tuple[int, ...], int]],
        float,
        float,
    ]:
        """严格通过 VisibleOnlyEnvProxy 前向决策并记录 PPO 更新所需轨迹元数据。"""
        t0 = perf_counter()
        use_det = self.deterministic if deterministic is None else bool(deterministic)
        self.model.eval()
        data_cpu, builder = self._cache.build_observation(proxy, include_role_facts=False)
        candidates = extract_macro_candidates(proxy, builder)
        model_dev = next(self.model.parameters()).device
        self.device = model_dev
        # data_cpu 将写入轨迹缓冲，必须保持 CPU（PyG to() 原地搬运）
        data_dev = data_cpu.clone().to(model_dev)

        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            h_t, h_w, h_s, g = self.model.encode(data_dev)
            macro_logits = self.model.heads.score_macro_candidates(h_t, h_s, g, candidates)
            macro_dist = Categorical(logits=macro_logits.float())
            if use_det:
                chosen_idx = int(torch.argmax(macro_logits).item())
            else:
                chosen_idx = int(macro_dist.sample().item())
            total_lp = macro_dist.log_prob(torch.tensor(chosen_idx, device=macro_logits.device))
            value = float(self.model.heads.estimate_value(g).float().item())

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
                    w_logits = self.model.heads.score_worker_candidates(
                        h_t,
                        h_w,
                        h_s,
                        g,
                        task_idx=chosen.task_idx,
                        station_idx=chosen.station_idx,
                        candidate_worker_indices=cand_node_idx,
                        selected_worker_indices=selected_idx,
                    )
                    w_dist = Categorical(logits=w_logits.float())
                    if use_det:
                        pick_pos = int(torch.argmax(w_logits).item())
                    else:
                        pick_pos = int(w_dist.sample().item())
                    total_lp = total_lp + w_dist.log_prob(torch.tensor(pick_pos, device=w_logits.device))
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

        dt = float(perf_counter() - t0)
        return (
            action,
            PolicyDecisionMeta(decision_wall_sec=dt),
            data_cpu,
            candidates,
            chosen_idx,
            worker_steps,
            float(total_lp.item()),
            value,
        )

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        """标准 Work3BaselinePolicy 接口（默认评估走 FP32 确定性动作）。"""
        action, meta, *_ = self.select_action_with_trace(proxy, deterministic=True)
        return action, meta


def collect_ppo_rollout(
    *,
    policy: Work3DRLPolicyWrapper,
    specs: Sequence[dict[str, Any]],
    num_steps: int,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    start_spec_idx: int = 0,
) -> tuple[Work3RolloutBuffer, int]:
    """在官方环境上采样指定决策步数的 PPO Rollout（全程通过 VisibleOnlyEnvProxy）。"""
    buf = Work3RolloutBuffer(gamma=gamma, gae_lambda=gae_lambda)
    spec_idx = int(start_spec_idx)
    while len(buf) < int(num_steps):
        spec = specs[spec_idx % len(specs)]
        spec_idx += 1
        env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
        proxy = VisibleOnlyEnvProxy(env)
        policy.reset_episode(proxy, seed=43 + spec_idx)
        done = False
        ep_steps = 0
        while not done and len(buf) < int(num_steps) and ep_steps < 2000:
            prev_cost = float(env.cumulative_cost)
            (
                action,
                _,
                obs_cpu,
                cands,
                c_idx,
                w_steps,
                lp,
                val,
            ) = policy.select_action_with_trace(proxy, deterministic=False)
            _, _, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            reward = -(float(env.cumulative_cost) - prev_cost)
            buf.add(
                Work3RolloutStep(
                    obs_cpu=obs_cpu,
                    candidates=cands,
                    chosen_macro_idx=c_idx,
                    worker_steps=w_steps,
                    old_log_prob=lp,
                    old_value=val,
                    reward=reward,
                    done=done,
                )
            )
            ep_steps += 1
        if not done and len(buf) == int(num_steps):
            _, _, _, _, _, _, _, boot_v = policy.select_action_with_trace(proxy, deterministic=False)
            buf.finalize(last_value=boot_v)
            break
    else:
        buf.finalize(last_value=0.0)
    return buf, spec_idx


def train_ppo_two_stage(
    *,
    algo: str,
    output_dir: Path,
    seed: int = 43,
    phase: str = "phase_a",
    resume_from: Path | None = None,
    max_env_steps_override: int | None = None,
    rollout_steps_override: int | None = None,
    micro_batch_size_override: int | None = None,
    train_specs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """使用 PyTorch Lightning 执行 PPO 两阶段训练与断点精确续训。"""
    cfg = load_baselines_config("drl_two_stage")
    configure_rtx4060_runtime(vram_fraction=float(cfg.hardware.per_process_vram_fraction))
    lock_all_seeds(int(seed), deterministic_torch=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_drl_model(
        algo,
        hidden_dim=int(cfg.ppo.hidden_dim),
        num_layers=int(cfg.ppo.num_layers),
        num_heads=int(cfg.ppo.num_heads),
    ).to(device)

    pl_mod = Work3BaselinePPOLightningModule(
        model=model,
        lr=float(cfg.ppo.lr),
        clip_eps=float(cfg.ppo.clip_eps),
        vf_coef=float(cfg.ppo.vf_coef),
        ent_coef=float(cfg.ppo.ent_coef),
        max_grad_norm=float(cfg.ppo.max_grad_norm),
        grad_accum_steps=int(cfg.ppo.grad_accum_steps),
        use_bf16=(device.type == "cuda"),
    )
    opt = pl_mod.configure_optimizers()
    # 将手工优化器挂入单步 Lightning 训练流程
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
        pl_mod.optimization_updates = updates

    if max_env_steps_override is not None:
        add_steps = int(max_env_steps_override)
    elif phase == "phase_a":
        add_steps = int(cfg.two_stage_budget.phase_a_env_steps)
    else:
        add_steps = int(cfg.two_stage_budget.phase_b_env_steps)

    rollout_len = int(cfg.ppo.rollout_steps if rollout_steps_override is None else rollout_steps_override)
    micro_bs = int(cfg.ppo.micro_batch_size if micro_batch_size_override is None else micro_batch_size_override)
    ppo_epochs = int(cfg.ppo.ppo_epochs)

    specs = list(train_specs) if train_specs is not None else build_drl_training_specs(seed=int(seed))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    policy = Work3DRLPolicyWrapper(name=algo, model=model, device=device, deterministic=False)

    start_steps = int(env_steps)
    target_steps = start_steps + add_steps
    all_losses: list[float] = []

    while env_steps < target_steps:
        cur_rollout = min(rollout_len, target_steps - env_steps)
        buf, spec_idx = collect_ppo_rollout(
            policy=policy,
            specs=specs,
            num_steps=cur_rollout,
            gamma=float(cfg.ppo.gamma),
            gae_lambda=float(cfg.ppo.gae_lambda),
            start_spec_idx=spec_idx,
        )
        env_steps += len(buf)
        pl_mod.bind_rollout(buf.steps)

        # 使用预初始化好的 opt 绑定给 Lightning Trainer 的最小闭环
        class _BoundPPO(Work3BaselinePPOLightningModule):
            def configure_optimizers(self) -> torch.optim.Optimizer:
                return opt

        bound = _BoundPPO(
            model=model,
            lr=float(cfg.ppo.lr),
            clip_eps=float(cfg.ppo.clip_eps),
            vf_coef=float(cfg.ppo.vf_coef),
            ent_coef=float(cfg.ppo.ent_coef),
            max_grad_norm=float(cfg.ppo.max_grad_norm),
            grad_accum_steps=int(cfg.ppo.grad_accum_steps),
            use_bf16=(device.type == "cuda"),
        )
        bound.optimization_updates = updates
        bound.bind_rollout(buf.steps)

        ds = _RolloutIndexDataset(list(range(len(buf))))
        loader = DataLoader(ds, batch_size=min(micro_bs, len(ds)), shuffle=True, num_workers=0)
        trainer = L.Trainer(
            max_epochs=ppo_epochs,
            accelerator="gpu" if device.type == "cuda" else "cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(bound, train_dataloaders=loader)
        model.to(device)
        updates = int(bound.optimization_updates)
        all_losses.extend(bound.last_epoch_losses)

    checkpointer = ExactResumeCheckpointer(ckpt_dir, prefix=f"{algo}_s{seed}")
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
        "algo": algo,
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
