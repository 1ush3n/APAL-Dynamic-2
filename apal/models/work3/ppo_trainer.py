"""工作三 条件分支 PPO 训练器 (Task 7.2)。

核心数学模型与技术规范：
依据《方法设计确认稿》第 4 节（条件分支自回归强化学习网络训练）：
1. 目标函数与损失分解：
   L_total(θ) = L_clip(θ) + c_1 · L_vf(θ) - c_2 · H(π_θ)
   - 截断代理策略损失:
     r_t(θ) = exp(log π_θ(a_t|s_t) - log π_old(a_t|s_t))
     L_clip(θ) = - E [ min( r_t(θ) A_t, clip(r_t(θ), 1-ε, 1+ε) A_t ) ]
   - 价值函数损失:
     L_vf(θ) = 0.5 · E [ (V_θ(s_t) - V_target(s_t))^2 ]
   - 条件动作熵奖励 (鼓励多分支与多工人指针探索):
     H(π_θ) = E [ H(π_task) + H(π_branch) + I(branch==STAY) · (Σ H(π_w) + H(π_align)) ]
2. 梯度稳定与裁剪：
   - 最大梯度范数裁剪 (max_grad_norm = 0.5)；
   - 学习率预热与自适应衰减支持；
   - 数值稳定性断言与 NaN/Inf 熔断防护。
"""

from __future__ import annotations

import logging
from typing import Any

from apal.runtime import legacy_pickle
import torch
import torch.nn as nn
import torch.nn.functional as F

from apal.models.work3.actor_critic import ActorCriticWork3
from apal.models.work3.graph_builder import (
    GRAPH_FEATURE_DIMS,
    GRAPH_FEATURE_SCHEMA,
    GRAPH_FEATURE_VERSION,
    get_graph_feature_schema_hash,
    validate_checkpoint_graph_feature_schema,
)
from apal.models.work3.ppo_buffer import RolloutBufferWork3

logger = logging.getLogger(__name__)
PPO_CHECKPOINT_VERSION = "work3_actor_time_v3"
QUERY_PPO_CHECKPOINT_VERSION = "work3_actor_query_v1"


class PPOTrainerWork3:
    """工作三 条件分支自回归 PPO 策略优化训练器。"""

    def __init__(
        self,
        actor_critic: ActorCriticWork3,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        time_head: nn.Module | None = None,
        time_loss_coef: float = 0.0,
        device: str | torch.device = "cpu",
        create_optimizer: bool = True,
    ) -> None:
        self.actor_critic = actor_critic
        if actor_critic.condition_queries and time_head is not None:
            raise ValueError("QUERY方法不接受时间辅助头")
        self.clip_eps = float(clip_eps)
        self.vf_coef = float(vf_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.time_head = time_head
        self.time_loss_coef = float(time_loss_coef)
        self.device = torch.device(device)

        self.actor_critic.to(self.device)
        if self.time_head is not None:
            self.time_head.to(self.device)
        self.optimized_parameters: list[nn.Parameter] = list(self.actor_critic.parameters())
        if self.time_head is not None:
            actor_parameter_ids = {id(parameter) for parameter in self.optimized_parameters}
            self.optimized_parameters.extend(
                parameter
                for parameter in self.time_head.parameters()
                if id(parameter) not in actor_parameter_ids
            )
        self.optimizer: torch.optim.Optimizer | None = None
        if create_optimizer:
            self.optimizer = torch.optim.AdamW(
                self.optimized_parameters,
                lr=lr,
                eps=1e-5,
                weight_decay=1e-4,
            )

    def compute_time_auxiliary_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        """在采样快照上计算共享图表征的有符号时间监督损失。"""
        if self.time_head is None:
            raise RuntimeError("未配置时间残差头，不能计算时间辅助损失")
        state_feats = batch["state_feats"].to(self.device)
        graph_snapshots = batch["graph_snapshots"]
        worker_ids = batch.get("worker_ids", [0] * state_feats.size(0))
        episode_ids = batch["episode_ids"]
        cycle_ids = batch["cycle_ids"]
        decision_ids = batch["decision_ids"]
        assert state_feats.ndim == 2
        assert len(graph_snapshots) == state_feats.size(0)
        assert len(worker_ids) == state_feats.size(0)
        assert len(episode_ids) == state_feats.size(0)
        assert len(cycle_ids) == state_feats.size(0)
        assert len(decision_ids) == state_feats.size(0)
        decision_keys = tuple(zip(worker_ids, episode_ids, decision_ids, strict=True))
        if len(set(decision_keys)) != len(decision_keys):
            raise ValueError("时间监督批次含重复(worker_id, episode_id, decision_id)")

        shared_features = torch.stack([
            self.actor_critic.encode_shared_representation(
                state_feats[index],
                graph_snapshots[index],
            )
            for index in range(state_feats.size(0))
        ])

        current_masks = batch.get("current_target_masks")
        if current_masks is not None:
            current_masks = current_masks.to(device=self.device, dtype=torch.bool)
        elif "target_residuals" in batch:
            targets_raw = batch["target_residuals"].to(self.device)
            current_masks = torch.isfinite(targets_raw)
        else:
            current_masks = torch.zeros(state_feats.size(0), dtype=torch.bool, device=self.device)

        has_current = bool(current_masks.any().item())
        current_loss: torch.Tensor | None = None
        if has_current:
            targets = batch["target_residuals"].to(self.device)
            predictions = self.time_head(shared_features[current_masks])
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                current_loss = F.smooth_l1_loss(
                    predictions.float(),
                    targets[current_masks].float(),
                    beta=0.01,
                    reduction="mean",
                )

        next_masks = batch.get("next_cycle_masks")
        if next_masks is not None:
            next_masks = next_masks.to(device=self.device, dtype=torch.bool)

        has_next = False
        next_loss: torch.Tensor | None = None
        if (
            "target_next_residuals" in batch
            and hasattr(self.time_head, "predict_next_cycle_residuals")
        ):
            next_targets = batch["target_next_residuals"].to(self.device)
            if next_masks is not None:
                has_next = bool(next_masks.any().item())
                if has_next:
                    row_mask = next_masks.any(dim=-1)
                    next_preds = self.time_head.predict_next_cycle_residuals(shared_features[row_mask])
                    active_masks = next_masks[row_mask]
                    with torch.amp.autocast(device_type=self.device.type, enabled=False):
                        next_loss = F.smooth_l1_loss(
                            next_preds[active_masks].float(),
                            next_targets[row_mask][active_masks].float(),
                            beta=0.01,
                            reduction="mean",
                        )
            else:
                has_next = True
                next_preds = self.time_head.predict_next_cycle_residuals(shared_features)
                with torch.amp.autocast(device_type=self.device.type, enabled=False):
                    next_loss = F.smooth_l1_loss(
                        next_preds.float(),
                        next_targets.float(),
                        beta=0.01,
                        reduction="mean",
                    )

        if current_loss is not None and next_loss is not None:
            total_aux_loss = current_loss + next_loss
        elif current_loss is not None:
            total_aux_loss = current_loss
        elif next_loss is not None:
            total_aux_loss = next_loss
        else:
            total_aux_loss = 0.0 * shared_features.sum()

        with torch.no_grad():
            B = state_feats.size(0)
            row_curr_preds: list[float | None] = [None] * B
            row_curr_targets: list[float | None] = [None] * B
            row_curr_errors: list[float | None] = [None] * B
            if has_current:
                curr_idx = 0
                for i in range(B):
                    if current_masks[i]:
                        p_val = float(predictions[curr_idx].item())
                        t_val = float(targets[i].item())
                        row_curr_preds[i] = p_val
                        row_curr_targets[i] = t_val
                        row_curr_errors[i] = abs(p_val - t_val)
                        curr_idx += 1

            row_next_preds: list[list[float] | None] = [None] * B
            row_next_targets: list[list[float] | None] = [None] * B
            row_next_errors: list[list[float] | None] = [None] * B
            row_next_max_errors: list[float | None] = [None] * B
            if has_next and next_preds is not None:
                n_idx = 0
                for i in range(B):
                    is_active_row = bool(row_mask[i].item()) if next_masks is not None else True
                    if is_active_row:
                        preds_row = [float(x) for x in next_preds[n_idx].detach().cpu().tolist()]
                        targets_row = [float(x) for x in next_targets[i].detach().cpu().tolist()]
                        masks_row = [bool(m) for m in next_masks[i].detach().cpu().tolist()] if next_masks is not None else [True] * 5
                        errs_row = [
                            abs(p - t) if m else 0.0
                            for p, t, m in zip(preds_row, targets_row, masks_row)
                        ]
                        row_next_preds[i] = preds_row
                        row_next_targets[i] = targets_row
                        row_next_errors[i] = errs_row
                        active_errs = [e for e, m in zip(errs_row, masks_row) if m]
                        row_next_max_errors[i] = max(active_errs) if active_errs else 0.0
                        n_idx += 1

            self.last_aux_details = {
                "row_current_preds": row_curr_preds,
                "row_current_targets": row_curr_targets,
                "row_current_errors": row_curr_errors,
                "row_next_preds": row_next_preds,
                "row_next_targets": row_next_targets,
                "row_next_errors": row_next_errors,
                "row_next_max_errors": row_next_max_errors,
            }

        return total_aux_loss

    def compute_ppo_minibatch_loss(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """纯计算一个PPO minibatch的损失，不反传、不创建或更新优化器。"""
        state_feats = batch["state_feats"].to(self.device)
        time_urgencies = batch["time_urgencies"].to(self.device)
        old_log_probs = batch["old_log_probs"].to(self.device, dtype=torch.float32)
        advantages = batch["advantages"].to(self.device, dtype=torch.float32)
        target_values = batch["target_values"].to(self.device, dtype=torch.float32)
        assert state_feats.ndim == 2 and state_feats.size(-1) == 32
        assert time_urgencies.ndim == 2 and time_urgencies.size(0) == state_feats.size(0)
        assert time_urgencies.size(1) in (2, 7, 12)
        assert old_log_probs.shape == advantages.shape == target_values.shape == (
            state_feats.size(0),
        )

        values, new_log_probs, entropies = self.actor_critic.evaluate_action_log_probs(
            state_feats=state_feats,
            time_urgencies=time_urgencies,
            sample_records=batch["sample_records"],
        )
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            values = values.float()
            new_log_probs = new_log_probs.float()
            entropies = entropies.float()
            log_ratio = new_log_probs - old_log_probs
            ratio = torch.exp(log_ratio)
            surrogate = ratio * advantages
            clipped_surrogate = torch.clamp(
                ratio,
                1.0 - self.clip_eps,
                1.0 + self.clip_eps,
            ) * advantages
            policy_loss = -torch.min(surrogate, clipped_surrogate).mean()
            value_loss = 0.5 * F.mse_loss(values, target_values)
            entropy = entropies.mean()
            total_loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = (ratio.sub(1.0).abs() > self.clip_eps).float().mean()
        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "values": values,
            "new_log_probs": new_log_probs,
            "entropies": entropies,
            "ratio": ratio,
            "log_ratio": log_ratio,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
        }

    def train_step(
        self,
        buffer: RolloutBufferWork3,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        time_auxiliary_batch: dict[str, Any] | None = None,
        time_auxiliary_epochs: int = 1,
        time_auxiliary_batch_size: int = 64,
    ) -> dict[str, Any]:
        """使用缓冲区的 Rollout 经验执行一轮多 Epoch PPO 更新。

        Args:
            buffer: 已调用 finish_trajectory 的经验回放缓存
            ppo_epochs: 重放迭代轮数
            batch_size: mini-batch 样本大小

        Returns:
            训练过程诊断统计指标字典
        """
        self.actor_critic.train()
        if self.time_head is not None:
            self.time_head.train()

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        total_loss_val = 0.0
        total_kl = 0.0
        total_clip_frac = 0.0
        total_grad_norm = 0.0
        num_updates = 0
        sampling_replay_checked = False
        sampling_replay_max_abs_error: float | None = None
        sampling_replay_sample_count = 0
        if time_auxiliary_epochs < 0:
            raise ValueError("time_auxiliary_epochs不能为负数")
        if time_auxiliary_batch_size <= 0:
            raise ValueError("time_auxiliary_batch_size必须为正数")
        if self.optimizer is None:
            raise RuntimeError("当前PPOTrainer未创建优化器；请使用Lightning训练模块更新")

        for epoch in range(ppo_epochs):
            for batch in buffer.get_batches(batch_size=batch_size, shuffle=True):
                old_log_probs = batch["old_log_probs"].to(self.device)
                batch_losses = self.compute_ppo_minibatch_loss(batch)
                values = batch_losses["values"]
                new_log_probs = batch_losses["new_log_probs"]
                entropies = batch_losses["entropies"]

                if not sampling_replay_checked:
                    with torch.no_grad():
                        sampling_replay_max_abs_error = float(
                            (new_log_probs.detach() - old_log_probs).abs().max().item()
                        )
                    sampling_replay_sample_count = int(old_log_probs.numel())
                    sampling_replay_checked = True

                # 纯损失由共享计算路径给出；这里仅为旧入口执行优化步骤。
                log_ratio = batch_losses["log_ratio"]
                ratio = batch_losses["ratio"]
                policy_loss = batch_losses["policy_loss"]
                value_loss = batch_losses["value_loss"]
                entropy = batch_losses["entropy"]
                loss = batch_losses["total_loss"]

                # 7. 反向传播与梯度裁剪
                self.optimizer.zero_grad()
                loss.backward()

                # 梯度断言检查
                grad_norm = nn.utils.clip_grad_norm_(
                    self.optimized_parameters,
                    self.max_grad_norm,
                )

                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    logger.warning(f"梯度发生异常 (grad_norm={grad_norm})，跳过本 mini-batch 更新！")
                    continue

                self.optimizer.step()

                # 8. 统计诊断数据 (Q09: 直接复用纯损失计算返回的KL与裁剪率)
                approx_kl = float(batch_losses["approx_kl"].item())
                clip_frac = float(batch_losses["clip_fraction"].item())

                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy_loss += float(entropy.item())
                total_loss_val += float(loss.item())
                total_kl += approx_kl
                total_clip_frac += clip_frac
                total_grad_norm += float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm)
                num_updates += 1

        time_label_count = 0
        time_supervision_steps = 0
        total_time_loss = 0.0
        if time_auxiliary_batch is not None:
            if self.time_head is None:
                raise RuntimeError("收到时间标签批次，但训练器未配置时间头")
            time_label_count = (
                int(time_auxiliary_batch["state_feats"].size(0))
                if "state_feats" in time_auxiliary_batch
                else int(time_auxiliary_batch["target_residuals"].numel())
            )
            if time_label_count and self.time_loss_coef > 0.0:
                graph_snapshots = time_auxiliary_batch["graph_snapshots"]
                worker_ids = time_auxiliary_batch.get(
                    "worker_ids",
                    [0] * time_label_count,
                )
                episode_ids = time_auxiliary_batch["episode_ids"]
                cycle_ids = time_auxiliary_batch["cycle_ids"]
                decision_ids = time_auxiliary_batch["decision_ids"]
                if not (
                    len(graph_snapshots)
                    == len(worker_ids)
                    == len(episode_ids)
                    == len(cycle_ids)
                    == len(decision_ids)
                    == time_label_count
                ):
                    raise ValueError("时间监督批次的图与标签元数据长度不一致")
                decision_keys = tuple(zip(worker_ids, episode_ids, decision_ids, strict=True))
                if len(set(decision_keys)) != len(decision_keys):
                    raise ValueError(
                        "时间监督批次含重复(worker_id, episode_id, decision_id)"
                    )

                for _ in range(time_auxiliary_epochs):
                    indices = torch.randperm(time_label_count)
                    for start in range(0, time_label_count, time_auxiliary_batch_size):
                        batch_indices = indices[
                            start : start + time_auxiliary_batch_size
                        ].tolist()
                        auxiliary_minibatch = {
                            "state_feats": time_auxiliary_batch["state_feats"][batch_indices],
                            "graph_snapshots": [graph_snapshots[index] for index in batch_indices],
                            "target_residuals": time_auxiliary_batch["target_residuals"][batch_indices],
                            "worker_ids": [worker_ids[index] for index in batch_indices],
                            "episode_ids": [episode_ids[index] for index in batch_indices],
                            "cycle_ids": [cycle_ids[index] for index in batch_indices],
                            "decision_ids": [decision_ids[index] for index in batch_indices],
                        }
                        if "current_target_masks" in time_auxiliary_batch:
                            auxiliary_minibatch["current_target_masks"] = time_auxiliary_batch[
                                "current_target_masks"
                            ][batch_indices]
                        if "target_next_residuals" in time_auxiliary_batch:
                            auxiliary_minibatch["target_next_residuals"] = time_auxiliary_batch[
                                "target_next_residuals"
                            ][batch_indices]
                        if "next_cycle_masks" in time_auxiliary_batch:
                            auxiliary_minibatch["next_cycle_masks"] = time_auxiliary_batch[
                                "next_cycle_masks"
                            ][batch_indices]

                        has_curr = False
                        if "current_target_masks" in auxiliary_minibatch:
                            has_curr = bool(auxiliary_minibatch["current_target_masks"].any().item())
                        elif "target_residuals" in auxiliary_minibatch:
                            has_curr = bool(torch.isfinite(auxiliary_minibatch["target_residuals"]).any().item())

                        has_nxt = False
                        if "next_cycle_masks" in auxiliary_minibatch:
                            has_nxt = bool(auxiliary_minibatch["next_cycle_masks"].any().item())
                        elif "target_next_residuals" in auxiliary_minibatch:
                            has_nxt = bool(torch.isfinite(auxiliary_minibatch["target_next_residuals"]).any().item())

                        if not (has_curr or has_nxt):
                            continue

                        self.optimizer.zero_grad()
                        time_loss = self.compute_time_auxiliary_loss(auxiliary_minibatch)
                        auxiliary_loss = self.time_loss_coef * time_loss
                        auxiliary_loss.backward()
                        grad_norm = nn.utils.clip_grad_norm_(
                            self.optimized_parameters,
                            self.max_grad_norm,
                        )
                        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                            logger.warning(
                                "时间辅助梯度异常，跳过本辅助 mini-batch 更新！"
                            )
                            continue
                        self.optimizer.step()
                        total_time_loss += float(time_loss.item())
                        time_supervision_steps += 1

        k = max(1, num_updates)
        return {
            "policy_loss": total_policy_loss / k,
            "value_loss": total_value_loss / k,
            "entropy": total_entropy_loss / k,
            "total_loss": total_loss_val / k,
            "approx_kl": total_kl / k,
            "clip_fraction": total_clip_frac / k,
            "grad_norm": total_grad_norm / k,
            "time_loss": total_time_loss / max(1, time_supervision_steps),
            "time_label_count": time_label_count,
            "time_supervision_steps": time_supervision_steps,
            "time_supervision_epochs": (
                time_auxiliary_epochs if time_supervision_steps else 0
            ),
            "num_updates": num_updates,
            "sampling_replay_max_abs_error": sampling_replay_max_abs_error,
            "sampling_replay_sample_count": sampling_replay_sample_count,
        }

    def save_checkpoint(
        self,
        path: str,
        metadata: dict[str, Any] | None = None,
        *,
        training_state: dict[str, Any] | None = None,
    ) -> None:
        """保存推理/热启动权重；不承诺恢复完整训练状态。"""
        checkpoint: dict[str, Any] = {
            "checkpoint_version": QUERY_PPO_CHECKPOINT_VERSION if self.actor_critic.condition_queries else PPO_CHECKPOINT_VERSION,
            "checkpoint_role": "model_weights",
            "resume_capability": "non_exact",
            "graph_feature_version": GRAPH_FEATURE_VERSION,
            "graph_feature_dims": dict(GRAPH_FEATURE_DIMS),
            "graph_feature_schema": dict(GRAPH_FEATURE_SCHEMA),
            "graph_feature_schema_hash": get_graph_feature_schema_hash(GRAPH_FEATURE_SCHEMA),
            "actor_critic_state": self.actor_critic.state_dict(),
            "run_metadata": dict(metadata or {}),
            "policy_input_semantics": self.actor_critic.input_semantics(),
            "query_program_source": (None if self.actor_critic.query_program is None
                                     else self.actor_critic.query_program.fingerprint),
        }
        if self.actor_critic.condition_queries:
            checkpoint["query_feature_injection"] = self.actor_critic.query_feature_injection
            checkpoint["query_injection_scope"] = self.actor_critic.query_injection_scope
        if self.optimizer is not None:
            checkpoint["optimizer_state"] = self.optimizer.state_dict()
        if self.time_head is not None:
            checkpoint.update({
                "time_head_state": self.time_head.state_dict(),
                "time_head_model_version": "signed_residual_v1",
                "time_head_in_dim": int(getattr(self.time_head, "in_dim", -1)),
            })
        if training_state is not None:
            checkpoint["lightning_training_state"] = dict(training_state)
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> None:
        """加载模型/优化器权重；此操作不恢复环境和采样状态，不能精确续训。"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False, pickle_module=legacy_pickle)
        self.load_checkpoint_payload(checkpoint)

    def load_checkpoint_payload(self, checkpoint: dict[str, Any]) -> None:
        """校验输入语义并严格载入已经反序列化的检查点。"""
        from apal.models.work3.dcp_route1 import DCP_ROUTE1

        expected_semantics = self.actor_critic.input_semantics()
        observed_semantics = dict(checkpoint.get("policy_input_semantics", {"method_id": "historical_time_v3"}))
        if self.actor_critic.condition_queries:
            if checkpoint.get("query_feature_injection", True) is not self.actor_critic.query_feature_injection:
                raise ValueError("检查点的查询特征注入组与Actor不匹配")
            if checkpoint.get("query_injection_scope", "all") != self.actor_critic.query_injection_scope:
                raise ValueError("检查点的查询注入位置与Actor不匹配")
            from apal.envs.work3.scheduling_queries import QUERY_VERSION, CONDITION_NORMALIZATION
            observed_semantics.pop("query_program_hash", None)
            # 已发布v1只有来源绑定过严；归一化未改变，允许显式补全该历史字段。
            if observed_semantics.get("query_version") == QUERY_VERSION:
                observed_semantics.setdefault("condition_normalization", CONDITION_NORMALIZATION)
            if (self.actor_critic.state_fusion == DCP_ROUTE1
                    and checkpoint.get("query_program_source") != self.actor_critic.query_program.fingerprint):
                raise ValueError("路线一检查点的查询程序指纹不匹配")
        if observed_semantics != expected_semantics:
            raise ValueError("检查点输入语义不匹配；仅允许显式骨干热启动")
        validate_checkpoint_graph_feature_schema(checkpoint)
        self.actor_critic.load_state_dict(checkpoint["actor_critic_state"])
        if self.time_head is not None:
            if "time_head_state" not in checkpoint:
                raise ValueError("检查点缺少共享图时间头，不能作为完整工作三模型恢复")
            if checkpoint.get("time_head_model_version") != "signed_residual_v1":
                raise ValueError("检查点时间头不是有符号残差版本")
            self.time_head.load_state_dict(checkpoint["time_head_state"])
        elif "time_head_state" in checkpoint:
            raise ValueError("完整工作三检查点包含时间头，但当前训练器未配置时间头")
        if "optimizer_state" in checkpoint and self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
