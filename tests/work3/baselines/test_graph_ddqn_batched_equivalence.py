"""Work3 Graph-DDQN 微批合批数学等价性、观测复用与周期断点回归单元测试。"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import torch

from apal.baselines_work3.drl.common_heads import extract_macro_candidates
from apal.baselines_work3.drl.graph_ddqn import (
    DDQNTransition,
    GraphDDQNAPALAgent,
    train_graph_ddqn_two_stage,
)
from apal.baselines_work3.drl.training_scenarios import build_drl_training_specs
from apal.baselines_work3.harness import build_work3_env
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS, load_baselines_config
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy


def _collect_real_transitions(
    agent: GraphDDQNAPALAgent,
    specs: list[dict],
    *,
    num_transitions: int = 8,
    seed: int = 43,
) -> list[DDQNTransition]:
    """从真实 680 + 283 训练工况采集含混合规模与终止标记的 transition 列表。"""
    rng = random.Random(seed)
    transitions: list[DDQNTransition] = []
    per_spec = max(1, num_transitions // len(specs))
    for spec in specs:
        env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
        proxy = VisibleOnlyEnvProxy(env)
        for step in range(per_spec):
            action, obs_cpu, cands, c_idx, w_steps = agent.select_training_action(
                proxy, epsilon=0.3, rng=rng
            )
            prev_cost = float(env.cumulative_cost)
            _, _, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated) or (step == per_spec - 1 and len(transitions) == num_transitions - 1)
            reward = -(float(env.cumulative_cost) - prev_cost)
            if not done:
                next_obs_cpu, next_builder = agent.graph_cache.build_observation(
                    proxy, include_role_facts=False
                )
                next_cands = extract_macro_candidates(proxy, next_builder)
            else:
                next_obs_cpu = None
                next_cands = []
            transitions.append(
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
            if len(transitions) >= num_transitions:
                break
        if len(transitions) >= num_transitions:
            break
    assert len(transitions) == num_transitions
    return transitions


def test_graph_ddqn_batched_train_step_matches_serial_reference() -> None:
    """固定随机种子与相同 8 条真实 transition（680+283 混合），验证 FP32 合批与逐条参考的 loss 与梯度误差 < 1e-4。"""
    torch.manual_seed(43)
    specs_all = build_drl_training_specs(seed=43)
    s680 = next(s for s in specs_all if str(s["dataset_scale"]) == "680")
    s283 = next(s for s in specs_all if str(s["dataset_scale"]) == "283")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent_batched = GraphDDQNAPALAgent(
        hidden_dim=32, num_layers=2, num_heads=2, lr=3e-4, micro_batch_size=8, device=device
    )
    agent_serial = GraphDDQNAPALAgent(
        hidden_dim=32, num_layers=2, num_heads=2, lr=3e-4, micro_batch_size=1, device=device
    )
    # 同步完全一致的在线网络与目标网络权重
    agent_serial.online_net.load_state_dict(copy.deepcopy(agent_batched.online_net.state_dict()))
    agent_serial.target_net.load_state_dict(copy.deepcopy(agent_batched.target_net.state_dict()))

    batch = _collect_real_transitions(agent_batched, [s680, s283], num_transitions=8, seed=43)

    # 在 FP32 下分别运行合批 (micro_batch_size=8) 与逐条串行参考 (micro_batch_size=1)
    m_batched = agent_batched.train_step(batch, micro_batch_size=8, use_bf16=False)
    m_serial = agent_serial.train_step(batch, micro_batch_size=1, use_bf16=False)

    loss_diff = abs(float(m_batched["loss"]) - float(m_serial["loss"]))
    assert loss_diff < 1e-4, f"合批与串行 loss 差异过大: {loss_diff}"

    max_grad_diff = 0.0
    max_param_diff = 0.0
    for (n1, p1), (n2, p2) in zip(
        agent_batched.online_net.named_parameters(),
        agent_serial.online_net.named_parameters(),
        strict=True,
    ):
        assert n1 == n2
        if p1.grad is not None and p2.grad is not None:
            gdiff = float((p1.grad - p2.grad).abs().max().item())
            if gdiff > max_grad_diff:
                max_grad_diff = gdiff
        pdiff = float((p1.detach() - p2.detach()).abs().max().item())
        if pdiff > max_param_diff:
            max_param_diff = pdiff

    assert max_grad_diff < 1e-4, f"合批与串行梯度最大绝对误差超限: {max_grad_diff}"
    assert max_param_diff < 1e-4, f"合批与串行参数更新最大误差超限: {max_param_diff}"

    # 确认回放池 CPU 观测未被原地搬上 CUDA
    for tr in batch:
        assert tr.obs_cpu["task"].x.device.type == "cpu"
        if tr.next_obs_cpu is not None:
            assert tr.next_obs_cpu["task"].x.device.type == "cpu"


def test_graph_ddqn_periodic_checkpoint_and_obs_reuse(tmp_path: Path) -> None:
    """验证观测复用动作一致、周期 latest.pt 落盘，以及 phase_b 从 latest.pt 续训精确封顶 65,536 步。"""
    specs_all = build_drl_training_specs(seed=43)
    s680 = next(s for s in specs_all if str(s["dataset_scale"]) == "680")

    # 1. 验证观测复用前后动作与 worker_steps 完全一致
    torch.manual_seed(43)
    agent = GraphDDQNAPALAgent(hidden_dim=32, num_layers=1, num_heads=2, device="cpu")
    env = build_work3_env(s680, weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)
    obs_pre, builder_pre = agent.graph_cache.build_observation(proxy, include_role_facts=False)
    cands_pre = extract_macro_candidates(proxy, builder_pre)

    act1, _, _, idx1, ws1 = agent.select_training_action(
        proxy, epsilon=0.0, rng=random.Random(7)
    )
    act2, _, _, idx2, ws2 = agent.select_training_action(
        proxy,
        epsilon=0.0,
        rng=random.Random(7),
        precomputed_obs=obs_pre,
        precomputed_cands=cands_pre,
        precomputed_builder=builder_pre,
    )
    assert act1 == act2
    assert idx1 == idx2
    assert ws1 == ws2

    # 2. 验证周期 latest.pt 原子落盘
    res_a = train_graph_ddqn_two_stage(
        output_dir=tmp_path / "ddqn_run",
        seed=43,
        phase="phase_a",
        max_env_steps_override=12,
        train_specs=[s680],
        save_every_steps=6,
        micro_batch_size=4,
    )
    latest_pt = tmp_path / "ddqn_run" / "checkpoints" / "graph_ddqn_s43_latest.pt"
    assert res_a["end_env_steps"] == 12
    assert latest_pt.is_file()
    assert latest_pt.with_suffix(".sha256").is_file()

    # 3. 验证 phase_b 从中途 latest.pt 续训时总目标步数精确封顶为 phase_a + phase_b (65,536)，不重复叠加
    cfg = load_baselines_config("drl_two_stage")
    expected_total_b = int(cfg.two_stage_budget.phase_a_env_steps) + int(
        cfg.two_stage_budget.phase_b_env_steps
    )
    mid_agent = res_a["agent"]
    mid_agent.env_steps = expected_total_b - 4  # 距离 65,536 仅剩 4 步
    mid_latest = mid_agent.save_checkpoint(
        tmp_path / "ddqn_mid" / "checkpoints",
        prefix="graph_ddqn_s43",
        tag="latest",
        phase="phase_b",
        extra={"epsilon": 0.05},
    )
    res_b = train_graph_ddqn_two_stage(
        output_dir=tmp_path / "ddqn_b_resume",
        seed=43,
        phase="phase_b",
        resume_from=mid_latest,
        max_env_steps_override=None,
        train_specs=[s680],
        save_every_steps=4096,
        micro_batch_size=4,
    )
    assert res_b["start_env_steps"] == expected_total_b - 4
    assert res_b["end_env_steps"] == expected_total_b
