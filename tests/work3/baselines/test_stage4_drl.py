"""Stage 4 外部图神经网络 DRL 两阶段训练、SHA-256 断点精确续训与 BF16/FP32 规范测试。"""
from __future__ import annotations

from pathlib import Path

import torch

from apal.baselines_work3.drl import (
    Work3DRLPolicyWrapper,
    build_drl_training_specs,
    collect_locked_eval_scenario_fingerprints,
    train_ppo_two_stage,
)
from apal.baselines_work3.drl.graph_ddqn import train_graph_ddqn_two_stage
from apal.baselines_work3.harness import Work3FairEvalHarness


def test_stage4_ppo_and_ddqn_two_stage_resume_and_eval(
    tmp_path: Path,
    eval_harness: Work3FairEvalHarness,
) -> None:
    """验证 DANIEL-APAL Lightning PPO 与 Graph-DDQN 的 Phase A -> Phase B 断点精确续训与闭环评测。"""
    ppo_dir = tmp_path / "daniel_test"
    res_a = train_ppo_two_stage(
        algo="daniel_apal",
        output_dir=ppo_dir,
        seed=43,
        phase="phase_a",
        max_env_steps_override=16,
        rollout_steps_override=8,
        micro_batch_size_override=4,
    )
    assert res_a["start_env_steps"] == 0 and res_a["end_env_steps"] == 16
    ckpt_a = Path(res_a["checkpoint"])
    assert ckpt_a.is_file() and ckpt_a.with_suffix(".sha256").is_file()

    res_b = train_ppo_two_stage(
        algo="daniel_apal",
        output_dir=ppo_dir,
        seed=43,
        phase="phase_b",
        resume_from=ckpt_a,
        max_env_steps_override=16,
        rollout_steps_override=8,
        micro_batch_size_override=4,
    )
    assert res_b["start_env_steps"] == 16 and res_b["end_env_steps"] == 32

    pol = Work3DRLPolicyWrapper(
        name="DANIEL-APAL-Test",
        model=res_b["model"],
        device=next(res_b["model"].parameters()).device,
        deterministic=True,
    )
    row, trace = eval_harness.evaluate_episode(pol, condition="680/nominal", seed=43, save_trace=True)
    assert row["feasible"] is True
    rep = eval_harness.cold_replay_trace(trace)
    assert rep["err_J"] <= 1e-6

    ddqn_dir = tmp_path / "ddqn_test"
    ddqn_a = train_graph_ddqn_two_stage(
        output_dir=ddqn_dir,
        seed=43,
        phase="phase_a",
        max_env_steps_override=12,
    )
    assert ddqn_a["end_env_steps"] == 12
    ddqn_b = train_graph_ddqn_two_stage(
        output_dir=ddqn_dir,
        seed=43,
        phase="phase_b",
        resume_from=Path(ddqn_a["checkpoint"]),
        max_env_steps_override=12,
    )
    assert ddqn_b["start_env_steps"] == 12 and ddqn_b["end_env_steps"] == 24
    ddqn_pol = ddqn_b["agent"].as_policy(name="Graph-DDQN-Test")
    d_row, d_trace = eval_harness.evaluate_episode(ddqn_pol, condition="680/nominal", seed=43, save_trace=True)
    assert d_row["feasible"] is True
    assert eval_harness.cold_replay_trace(d_trace)["err_J"] <= 1e-6


def test_stage4_training_specs_zero_overlap_with_eval_panel() -> None:
    """回归 P0-1：确认 build_drl_training_specs 与 panel.json 锁定评测情景指纹严格零交集。"""
    locked_fps, locked_groups = collect_locked_eval_scenario_fingerprints()
    specs = build_drl_training_specs(seed=43, num_scenarios_per_base=8)
    assert len(specs) == 16
    train_fps = {str(s["scenario_sha256"]) for s in specs}
    assert not (train_fps & locked_fps), "训练与评测场景 SHA-256 发生泄露重叠！"
    for sp in specs:
        assert sp["scenario"] is not None
        assert float(sp["scenario"]["tau"]) > 0.0
        grp = (str(sp["baseline_sha256"]), tuple(sorted(str(k) for k in sp["scenario"]["affected_task_keys"])))
        assert grp not in locked_groups


def test_stage4_cli_phase_full_and_seeds_verify_only(tmp_path: Path) -> None:
    """回归 P1-3：验证 run_stage4_drl --phase full --seeds 43 真正串行跑通 phase_a -> phase_b。"""
    import json
    from scripts.work3.baselines.run_stage4_drl import main as stage4_main

    out_dir = tmp_path / "stage4_cli_full"
    rc = stage4_main(
        [
            "--algo",
            "l2d_ppo",
            "--phase",
            "full",
            "--seeds",
            "43",
            "--output-dir",
            str(out_dir),
            "--verify-only",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "stage4_main_industrial_full_s43_train_summary.json").read_text(encoding="utf-8"))
    assert [entry["phase"] for entry in summary] == ["phase_a", "phase_b"]
    assert summary[0]["end_env_steps"] == 16
    assert summary[1]["start_env_steps"] == 16 and summary[1]["end_env_steps"] == 32



def _graph_device(graph: object) -> str:
    return str(graph["task"].x.device.type)  # type: ignore[index]


def test_stage4_replay_and_rollout_graphs_stay_on_cpu_after_update() -> None:
    """回归：PyG HeteroData.to() 为原地搬运，采样/更新后回放池与轨迹缓冲图必须仍驻留 CPU。"""
    import random

    import lightning as L
    from torch.utils.data import DataLoader

    from apal.baselines_work3.drl.common_heads import extract_macro_candidates
    from apal.baselines_work3.drl.graph_ddqn import DDQNTransition, GraphDDQNAPALAgent
    from apal.baselines_work3.drl.lightning_ppo import (
        Work3BaselinePPOLightningModule,
        _RolloutIndexDataset,
        build_drl_model,
        collect_ppo_rollout,
    )
    from apal.baselines_work3.harness import build_work3_env
    from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS
    from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = build_drl_training_specs(seed=43, num_scenarios_per_base=1)
    rng = random.Random(43)

    # ---------- Graph-DDQN：选动作 -> 入池 -> 采样更新 ----------
    agent = GraphDDQNAPALAgent(hidden_dim=16, num_layers=1, num_heads=2, buffer_capacity=16, device=device)
    env = build_work3_env(specs[0], weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)
    for _ in range(4):
        action, obs_cpu, cands, c_idx, w_steps = agent.select_training_action(proxy, epsilon=0.5, rng=rng)
        assert _graph_device(obs_cpu) == "cpu"  # 入池前即为 CPU（防 select_training_action 原地泄漏）
        prev_cost = float(env.cumulative_cost)
        _, _, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        next_obs_cpu, next_cands = None, []
        if not done:
            proxy = VisibleOnlyEnvProxy(env)
            next_obs_cpu, next_builder = agent.graph_cache.build_observation(proxy, include_role_facts=False)
            next_cands = extract_macro_candidates(proxy, next_builder)
        agent.replay.push(
            DDQNTransition(
                obs_cpu=obs_cpu,
                candidates=cands,
                chosen_macro_idx=c_idx,
                worker_steps=w_steps,
                reward=-(float(env.cumulative_cost) - prev_cost),
                next_obs_cpu=next_obs_cpu,
                next_candidates=next_cands,
                done=done,
            )
        )
        if done:
            break

    batch = agent.replay.sample(len(agent.replay), rng)
    assert any(tr.next_obs_cpu is not None for tr in batch)
    metrics = agent.train_step(batch)
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    for tr in batch:
        assert _graph_device(tr.obs_cpu) == "cpu"
        if tr.next_obs_cpu is not None:
            assert _graph_device(tr.next_obs_cpu) == "cpu"

    # ---------- Lightning-PPO：采样轨迹 -> 单 epoch 更新 ----------
    model = build_drl_model("l2d_ppo", hidden_dim=16, num_layers=1).to(device)
    policy = Work3DRLPolicyWrapper(name="leak_test", model=model, device=device, deterministic=False)
    probe_proxy = VisibleOnlyEnvProxy(build_work3_env(specs[0], weights=WORK3_OFFICIAL_WEIGHTS))
    probe_obs = policy.select_action_with_trace(probe_proxy, deterministic=False)[2]
    assert _graph_device(probe_obs) == "cpu"  # 防 select_action_with_trace 原地泄漏

    buf, _ = collect_ppo_rollout(policy=policy, specs=specs, num_steps=4)
    module = Work3BaselinePPOLightningModule(model=model, grad_accum_steps=1, use_bf16=(device.type == "cuda"))
    module.bind_rollout(buf.steps)
    loader = DataLoader(_RolloutIndexDataset(list(range(len(buf)))), batch_size=len(buf), shuffle=False, num_workers=0)
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=loader)
    assert module.optimization_updates >= 1
    for st in buf.steps:
        assert _graph_device(st.obs_cpu) == "cpu"
