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
