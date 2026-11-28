"""Stage 3 统一零泄露可行性保持解码器与六大元启发式基线（含 QLPSO-APAL 与 Two-Stage ALNS）测试。"""
from __future__ import annotations

from apal.baselines_work3.harness import Work3FairEvalHarness
from apal.baselines_work3.metaheuristics import (
    BeamWork3Policy,
    GAWork3Policy,
    IGWork3Policy,
    QLPSOAPALPolicy,
    SAWork3Policy,
    TwoStageALNSPolicy,
)


def test_stage3_all_metaheuristics_closed_loop(eval_harness: Work3FairEvalHarness) -> None:
    """快速短预算下验证 GA / SA / IG / Beam / QLPSO-APAL / Two-Stage ALNS 全部可行且冷复算精确。"""
    qlpso = QLPSOAPALPolicy(budget_tier="iso_time")
    alns = TwoStageALNSPolicy(budget_tier="iso_time")
    policies = [
        GAWork3Policy(budget_tier="iso_time"),
        SAWork3Policy(budget_tier="iso_time"),
        IGWork3Policy(budget_tier="iso_time"),
        BeamWork3Policy(budget_tier="iso_time"),
        qlpso,
        alns,
    ]
    for pol in policies:
        row, trace = eval_harness.evaluate_episode(
            pol,
            condition="680/nominal",
            seed=43,
            budget_tier="meta_test",
            time_budget_sec=1.2,
            save_trace=True,
        )
        assert row["feasible"] is True
        assert row["algo_category"] == "metaheuristic"
        rep = eval_harness.cold_replay_trace(trace)
        assert rep["err_J"] <= 1e-6 and rep["err_postpones"] == 0
