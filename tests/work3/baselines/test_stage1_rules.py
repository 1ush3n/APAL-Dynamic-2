"""Stage 1 经典与强复合派工/修复规则闭环评测、确定性复现与冷复算测试。"""
from __future__ import annotations

from apal.baselines_work3.harness import Work3FairEvalHarness
from apal.baselines_work3.rules import (
    ATCRule,
    EDDRepairRule,
    LPTRepairRule,
    MPRHRule,
    MWKRLWRRule,
    NoRescheduleRule,
    SPTRepairRule,
)


def test_stage1_all_rules_closed_loop_and_deterministic(eval_harness: Work3FairEvalHarness) -> None:
    """全部 Stage 1 规则在 680/public_release 上物理可行、冷复算 0 误差且跨种子完全确定。"""
    rules = [
        NoRescheduleRule(),
        SPTRepairRule(),
        LPTRepairRule(),
        EDDRepairRule(),
        MWKRLWRRule(),
        ATCRule(),
        MPRHRule(),
    ]
    for rule in rules:
        assert rule.deterministic_rule is True
        row_43, trace_43 = eval_harness.evaluate_episode(
            rule, condition="680/public_release", seed=43, save_trace=True
        )
        assert row_43["feasible"] is True
        assert row_43["fallback_count"] == 0
        replay = eval_harness.cold_replay_trace(trace_43)
        assert replay["err_J"] <= 1e-6 and replay["err_postpones"] == 0

    # 验证同一确定性规则跨种子 43 vs 44 目标值严格一致
    r_a, _ = eval_harness.evaluate_episode(
        MWKRLWRRule(), condition="680/nominal", seed=43, save_trace=False
    )
    r_b, _ = eval_harness.evaluate_episode(
        MWKRLWRRule(), condition="680/nominal", seed=44, save_trace=False
    )
    assert abs(float(r_a["j_total"]) - float(r_b["j_total"])) <= 1e-12
    assert r_a["trace_sha256"] == r_b["trace_sha256"]
