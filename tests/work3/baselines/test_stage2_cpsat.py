"""Stage 2 滚动 OR-Tools CP-SAT 与 Offline Oracle 精确求解器闭环验证。"""
from __future__ import annotations

import json

from apal.baselines_work3.cpsat import OfflineOracleCPSATPolicy, RollingHorizonCPSATPolicy
from apal.baselines_work3.harness import Work3FairEvalHarness


def test_stage2_rolling_and_oracle_cpsat_closed_loop(eval_harness: Work3FairEvalHarness) -> None:
    """验证滚动 CP-SAT 与 Offline Oracle 在 680/nominal 下可行、产出求解器状态分布并通过冷复算。"""
    rolling = RollingHorizonCPSATPolicy(budget_tier="iso_time")
    row_r, trace_r = eval_harness.evaluate_episode(
        rolling,
        condition="680/nominal",
        seed=43,
        budget_tier="iso_time_test",
        time_budget_sec=2.5,
        save_trace=True,
    )
    assert row_r["feasible"] is True
    assert row_r["algo_category"] == "cpsat_online"
    assert isinstance(row_r["cpsat_improved_over_hint_count"], int)
    dist_r = json.loads(row_r["solver_status_dist_json"])
    assert len(dist_r) > 0
    rep_r = eval_harness.cold_replay_trace(trace_r)
    assert rep_r["err_J"] <= 1e-6

    oracle = OfflineOracleCPSATPolicy()
    row_o, trace_o = eval_harness.evaluate_episode(
        oracle,
        condition="680/nominal",
        seed=43,
        budget_tier="offline_oracle_test",
        time_budget_sec=3.0,
        save_trace=True,
    )
    assert row_o["feasible"] is True
    assert row_o["algo_category"] == "cpsat_offline_oracle"
    rep_o = eval_harness.cold_replay_trace(trace_o)
    assert rep_o["err_J"] <= 1e-6
