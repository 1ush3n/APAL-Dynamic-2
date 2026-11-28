"""Stage 2 滚动 OR-Tools CP-SAT 与 Offline Oracle 精确求解器闭环验证。"""
from __future__ import annotations

import heapq
import json
from typing import Any

from apal.baselines_work3.cpsat import OfflineOracleCPSATPolicy, RollingHorizonCPSATPolicy
from apal.baselines_work3.harness import Work3FairEvalHarness, build_work3_env
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.event_queue import EventType, SimulationEvent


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


def test_stage2_oracle_sees_future_disturbance_and_aligns_eval_clone(
    main_specs: dict[str, dict[str, Any]],
) -> None:
    """回归 P0-2：验证 Online 严格零泄露、Oracle 提前读取未来 DISTURBANCE 且 sol_j/hint_j 同口径克隆。"""
    env = build_work3_env(main_specs["680/public_release"], weights=WORK3_OFFICIAL_WEIGHTS)
    cands = env.get_action_candidates_with_masks()
    target_tk = cands[0][0].task_key

    env.event_queue._event_counter += 1
    heapq.heappush(
        env.event_queue._heap,
        SimulationEvent(
            timestamp=float(env.state.current_time) + 20.0,
            priority=int(EventType.DISTURBANCE),
            event_id=int(env.event_queue._event_counter),
            event_type=EventType.DISTURBANCE,
            payload={
                "scenario_id": "FUTURE_REG_P02",
                "recovery_time": float(env.state.current_time) + 250.0,
                "affected_task_keys": [target_tk],
            },
        ),
    )

    proxy = VisibleOnlyEnvProxy(env)
    online = RollingHorizonCPSATPolicy(budget_tier="iso_time")
    oracle = OfflineOracleCPSATPolicy()

    assert online._oracle_ready_time_overrides(proxy) == {}
    oracle_ov = oracle._oracle_ready_time_overrides(proxy)
    assert target_tk in oracle_ov
    assert oracle_ov[target_tk] >= float(env.state.current_time) + 250.0 - 1e-6

    # 在线克隆必须剥离该未来 DISTURBANCE，Oracle 克隆必须保留以实现同口径比较
    online_clone = online._clone_for_eval(proxy)
    oracle_clone = oracle._clone_for_eval(proxy)
    has_future_online = any(
        ev.event_type == EventType.DISTURBANCE and float(ev.timestamp) > float(env.state.current_time) + 1.0
        for ev in online_clone.event_queue._heap
    )
    has_future_oracle = any(
        ev.event_type == EventType.DISTURBANCE and float(ev.timestamp) > float(env.state.current_time) + 1.0
        for ev in oracle_clone.event_queue._heap
    )
    assert has_future_online is False
    assert has_future_oracle is True
