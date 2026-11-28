"""T1 VisibleOnlyEnvProxy 只读零副作用严格测试。"""
from __future__ import annotations

import copy
from typing import Any

from apal.baselines_work3.drl.common_heads import Work3GraphCache
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy


def test_t1_proxy_all_queries_zero_side_effects(
    env_680_public: Any,
    c43_actor_cpu: Any,
) -> None:
    """连续调用代理全部查询、快照、构图与克隆接口前后，底层环境状态与事件队列严格 0 变化。"""
    env = env_680_public
    snap_before = env.state.snapshot()
    q_len_before = len(env.event_queue._heap)
    cost_before = float(env.cumulative_cost)
    step_before = int(env.step_count)
    dist_before = copy.deepcopy(env.disturbance_event_results)

    proxy = VisibleOnlyEnvProxy(env)
    cands = proxy.get_candidates_with_masks()
    assert len(cands) > 0
    _ = proxy.advance_available()

    tstate, _ = cands[0]
    w_elig = proxy.valid_team_workers(tstate.task_key, prefix=(), station_id=tstate.current_station)
    assert len(w_elig) >= int(tstate.demand)
    team = tuple(sorted(int(w) for w in w_elig[: int(tstate.demand)]))
    _ = proxy.duration_for_team(tstate.task_key, team)
    _ = proxy.query_fixed_team(tstate.task_key, team, align=0)

    _ = proxy.build_model_snapshot(c43_actor_cpu, allow_postpone=True)
    graph_cache = Work3GraphCache()
    g_data, builder = graph_cache.build_observation(proxy, include_role_facts=False)
    assert g_data["task"].x.shape[0] == len(builder.task_keys)

    cloned = proxy.clone_visible_only()
    assert cloned is not env

    assert env.state.snapshot() == snap_before
    assert len(env.event_queue._heap) == q_len_before
    assert float(env.cumulative_cost) == cost_before
    assert int(env.step_count) == step_before
    assert env.disturbance_event_results == dist_before
