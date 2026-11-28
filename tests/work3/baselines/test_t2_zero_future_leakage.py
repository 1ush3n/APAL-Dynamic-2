"""T2 零未来信息泄露跨全品类对比算法证伪测试（篡改未触发未来 tau > 0 场景）。"""
from __future__ import annotations

import copy
import heapq
from typing import Any

from apal.baselines_work3.cpsat.rolling_cpsat import RollingHorizonCPSATPolicy
from apal.baselines_work3.drl import (
    DanielAPALModel,
    GraphDDQNModel,
    HGNNDRLModel,
    L2DAPALModel,
    Work3DRLPolicyWrapper,
)
from apal.baselines_work3.drl.graph_ddqn import GraphDDQNPolicyAdapter
from apal.baselines_work3.harness import build_work3_env
from apal.baselines_work3.metaheuristics import (
    GAWork3Policy,
    QLPSOAPALPolicy,
    SAWork3Policy,
    TwoStageALNSPolicy,
)
from apal.baselines_work3.method_comparisons import C43LookaheadPolicy, HADDRLModel, HADDRLPolicyWrapper
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS, lock_all_seeds
from apal.baselines_work3.rules import (
    ATCRule,
    EDDRepairRule,
    MPRHRule,
    MWKRLWRRule,
    NoRescheduleRule,
    SPTRepairRule,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.event_queue import EventType, SimulationEvent


def _tamper_future_scenario(env: Any) -> None:
    """在不修改 t=0 当前可见状态的前提下，剧烈篡改未来未触发扰动事件及事件负载。"""
    now = float(env.state.current_time)
    tol = float(env.tolerance)
    for ev in env.event_queue._heap:
        if ev.event_type == EventType.DISTURBANCE and float(ev.timestamp) > now + tol:
            ev.payload = dict(ev.payload, __tampered_future_flag__=999999.0, delay=999.0)
    # 向未来时刻 tau = 500.0 注入额外未触发 DISTURBANCE 事件
    env.event_queue._event_counter += 1
    heapq.heappush(
        env.event_queue._heap,
        SimulationEvent(
            timestamp=now + 500.0,
            priority=int(EventType.DISTURBANCE),
            event_id=int(env.event_queue._event_counter),
            event_type=EventType.DISTURBANCE,
            payload={"tampered": True, "station_id": 2, "delay": 88.0},
        ),
    )


def test_t2_all_online_categories_invariant_to_future_tampering(
    main_specs: dict[str, dict[str, Any]],
    c43_actor_cpu: Any,
) -> None:
    """对同一环境与未来 tau>0 被篡改环境分别运行全品类在线策略，决策必须比特级完全一致。"""
    spec = main_specs["680/public_release"]
    env_clean = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    env_tampered = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    _tamper_future_scenario(env_tampered)

    proxy_clean = VisibleOnlyEnvProxy(env_clean)
    proxy_tampered = VisibleOnlyEnvProxy(env_tampered)

    # 先验证代理构造的图观测与克隆环境在未来篡改前后完全一致
    clone_a = proxy_clean.clone_visible_only()
    clone_b = proxy_tampered.clone_visible_only()
    assert clone_a.state.snapshot() == clone_b.state.snapshot()
    assert len(clone_a.event_queue._heap) == len(clone_b.event_queue._heap)

    lock_all_seeds(43)
    l2d = L2DAPALModel(hidden_dim=32, num_layers=1)
    hgnn = HGNNDRLModel(hidden_dim=32, num_layers=1, num_heads=2)
    daniel = DanielAPALModel(hidden_dim=32, num_layers=1, num_heads=2)
    ddqn = GraphDDQNModel(hidden_dim=32, num_layers=1, num_heads=2)
    had = HADDRLModel(hidden_dim=32, num_layers=1, num_heads=2)

    policies: list[Any] = [
        NoRescheduleRule(),
        SPTRepairRule(),
        EDDRepairRule(),
        MWKRLWRRule(),
        ATCRule(),
        MPRHRule(),
        RollingHorizonCPSATPolicy(budget_tier="iso_time"),
        GAWork3Policy(budget_tier="iso_time"),
        SAWork3Policy(budget_tier="iso_time"),
        QLPSOAPALPolicy(budget_tier="iso_time"),
        TwoStageALNSPolicy(budget_tier="iso_time"),
        Work3DRLPolicyWrapper(name="L2D-PPO", model=l2d, device="cpu", deterministic=True),
        Work3DRLPolicyWrapper(name="HGNN-DRL", model=hgnn, device="cpu", deterministic=True),
        Work3DRLPolicyWrapper(name="DANIEL-APAL", model=daniel, device="cpu", deterministic=True),
        GraphDDQNPolicyAdapter(name="Graph-DDQN", model=ddqn, device="cpu"),
        HADDRLPolicyWrapper(model=had, device="cpu", deterministic=True),
        C43LookaheadPolicy(actor=c43_actor_cpu, tier="iso_time", top_k=2, rollout_horizon_steps=3),
    ]

    for pol in policies:
        budget = 0.25 if pol.category in ("cpsat_online", "metaheuristic") else 2.0
        lock_all_seeds(43)
        pol.reset_episode(proxy_clean, seed=43, time_budget_sec=budget)
        act_clean, _ = pol.select_action(proxy_clean)

        lock_all_seeds(43)
        pol.reset_episode(proxy_tampered, seed=43, time_budget_sec=budget)
        act_tampered, _ = pol.select_action(proxy_tampered)

        assert act_clean == act_tampered, (
            f"策略 {pol.name} 出现未来信息泄露或非确定性偏差: clean={act_clean} vs tampered={act_tampered}"
        )
