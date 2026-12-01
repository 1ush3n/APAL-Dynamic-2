"""单工序惰性约束查询（lazy_worker_only）与 Graph-DDQN 显存口径回归测试。"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest
import torch

from apal.baselines_work3.drl.graph_ddqn import train_graph_ddqn_two_stage
from apal.baselines_work3.harness import (
    FrozenActorPolicyAdapter,
    build_work3_env,
    load_suite_specs,
)
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch
from apal.envs.work3.decision_snapshot import build_decision_snapshot
from apal.envs.work3.query_program import LazyCompletionTable, load_condition_program
from apal.envs.work3.scheduling_queries import QueryStatus, SchedulingQueries
from apal.evaluation.query import evaluate_query_trajectory
from apal.models.work3.actor_critic import ActorCriticWork3


@contextmanager
def _count_completions() -> Iterator[list[int]]:
    """无侵入统计 SchedulingQueries.completions 实际调用次数。"""
    counter = [0]
    orig = SchedulingQueries.completions

    def _wrapped(self: SchedulingQueries, task_key: str):
        counter[0] += 1
        return orig(self, task_key)

    SchedulingQueries.completions = _wrapped  # type: ignore[method-assign]
    try:
        yield counter
    finally:
        SchedulingQueries.completions = orig  # type: ignore[method-assign]


def _extract_step_logits(
    actor: ActorCriticWork3,
    snapshot,
    chosen_action: dict,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """复现 ActorCriticWork3.select_snapshot 的 task_logits 与逐人 worker_logits 便于逐位比对。"""
    device = next(actor.parameters()).device
    graph_snapshot = snapshot.graph_snapshot
    with torch.inference_mode():
        _, e_fused, task_nodes, worker_nodes, hier_dict = actor._encode_state_components(
            snapshot.state_features.to(device),
            snapshot.time_features.to(device),
            graph_snapshot,
        )
        candidate_count = len(snapshot.candidate_task_keys)
        if candidate_count == 0:
            return torch.empty((0,), device=device), []
        query_task_features = torch.stack(
            [
                condition.features(snapshot.current_time, snapshot.h0)
                for condition in (
                    snapshot.window_query_conditions
                    or (table.best() for table in snapshot.query_tables)
                )
            ]
        )
        cand_feats = snapshot.candidate_task_features.to(device)
        meta = {
            "candidate_task_node_indices": snapshot.candidate_task_node_indices,
            "candidate_aircraft_ids": getattr(snapshot, "candidate_aircraft_ids", ()),
            "candidate_station_ids": getattr(snapshot, "candidate_station_ids", ()),
        }
        cand_embed = actor._candidate_embeddings(
            cand_feats, task_nodes, hier_dict, meta, query_task_features
        )
        task_logits = actor._task_logits(e_fused, cand_embed, None)

        worker_logits_list: list[torch.Tensor] = []
        if chosen_action["branch"] == ActionBranch.STATION_EXECUTE:
            task_idx = snapshot.candidate_task_keys.index(chosen_action["task_key"])
            chosen_task_embed = cand_embed[task_idx]
            context = snapshot.team_contexts[task_idx]
            station_worker_ids = tuple(w.worker_id for w in context.workers)
            num_st = len(context.workers)
            worker_node_indices = snapshot.worker_node_indices[task_idx]
            worker_graph_bias = None
            if worker_nodes is not None and worker_node_indices:
                w_ids = torch.as_tensor(worker_node_indices, device=device)
                worker_graph_bias = actor.worker_graph_score(worker_nodes[w_ids]).squeeze(-1)
            tracker = torch.zeros(actor.max_station_workers, dtype=torch.float, device=device)
            prefix: list[int] = []
            for wid in chosen_action["team"]:
                raw_cond = snapshot.query_tables[task_idx].worker_features(
                    station_worker_ids,
                    tuple(prefix),
                    snapshot.current_time,
                    snapshot.h0,
                    actor.max_station_workers,
                )
                w_logits = actor._worker_logits(
                    e_fused,
                    chosen_task_embed,
                    tracker,
                    raw_cond,
                    worker_graph_bias,
                    num_st,
                )
                w_mask = actor._worker_selection_mask(context, tuple(prefix), device)
                w_logits = actor._apply_worker_selection_mask(
                    w_logits, w_mask, task_key=chosen_action["task_key"], step_index=len(prefix)
                )
                worker_logits_list.append(w_logits.detach().cpu())
                w_pos = station_worker_ids.index(wid)
                tracker[w_pos] = 1.0
                prefix.append(wid)
        return task_logits.detach().cpu(), worker_logits_list


def test_lazy_completion_table_materialization_and_caching() -> None:
    """验证 LazyCompletionTable 延迟物化、无参 best 跳过查询及单快照缓存语义。"""
    spec = load_suite_specs("main_industrial")["680/nominal"]
    env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    candidates = tuple(t.task_key for t in env.get_action_candidates())
    assert len(candidates) >= 2
    program = load_condition_program()

    with _count_completions() as calls:
        lazy_tables = program.execute_candidates(env, candidates, lazy_worker_only=True)
        assert len(lazy_tables) == len(candidates)
        assert all(isinstance(t, LazyCompletionTable) for t in lazy_tables)
        assert tuple(t.task_key for t in lazy_tables) == candidates
        assert calls[0] == 0

        # 无参 best() 在 skip_task_level_best=True 下不触发 completions()
        for tbl in lazy_tables:
            cond = tbl.best()
            assert cond.status == QueryStatus.UNKNOWN
        assert calls[0] == 0

        # 仅访问第 0 道工序的 worker_features 与属性，触发 1 次物化并缓存
        t0 = lazy_tables[0]
        _ = t0.entries
        _ = t0.unavailable
        _ = t0.fallback
        _ = t0.eligible_worker_ids
        _ = t0.eligible_workers
        _ = t0.demand
        _ = t0.best((), 0)
        assert calls[0] == 1

    # 与 Eager 结果完全一致
    eager_t0 = program.execute_candidates(env, candidates, lazy_worker_only=False)[0]
    mat_t0 = lazy_tables[0].materialize()
    assert mat_t0 == eager_t0


def test_lazy_worker_only_exact_equivalence_and_query_reduction() -> None:
    """验证真实环境单局中 lazy_worker_only=True 与 False 动作序列、logits 严格逐位一致且显著减少查询。"""
    torch.manual_seed(43)
    # 在 CPU 上避免 PyG CUDA scatter_add_ 原子加 1-ULP 非确定性，可硬断言 atol=0.0 逐位相等
    device = torch.device("cpu")
    actor = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
    ).to(device)
    actor.eval()

    spec = load_suite_specs("main_industrial")["680/nominal"]
    env_eager = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    env_lazy = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    proxy_eager = VisibleOnlyEnvProxy(env_eager)
    proxy_lazy = VisibleOnlyEnvProxy(env_lazy)

    eager_calls_total = 0
    lazy_calls_total = 0
    checked_logit_steps = 0
    step_count = 0

    while not env_eager._check_terminated():
        with _count_completions() as c_e:
            snap_e = proxy_eager.build_model_snapshot(actor, allow_postpone=True, lazy_worker_only=False)
            with torch.inference_mode():
                act_e, _, _, _ = actor.select_snapshot(snap_e, deterministic=True)
            eager_calls_total += c_e[0]

        with _count_completions() as c_l:
            snap_l = proxy_lazy.build_model_snapshot(actor, allow_postpone=True, lazy_worker_only=True)
            with torch.inference_mode():
                act_l, _, _, _ = actor.select_snapshot(snap_l, deterministic=True)
            lazy_calls_total += c_l[0]

        assert act_l == act_e, f"第 {step_count} 步动作不一致: lazy={act_l} vs eager={act_e}"

        # 前 25 步（含选人步）逐位比对 task_logits 与 worker_logits（此时 snap_l 选中的工序已缓存，零额外查询）
        if step_count < 25 and snap_e.candidate_task_keys:
            tl_e, wl_e = _extract_step_logits(actor, snap_e, act_e)
            tl_l, wl_l = _extract_step_logits(actor, snap_l, act_l)
            assert torch.allclose(tl_l, tl_e, atol=0.0, rtol=0.0), (
                f"第 {step_count} 步 task_logits 最大差: {(tl_l - tl_e).abs().max().item()}"
            )
            assert len(wl_l) == len(wl_e)
            for w_step, (le, ll) in enumerate(zip(wl_e, wl_l, strict=True)):
                finite_mask = torch.isfinite(le)
                assert torch.equal(finite_mask, torch.isfinite(ll))
                assert torch.allclose(ll[finite_mask], le[finite_mask], atol=0.0, rtol=0.0), (
                    f"第 {step_count} 步第 {w_step} 人 worker_logits 不一致"
                )
            checked_logit_steps += 1

        env_eager.step(act_e)
        env_lazy.step(act_l)
        step_count += 1

    assert env_lazy._check_terminated()
    assert checked_logit_steps > 0
    assert abs(float(env_lazy.cumulative_cost) - float(env_eager.cumulative_cost)) == 0.0
    assert abs(float(env_lazy.state.current_time) - float(env_eager.state.current_time)) == 0.0
    assert lazy_calls_total < eager_calls_total
    assert lazy_calls_total <= step_count
    assert eager_calls_total >= 3 * lazy_calls_total


def test_lazy_worker_only_guardrails_raise_value_error() -> None:
    """验证 lazy_worker_only 与 include_window_summary 或 scope!='worker' 组合时必须抛出 ValueError。"""
    spec = load_suite_specs("main_industrial")["680/nominal"]
    env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)

    # 1. build_decision_snapshot 与 include_window_summary=True 互斥
    actor_worker = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
    )
    with pytest.raises(ValueError, match="互斥"):
        build_decision_snapshot(
            env,
            actor_worker._get_graph_builder(env),
            torch.zeros(32),
            torch.zeros(2),
            worker_id=0,
            episode_id=0,
            episode_index=0,
            estimated_cmax=None,
            condition_queries=True,
            include_window_summary=True,
            lazy_worker_only=True,
        )

    # 2. query_injection_scope == "all" 严禁开启 lazy_worker_only
    actor_all = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="all",
    )
    with pytest.raises(ValueError, match="worker"):
        FrozenActorPolicyAdapter(
            name="bad_scope",
            category="main_method",
            actor=actor_all,
            lazy_worker_only=True,
        )
    with pytest.raises(ValueError, match="worker"):
        proxy.build_model_snapshot(actor_all, lazy_worker_only=True)
    with pytest.raises(ValueError, match="worker"):
        evaluate_query_trajectory(env, actor_all, max_decisions=5, lazy_worker_only=True)

    # 3. No-Query（query_feature_injection=False, scope="all"）严禁开启 lazy_worker_only
    actor_no_query = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=False,
        query_injection_scope="all",
    )
    with pytest.raises(ValueError, match="worker"):
        FrozenActorPolicyAdapter(
            name="bad_no_query",
            category="main_method",
            actor=actor_no_query,
            lazy_worker_only=True,
        )

    # 4. shared_summary 窗口摘要模式严禁开启 lazy_worker_only
    actor_win = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
        window_gate_mode="shared_summary",
    )
    with pytest.raises(ValueError, match="互斥"):
        FrozenActorPolicyAdapter(
            name="bad_win",
            category="main_method",
            actor=actor_win,
            lazy_worker_only=True,
        )


def test_graph_ddqn_returns_peak_vram_reserved_mb(tmp_path: Path) -> None:
    """验证 Graph-DDQN 训练返回同时包含 peak_vram_mb 与 peak_vram_reserved_mb。"""
    res = train_graph_ddqn_two_stage(
        output_dir=tmp_path / "ddqn_vram",
        seed=43,
        phase="phase_a",
        max_env_steps_override=8,
    )
    assert "peak_vram_mb" in res and "peak_vram_reserved_mb" in res
    assert float(res["peak_vram_mb"]) >= 0.0
    assert float(res["peak_vram_reserved_mb"]) >= 0.0
    if torch.cuda.is_available():
        assert float(res["peak_vram_reserved_mb"]) >= float(res["peak_vram_mb"])
