"""NS-CP 三层元接口模块与 P0 诊断/启发式脚本回归单元测试。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from apal.baselines_work3.harness import build_work3_env, load_suite_specs
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, TaskStatus
from apal.envs.work3.query_program import load_condition_program
from apal.ns_cp import (
    APALConstraintPlugin,
    ConflictSubgraph,
    FrontierProjection,
    NSCPInterface,
    PhysicalTension,
)
from scripts.work3.run_p0_nscp_heuristics import main as nscp_heuristics_main
from scripts.work3.run_p0_probe_and_causal_diag import main as probe_diag_main


def test_nscp_interface_public_surface_and_frontier_exact_equivalence() -> None:
    """验证 NSCPInterface 对外仅暴露 3 个元接口，且 project_frontier 与 LazyCompletionTable 0.0 等价。"""
    nscp = NSCPInterface(APALConstraintPlugin())
    public_methods = {
        name for name in dir(nscp) if not name.startswith("_") and callable(getattr(nscp, name))
    }
    assert public_methods == {
        "project_frontier",
        "compute_physical_tension",
        "extract_conflict_subgraph",
    }

    spec = load_suite_specs("main_industrial")["680/nominal"]
    env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)
    candidates = tuple(t.task_key for t in env.get_action_candidates())
    assert len(candidates) >= 3

    program = load_condition_program()
    lazy_tables = program.execute_candidates(env, candidates, lazy_worker_only=True)

    for key, lazy_tbl in zip(candidates[:4], lazy_tables[:4], strict=True):
        proj_lazy = nscp.project_frontier(proxy, key, lazy=True)
        proj_eager = nscp.project_frontier(env, key, lazy=False)
        assert isinstance(proj_lazy, FrontierProjection)
        assert isinstance(proj_eager, FrontierProjection)

        ref_tbl = lazy_tbl.materialize()
        ref_best = ref_tbl.best((), 0)

        assert proj_lazy.task_key == key
        assert proj_lazy.feasible_branch_mask == proj_eager.feasible_branch_mask
        assert proj_lazy.feasible_resource_mask == proj_eager.feasible_resource_mask
        assert proj_lazy.feasible_resource_ids == ref_tbl.eligible_worker_ids
        assert proj_lazy.earliest_start == proj_eager.earliest_start
        assert proj_lazy.earliest_end == proj_eager.earliest_end
        assert proj_lazy.best_team == proj_eager.best_team

        if ref_best.start is not None and ref_best.end is not None:
            assert proj_lazy.earliest_start is not None and proj_lazy.earliest_end is not None
            assert abs(proj_lazy.earliest_start - float(ref_best.start)) == 0.0
            assert abs(proj_lazy.earliest_end - float(ref_best.end)) == 0.0
            assert proj_lazy.best_team == ref_best.team

        # worker_features 逐位 0.0 一致
        st_wids = tuple(
            int(w)
            for w in env.state.station_worker_bindings[int(env.state.tasks[key].current_station)]
        )
        wf_proj = proj_lazy.raw_table.worker_features(
            st_wids, (), float(env.state.current_time), float(env.state.h0), max(16, len(st_wids))
        )
        wf_ref = ref_tbl.worker_features(
            st_wids, (), float(env.state.current_time), float(env.state.h0), max(16, len(st_wids))
        )
        assert torch.allclose(wf_proj, wf_ref, atol=0.0, rtol=0.0)


def test_compute_physical_tension_finite_and_bounded() -> None:
    """验证 compute_physical_tension 返回有限值、无 NaN/Inf 且量纲范围合法。"""
    nscp = NSCPInterface(APALConstraintPlugin())
    spec = load_suite_specs("main_industrial")["680/nominal"]
    env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)
    cands = proxy.get_candidates_with_masks()
    assert len(cands) > 0

    for task, (can_reserve, _can_postpone) in cands:
        t = nscp.compute_physical_tension(proxy, task.task_key)
        assert isinstance(t, PhysicalTension)
        assert math.isfinite(t.slack_delta)
        assert math.isfinite(t.resource_contention)
        assert math.isfinite(t.violation_margin)
        assert 0.0 <= t.resource_contention <= 1.0
        if not can_reserve:
            assert t.violation_margin < 0.0


def test_extract_conflict_subgraph_invariants_and_wip_exclusion() -> None:
    """验证 extract_conflict_subgraph 满足规模上限、严禁纳入 WIP、冻结区间与跨界紧后完整。"""
    nscp = NSCPInterface(APALConstraintPlugin())
    spec = load_suite_specs("main_industrial")["680/nominal"]
    env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)

    # 先推进若干步制造真实的 RESERVED / RUNNING 外部冻结 WIP 区间
    for _ in range(8):
        cands = proxy.get_candidates_with_masks()
        stay = [t for t, m in cands if m[0]]
        if not stay:
            env.step({"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT})
            continue
        chosen = stay[0]
        proj = nscp.project_frontier(proxy, chosen.task_key, lazy=True)
        env.step(
            {
                "task_key": chosen.task_key,
                "branch": ActionBranch.STATION_EXECUTE,
                "team": proj.best_team,
                "align": 0,
            }
        )

    cands_after = proxy.get_candidates_with_masks()
    seed_key = next(t.task_key for t, _ in cands_after)
    sub = nscp.extract_conflict_subgraph(proxy, seed_key, k_min=8, k_max=20)
    assert isinstance(sub, ConflictSubgraph)
    assert sub.seed_task_key == seed_key
    assert 8 <= len(sub.subproblem_task_keys) <= 20

    sub_set = set(sub.subproblem_task_keys)
    # 硬校验：严禁任何已开工/已完成/已锁定 WIP 混入子问题
    for k in sub.subproblem_task_keys:
        st = env.state.tasks[k].status
        assert st not in (TaskStatus.RUNNING, TaskStatus.COMPLETED, TaskStatus.RESERVED)

    # 外部冻结 WIP 区间结构完整且不与子问题任务重叠
    assert len(sub.frozen_wip_intervals) > 0
    for wid, s_iv, e_iv, tk_iv in sub.frozen_wip_intervals:
        assert isinstance(wid, int)
        assert math.isfinite(s_iv) and math.isfinite(e_iv) and e_iv >= s_iv
        assert tk_iv not in sub_set

    # 跨界未开工下游紧后接口结构完整
    for u, v in sub.cross_boundary_successors:
        assert u in sub_set and v not in sub_set
        assert env.state.tasks[v].status not in (TaskStatus.RUNNING, TaskStatus.COMPLETED)

    # 尾长映射与子问题完全对齐且有限非负
    assert set(sub.tail_lengths.keys()) == sub_set
    assert all(math.isfinite(val) and val >= 0.0 for val in sub.tail_lengths.values())


def test_p0_scripts_smoke_end_to_end(tmp_path: Path) -> None:
    """验证 P0 探针诊断脚本与 P0 符号增强启发式脚本的 --smoke 烟雾调用无报错且落盘完整。"""
    probe_out = tmp_path / "p0_probe_smoke"
    rc_probe = probe_diag_main(["--smoke", "--output-dir", str(probe_out)])
    assert rc_probe == 0
    assert (probe_out / "summary.json").is_file()
    assert (probe_out / "report.md").is_file()
    probe_sum = json.loads((probe_out / "summary.json").read_text(encoding="utf-8"))
    assert set(probe_sum["models"].keys()) == {"Random-Init", "Frozen-C43", "Arm-T1"}

    heur_out = tmp_path / "p0_heur_smoke"
    rc_heur = nscp_heuristics_main(["--smoke", "--output-dir", str(heur_out)])
    assert rc_heur == 0
    assert (heur_out / "summary.json").is_file()
    assert (heur_out / "report.md").is_file()
    heur_sum = json.loads((heur_out / "summary.json").read_text(encoding="utf-8"))
    assert heur_sum["cold_replay"]["checked"] == 1
    assert heur_sum["cold_replay"]["passed"] == 1
    assert heur_sum["cold_replay"]["max_abs_err_J"] == 0.0
    assert heur_sum["cold_replay"]["max_err_postpones"] == 0
    assert len(heur_sum["smoke_step_checks"]) == 2
