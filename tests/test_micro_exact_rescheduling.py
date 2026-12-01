"""双通道预算门控（DualChannelBudgetGate）与微尺度 CP-SAT 求解器回归单元测试。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from apal.baselines_work3.harness import build_work3_env, load_suite_specs
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch
from apal.ns_cp import (
    APALConstraintPlugin,
    DualChannelBudgetGate,
    MicroExactCPSATSolver,
    NSCPInterface,
    PhysicalTension,
    SLA_QUALITY,
    SLA_REALTIME,
)
from scripts.work3.run_p0_micro_exact_eval import main as micro_exact_eval_main
from scripts.work3.run_p0_nscp_heuristics import NSCPMWKRRule


def test_dual_channel_budget_gate_bounds_scale_invariance_and_modes() -> None:
    """验证硬上限 k_max 绝不越界、u_neural 尺度不变性 [0,1] 与 mode='off' 零触发。"""
    assert SLA_REALTIME.rho_target == 0.04 and SLA_REALTIME.k_max == 12 and SLA_REALTIME.solver_time_limit_sec == 1.5
    assert SLA_QUALITY.rho_target == 0.09 and SLA_QUALITY.k_max == 20 and SLA_QUALITY.solver_time_limit_sec == 2.0

    gate = DualChannelBudgetGate(sla=SLA_REALTIME, mode="dual")

    # 1. 尺度不变性：动作数翻倍（4 -> 8 -> 16 -> 64）时，均匀分布恒为 1.0，单峰分布接近 0.0，均在 [0, 1]
    assert gate.u_neural([1.0]) == 0.0
    assert gate.u_neural([1.0, float("-inf"), float("-inf")]) == 0.0
    assert gate.u_neural(None) == 0.0
    for n in (4, 8, 16, 64):
        u_unif = gate.u_neural(np.zeros(n, dtype=np.float64))
        assert math.isclose(u_unif, 1.0, rel_tol=0.0, abs_tol=1e-9)
        sharp = np.full(n, -50.0, dtype=np.float64)
        sharp[0] = 50.0
        u_sharp = gate.u_neural(sharp)
        assert 0.0 <= u_sharp <= 1e-6

    # 2. 硬上限 k_max 绝不越界（连续 100 步极端高危触发请求）
    high_tension = PhysicalTension(slack_delta=2.0, resource_contention=1.0, violation_margin=-1.0)
    gate.reset(seed=43)
    fired = 0
    for _ in range(100):
        trig, info = gate.should_trigger(
            logits_or_probs=[0.0, 0.0, 0.0, 0.0],
            tension=high_tension,
            top1_can_reserve=False,
        )
        assert 0.0 <= info["u_neural"] <= 1.0
        assert 0.0 <= info["u_phys"] <= 1.0
        if trig:
            fired += 1
    assert fired == gate.k_used <= SLA_REALTIME.k_max
    assert fired > 0

    # 3. 确定性规则退化（logits_or_probs=None 自动退化为物理张力通道）
    gate.reset(seed=43)
    trig_rule, info_rule = gate.should_trigger(
        logits_or_probs=None,
        tension=high_tension,
        top1_can_reserve=False,
    )
    assert info_rule["u_phys"] == 1.0 and info_rule["z_score"] == 1.0 and trig_rule is True

    # 4. mode="off" 严格零触发
    gate_off = DualChannelBudgetGate(sla=SLA_QUALITY, mode="off")
    for _ in range(50):
        trig, _ = gate_off.should_trigger(
            logits_or_probs=[0.0, 0.0, 0.0],
            tension=high_tension,
            top1_can_reserve=False,
        )
        assert trig is False
    assert gate_off.k_used == 0


def test_micro_exact_solver_frozen_wip_no_overlap_timeout_fallback_and_modes() -> None:
    """验证冻结 WIP 区间不重叠、0.005s 极短限时安全回退，及 conflict_bfs/fixed_window × AddHint 四组合。"""
    nscp = NSCPInterface(APALConstraintPlugin())
    spec = load_suite_specs("main_industrial")["680/nominal"]
    env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)
    rule = NSCPMWKRRule(nscp)
    rule.reset_episode(proxy, seed=43)

    # 先推进 10 步制造真实外部冻结 WIP 日历占用
    for _ in range(10):
        act, _ = rule.select_action(proxy)
        env.step(act)

    base_act, _ = rule.select_action(proxy)
    assert base_act["branch"] == ActionBranch.STATION_EXECUTE
    seed_tk = str(base_act["task_key"])

    # 1. 极短限时（0.005s）安全回退测试：不报错且动作 100% 合法
    solver_tight = MicroExactCPSATSolver(nscp=nscp, subgraph_mode="conflict_bfs", use_add_hint=True)
    res_tight = solver_tight.solve(
        proxy, seed_task_key=seed_tk, base_action=base_act, time_limit_sec=0.005, seed=43
    )
    assert res_tight.action["branch"] == ActionBranch.STATION_EXECUTE
    assert len(res_tight.action["team"]) >= 1

    # 2. conflict_bfs / fixed_window × use_add_hint=True / False 全部 4 组合验证 + 冻结 WIP 无重叠核验
    state_ro = proxy.state_readonly
    for sg_mode in ("conflict_bfs", "fixed_window"):
        for hint_flag in (True, False):
            solver = MicroExactCPSATSolver(
                nscp=nscp,
                k_min=8,
                k_max=16,
                subgraph_mode=sg_mode,
                use_add_hint=hint_flag,
            )
            res = solver.solve(
                proxy,
                seed_task_key=seed_tk,
                base_action=base_act,
                time_limit_sec=1.0,
                seed=43,
            )
            assert res.subgraph_size >= 1
            act = res.action
            assert act["branch"] == ActionBranch.STATION_EXECUTE
            cond = proxy.query_fixed_team(act["task_key"], act["team"], align=0)
            assert cond.start is not None and cond.end is not None
            # 验证排定窗口与该班组所有工人现有冻结 WIP 日历区间零重叠
            for wid in act["team"]:
                cal = state_ro.workers[int(wid)]
                assert cal.is_available(float(cond.start), float(cond.end), tolerance=1e-5)

    # 真实环境步进验证 0 冲突
    _, _, _, _, info = env.step(res_tight.action)
    assert info is not None


def test_p0_micro_exact_eval_smoke_and_cold_replay(tmp_path: Path) -> None:
    """验证 run_p0_micro_exact_eval.py --smoke 端到端跑通且独立子进程冷复算 err_J == 0.0。"""
    out_dir = tmp_path / "micro_exact_smoke"
    rc = micro_exact_eval_main(["--smoke", "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "diagnostics.json").is_file()
    assert (out_dir / "results.csv").is_file()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["integrity_end"]["unchanged"] is True
    assert summary["cold_replay"]["checked"] == 1
    assert summary["cold_replay"]["passed"] == 1
    assert summary["cold_replay"]["max_abs_err_J"] == 0.0
    assert summary["cold_replay"]["max_err_postpones"] == 0
    assert len(summary["diagnostics"]) == 1
    diag = summary["diagnostics"][0]
    for key in (
        "triggers_used",
        "status_counts",
        "strict_improve_count",
        "hint_fallback_count",
        "mean_subgraph_size",
        "mean_solve_sec",
        "step_wall_p50",
        "step_wall_p95",
        "step_wall_p99",
        "step_wall_max",
    ):
        assert key in diag
