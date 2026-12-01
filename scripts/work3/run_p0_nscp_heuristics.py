"""P0 符号增强启发式基线评测脚本：基于 NSCPInterface(APALConstraintPlugin()) 的 3 个零泄露启发式策略。

用法：
  正式运行（main_industrial 4 局 + blind_extrapolation 4 局 + 独立冷复算）：
    D:/Conda/envs/rag_env/python.exe -B -X utf8 scripts/work3/run_p0_nscp_heuristics.py
  烟雾验证（仅 680/nominal 极速跑通 + 独立冷复算，约 10–15 秒）：
    D:/Conda/envs/rag_env/python.exe -B -X utf8 scripts/work3/run_p0_nscp_heuristics.py --smoke
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from apal.baselines_work3.harness import (
    RESULT_CSV_FIELDS,
    Work3FairEvalHarness,
    build_work3_env,
    load_suite_specs,
)
from apal.baselines_work3.integrity_guard import IntegrityGuard
from apal.baselines_work3.protocol import (
    WORK3_OFFICIAL_WEIGHTS,
    PolicyCategory,
    PolicyDecisionMeta,
    lock_all_seeds,
)
from apal.baselines_work3.rules.classic_rules import enumerate_candidate_teams_bounded
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, MultiAircraftState, TaskRuntimeState
from apal.ns_cp import APALConstraintPlugin, NSCPInterface

DEFAULT_OUT_DIR: Path = ROOT / "runs" / "work3_baselines" / "p0_nscp_heuristics_20261130"
PYTHON_EXE: str = sys.executable


class _NSCPHeuristicBase:
    """基于 NSCPInterface 三层元接口的符号增强启发式基类（严格零未来泄露）。"""

    name: str = "NSCP-Base"
    category: PolicyCategory = "rule"
    deterministic_rule: bool = True

    def __init__(self, nscp: NSCPInterface | None = None) -> None:
        self.nscp = nscp if nscp is not None else NSCPInterface(APALConstraintPlugin())

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        del proxy, seed, time_budget_sec

    def _select_task(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        stay_tasks: list[TaskRuntimeState],
    ) -> TaskRuntimeState:
        raise NotImplementedError

    def _pick_earliest_team(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[int, ...]:
        proj = self.nscp.project_frontier(proxy, task.task_key, lazy=True)
        if proj.best_team:
            return proj.best_team
        teams = enumerate_candidate_teams_bounded(proxy, task, state, limit=16)
        assert teams, f"工序 {task.task_key} 无合法候选班组"
        return teams[0]

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        t0 = perf_counter()
        cands = proxy.get_candidates_with_masks()
        if not cands:
            return {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}, PolicyDecisionMeta(
                decision_wall_sec=float(perf_counter() - t0)
            )

        # 第一步：用 NS-CP 可行掩码严格过滤会触发被迫后移（can_reserve=False）的动作
        stay_tasks = [task for task, mask in cands if mask[0]]
        if not stay_tasks:
            if proxy.advance_available():
                return {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}, PolicyDecisionMeta(
                    decision_wall_sec=float(perf_counter() - t0)
                )
            # 仅在完全无留站候选且无法推进事件时，按合法后移掩码兜底
            post_task = min(
                (task for task, mask in cands if mask[1]),
                key=lambda t: (float(t.in_station_offset), t.task_key),
            )
            return {"task_key": post_task.task_key, "branch": ActionBranch.POSTPONE}, PolicyDecisionMeta(
                decision_wall_sec=float(perf_counter() - t0)
            )

        state = proxy.state_readonly
        chosen_task = self._select_task(proxy, state, stay_tasks)
        best_team = self._pick_earliest_team(proxy, state, chosen_task)
        action = {
            "task_key": chosen_task.task_key,
            "branch": ActionBranch.STATION_EXECUTE,
            "team": best_team,
            "align": 0,
        }
        return action, PolicyDecisionMeta(decision_wall_sec=float(perf_counter() - t0))


class NSCPEDDRule(_NSCPHeuristicBase):
    """NS-CP + EDD：过滤被迫后移 -> 最早交期选工序 -> project_frontier 选最早完工班组。"""

    name = "NSCP-EDD"

    def _select_task(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        stay_tasks: list[TaskRuntimeState],
    ) -> TaskRuntimeState:
        del proxy, state

        def _edd_key(t: TaskRuntimeState) -> tuple[float, float, str]:
            dur = float(t.standard_duration if t.standard_duration is not None else t.duration)
            return (float(t.in_station_offset) + dur, float(t.in_station_offset), t.task_key)

        return min(stay_tasks, key=_edd_key)


class NSCPMWKRRule(_NSCPHeuristicBase):
    """NS-CP + MWKR：过滤被迫后移 -> 最大关键路径剩余工量选工序 -> project_frontier 选最早完工班组。"""

    name = "NSCP-MWKR"

    def _select_task(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        stay_tasks: list[TaskRuntimeState],
    ) -> TaskRuntimeState:
        now = float(state.current_time)
        h0 = max(1e-3, proxy.h0)
        cp_map = proxy.static_cache.remaining_cp_work

        def _mwkr_key(t: TaskRuntimeState) -> tuple[float, float, str]:
            cp_tail = float(cp_map.get(t.task_key, t.duration))
            wait_h = max(0.0, float(t.material_ready_time) - now)
            return (-(cp_tail / h0) + 0.15 * (wait_h / h0), float(t.in_station_offset), t.task_key)

        return min(stay_tasks, key=_mwkr_key)


class NSCPMinSlackSqueezeRule(_NSCPHeuristicBase):
    """NS-CP + Min-Slack-Squeeze：贪婪最小化 PhysicalTension 导出的综合挤压度与违约风险。"""

    name = "NSCP-MinSlackSqueeze"

    def _select_task(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        stay_tasks: list[TaskRuntimeState],
    ) -> TaskRuntimeState:
        del state
        best_task: TaskRuntimeState | None = None
        best_key: tuple[float, float, str] | None = None
        for task in stay_tasks:
            tension = self.nscp.compute_physical_tension(proxy, task.task_key)
            # 安全余量越大（-violation_margin 越小）、松弛挤压与资源争用越小越优
            risk_score = (
                float(tension.slack_delta)
                + 0.5 * float(tension.resource_contention)
                - float(tension.violation_margin)
            )
            key = (risk_score, float(task.in_station_offset), task.task_key)
            if best_key is None or key < best_key:
                best_key = key
                best_task = task
        assert best_task is not None
        return best_task


def build_p0_nscp_policies() -> list[_NSCPHeuristicBase]:
    nscp = NSCPInterface(APALConstraintPlugin())
    return [
        NSCPEDDRule(nscp),
        NSCPMWKRRule(nscp),
        NSCPMinSlackSqueezeRule(nscp),
    ]


def run_independent_cold_replay(
    trace_jobs: list[tuple[str, str, Path]],
    out_dir: Path,
) -> dict[str, Any]:
    """在全新独立 Python 子进程中冷复算全部轨迹并硬断言 err_J == 0.0、err_postpones == 0。"""
    payload = [
        [suite_name, algo_name, str(out_dir / "eval" / suite_name), str(tpath)]
        for suite_name, algo_name, tpath in trace_jobs
    ]
    code = r"""
import json, sys
from pathlib import Path
from apal.baselines_work3.harness import Work3FairEvalHarness

jobs = json.loads(sys.argv[1])
harnesses = {}
results = []
for suite_name, algo_name, eval_dir_str, trace_str in jobs:
    if suite_name not in harnesses:
        harnesses[suite_name] = Work3FairEvalHarness(output_dir=Path(eval_dir_str), suite_name=suite_name)
    doc = json.loads(Path(trace_str).read_text(encoding="utf-8"))
    res = harnesses[suite_name].cold_replay_trace(doc, abs_tol=1e-6)
    res["suite"] = suite_name
    results.append(res)
print(json.dumps(results, ensure_ascii=False))
"""
    proc = subprocess.run(
        [PYTHON_EXE, "-B", "-X", "utf8", "-c", code, json.dumps(payload)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"独立冷复算失败 (rc={proc.returncode}):\n{proc.stderr}")
    details = json.loads(proc.stdout.strip().splitlines()[-1])
    max_err_j = max(float(r["err_J"]) for r in details)
    max_err_p = max(int(r["err_postpones"]) for r in details)
    assert max_err_j == 0.0, f"冷复算 err_J 非零: {max_err_j}"
    assert max_err_p == 0, f"冷复算 err_postpones 非零: {max_err_p}"
    return {
        "checked": len(details),
        "passed": len(details),
        "max_abs_err_J": max_err_j,
        "max_err_postpones": max_err_p,
        "details": details,
    }


def _agg(rows: list[dict[str, Any]], algo: str, suite: str, scale: str | None) -> dict[str, float] | None:
    sub = [
        r
        for r in rows
        if r["algo_name"] == algo
        and r["suite"] == suite
        and (scale is None or str(r["dataset_scale"]) == scale)
    ]
    if not sub:
        return None
    return {
        "j": float(np.mean([float(r["j_total"]) for r in sub])),
        "cmax_h": float(np.mean([float(r["cmax_hours"]) for r in sub])),
        "post": float(np.mean([float(r["total_postpones"]) for r in sub])),
        "wall_s": float(np.mean([float(r["episode_wall_sec"]) for r in sub])),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P0 NS-CP 符号增强启发式基线评测")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--smoke", action="store_true", help="快速烟雾测试（仅 680/nominal 极速跑通）")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_all_seeds(int(args.seed), deterministic_torch=True)

    guard = IntegrityGuard()
    g_start = guard.verify()
    assert g_start["unchanged"] is True

    policies = build_p0_nscp_policies()
    all_rows: list[dict[str, Any]] = []
    trace_jobs: list[tuple[str, str, Path]] = []
    smoke_step_checks: list[dict[str, Any]] = []

    if args.smoke:
        # 烟雾模式：NSCP-EDD 完整跑完 680/nominal 并做独立子进程冷复算；另 2 个策略各步进 15 步验证无报错
        suite = "main_industrial"
        cond = "680/nominal"
        harness = Work3FairEvalHarness(output_dir=out_dir / "eval" / suite, suite_name=suite)
        pol0 = policies[0]
        row, _ = harness.evaluate_episode(
            pol0, condition=cond, seed=int(args.seed), budget_tier="nscp_p0", save_trace=True
        )
        all_rows.append(row)
        tpath = harness.traces_dir / f"{pol0.name}__nscp_p0__s{args.seed}__{cond.replace('/', '_')}.json"
        trace_jobs.append((suite, pol0.name, tpath))
        print(
            f"[SMOKE-FULL] {pol0.name} {cond}: J={row['j_total']:.4f} Cmax={row['cmax_hours']:.2f}h "
            f"Post={row['total_postpones']} wall={row['episode_wall_sec']:.2f}s",
            flush=True,
        )

        spec = load_suite_specs(suite)[cond]
        for pol in policies[1:]:
            env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
            proxy = VisibleOnlyEnvProxy(env)
            pol.reset_episode(proxy, seed=int(args.seed))
            steps = 0
            while not env._check_terminated() and steps < 15:
                act, _ = pol.select_action(proxy)
                _, _, terminated, truncated, _ = env.step(act)
                steps += 1
                if terminated or truncated:
                    break
            smoke_step_checks.append({"algo_name": pol.name, "condition": cond, "steps_ok": steps})
            print(f"[SMOKE-STEPS] {pol.name} {cond}: {steps} steps OK", flush=True)
    else:
        for suite in ("main_industrial", "blind_extrapolation"):
            harness = Work3FairEvalHarness(output_dir=out_dir / "eval" / suite, suite_name=suite)
            specs = load_suite_specs(suite)
            for pol in policies:
                for cond in specs.keys():
                    row, _ = harness.evaluate_episode(
                        pol, condition=cond, seed=int(args.seed), budget_tier="nscp_p0", save_trace=True
                    )
                    all_rows.append(row)
                    tpath = (
                        harness.traces_dir
                        / f"{pol.name}__nscp_p0__s{args.seed}__{cond.replace('/', '_')}.json"
                    )
                    trace_jobs.append((suite, pol.name, tpath))
                    print(
                        f"[{pol.name}] {suite}/{cond}: J={row['j_total']:.4f} Cmax={row['cmax_hours']:.2f}h "
                        f"Post={row['total_postpones']} wall={row['episode_wall_sec']:.2f}s",
                        flush=True,
                    )

    cold_res = run_independent_cold_replay(trace_jobs, out_dir)
    g_end = guard.verify()
    assert g_end["unchanged"] is True

    with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(RESULT_CSV_FIELDS))
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k) for k in RESULT_CSV_FIELDS})

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "integrity_end": g_end,
        "cold_replay": cold_res,
        "smoke_step_checks": smoke_step_checks,
        "rows": all_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# P0 NS-CP 符号增强启发式基线评测报告",
        "",
        f"- **生成时间**: `{summary['generated_at']}`（`smoke={args.smoke}`, `seed={args.seed}`）",
        f"- **独立冷复算**: `{cold_res['passed']}/{cold_res['checked']}` 通过，`max_abs_err_J = {cold_res['max_abs_err_J']}`，`max_err_postpones = {cold_res['max_err_postpones']}`",
        f"- **IntegrityGuard**: `unchanged={g_end['unchanged']}`, `actor_sha={g_end['actor_critic_sha256'][:12]}...`, `c43_sha={g_end['c43_checkpoint_sha256'][:12]}...`",
        "",
        "## 一、逐局明细",
        "",
        "| 策略 | 套件 | 条件 | `J` | `Cmax` | `Post` | 耗时 (s) | 可行 / 账本 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in all_rows:
        md.append(
            f"| `{r['algo_name']}` | `{r['suite']}` | `{r['condition']}` | "
            f"{float(r['j_total']):.4f} | {float(r['cmax_hours']):.2f}h | {int(r['total_postpones'])} | "
            f"{float(r['episode_wall_sec']):.2f}s | {r['feasible']} / {r['ledger_closed']} |"
        )

    if not args.smoke:
        md.extend(
            [
                "",
                "## 二、汇总对比（`main_industrial` & `blind_extrapolation`）",
                "",
                "| 策略 | `680` (`J / Cmax / Post / s`) | `283` (`J / Cmax / Post / s`) | `Main ALL` | `2338` | `3182` | `Blind ALL` |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for pol in policies:
            vals = []
            for suite, scale in (
                ("main_industrial", "680"),
                ("main_industrial", "283"),
                ("main_industrial", None),
                ("blind_extrapolation", "2338"),
                ("blind_extrapolation", "3182"),
                ("blind_extrapolation", None),
            ):
                m = _agg(all_rows, pol.name, suite, scale)
                vals.append(
                    f"{m['j']:.3f} / {m['cmax_h']:.2f}h / {m['post']:.2f} / {m['wall_s']:.1f}s"
                    if m
                    else "-"
                )
            md.append(f"| **`{pol.name}`** | " + " | ".join(vals) + " |")

    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"DONE -> {out_dir / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
