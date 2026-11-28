"""Stage 1 入口脚本：运行并校验 7 大经典与强复合派工/修复规则基线。"""
from __future__ import annotations

import argparse
import json
from typing import Any

from apal.baselines_work3.harness import Work3FairEvalHarness
from apal.baselines_work3.integrity_guard import IntegrityGuard
from apal.baselines_work3.protocol import load_baselines_config, resolve_repo_path
from apal.baselines_work3.rules import (
    ATCRule,
    EDDRepairRule,
    LPTRepairRule,
    MPRHRule,
    MWKRLWRRule,
    NoRescheduleRule,
    SPTRepairRule,
)


def build_all_rules() -> list[Any]:
    return [
        NoRescheduleRule(),
        SPTRepairRule(),
        LPTRepairRule(),
        EDDRepairRule(),
        MWKRLWRRule(),
        ATCRule(),
        MPRHRule(),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="工作三 Stage 1 规则基线评测")
    parser.add_argument("--suite", default="main_industrial", choices=("main_industrial", "blind_extrapolation"))
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    cfg = load_baselines_config("suites")
    out_dir = resolve_repo_path(cfg.output_root_relpath) / "stage1_rules"
    guard = IntegrityGuard()
    guard.verify()
    harness = Work3FairEvalHarness(
        output_dir=out_dir,
        suite_name=args.suite,
        max_decisions=int(cfg.max_decisions_per_episode),
        ledger_abs_tol=float(cfg.ledger_abs_tol),
    )

    if args.verify_only:
        checks = [
            harness.cold_replay_trace(json.loads(p.read_text(encoding="utf-8")), abs_tol=float(cfg.reconcile_abs_tol))
            for p in sorted(harness.traces_dir.glob("*.json"))
        ]
        print(f"Stage 1 冷复算全部通过，共计 {len(checks)} 条轨迹。")
        return 0

    seeds = [int(s) for s in (args.seeds if args.seeds else cfg.seeds)]
    rules = build_all_rules()
    all_rows: list[dict[str, Any]] = []
    for rule in rules:
        for cond in harness.specs:
            # 确定性规则每个工况只跑 1 次物理仿真后按 5 种子投影落盘（保持与其它算法配对表齐整）
            row_0, doc_0 = harness.evaluate_episode(
                rule, condition=cond, seed=seeds[0], budget_tier="deterministic_rule", save_trace=True
            )
            harness.cold_replay_trace(doc_0, abs_tol=float(cfg.reconcile_abs_tol))
            for s in seeds:
                r_copy = dict(row_0)
                r_copy["seed"] = int(s)
                all_rows.append(r_copy)
            print(f"[Stage1] {rule.name} | {cond}: J={row_0['j_total']:.6f}, h={row_0['cmax_hours']:.2f}h, post={row_0['total_postpones']}, t={row_0['episode_wall_sec']:.2f}s", flush=True)

    Work3FairEvalHarness.write_results_csv(out_dir / f"stage1_rules_{args.suite}.csv", all_rows)
    guard.verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
