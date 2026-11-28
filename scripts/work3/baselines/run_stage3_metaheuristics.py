"""Stage 3 入口脚本：运行并冷复算六大元启发式与大邻域搜索基线。"""
from __future__ import annotations

import argparse
import json
from typing import Any

from apal.baselines_work3.harness import Work3FairEvalHarness
from apal.baselines_work3.integrity_guard import IntegrityGuard
from apal.baselines_work3.metaheuristics import (
    BeamWork3Policy,
    GAWork3Policy,
    IGWork3Policy,
    QLPSOAPALPolicy,
    SAWork3Policy,
    TwoStageALNSPolicy,
)
from apal.baselines_work3.protocol import load_baselines_config, resolve_repo_path


def build_metaheuristics(algos: list[str], budget_tier: str) -> list[Any]:
    builders = {
        "ga": lambda: GAWork3Policy(budget_tier=budget_tier),
        "sa": lambda: SAWork3Policy(budget_tier=budget_tier),
        "ig": lambda: IGWork3Policy(budget_tier=budget_tier),
        "beam": lambda: BeamWork3Policy(budget_tier=budget_tier),
        "qlpso": lambda: QLPSOAPALPolicy(budget_tier=budget_tier),
        "alns": lambda: TwoStageALNSPolicy(budget_tier=budget_tier),
    }
    return [builders[a]() for a in algos]


def main() -> int:
    parser = argparse.ArgumentParser(description="工作三 Stage 3 元启发式与大邻域基线评测")
    parser.add_argument("--suite", default="main_industrial", choices=("main_industrial", "blind_extrapolation"))
    parser.add_argument("--tier", default="iso_time", choices=("iso_time", "relaxed"))
    parser.add_argument("--algos", nargs="*", default=["ga", "sa", "ig", "beam", "qlpso", "alns"])
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    cfg = load_baselines_config("suites")
    out_dir = resolve_repo_path(cfg.output_root_relpath) / "stage3_metaheuristics"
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
        print(f"Stage 3 冷复算全部通过，共计 {len(checks)} 条轨迹。")
        return 0

    seeds = [int(s) for s in (args.seeds if args.seeds else cfg.seeds)]
    policies = build_metaheuristics(list(args.algos), args.tier)
    rows: list[dict[str, Any]] = []
    for pol in policies:
        for cond in harness.specs:
            for s in seeds:
                row, doc = harness.evaluate_episode(pol, condition=cond, seed=s, budget_tier=args.tier)
                harness.cold_replay_trace(doc, abs_tol=float(cfg.reconcile_abs_tol))
                rows.append(row)
                print(
                    f"[Stage3] {pol.name} s={s} | {cond}: J={row['j_total']:.6f}, h={row['cmax_hours']:.2f}h, t={row['episode_wall_sec']:.2f}s",
                    flush=True,
                )

    Work3FairEvalHarness.write_results_csv(out_dir / f"stage3_{args.tier}_{args.suite}.csv", rows)
    guard.verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
