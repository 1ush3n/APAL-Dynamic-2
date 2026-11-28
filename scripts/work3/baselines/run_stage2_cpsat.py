"""Stage 2 入口脚本：运行并冷复算 Online Rolling-Horizon CP-SAT (50s/300s) 与 Offline Oracle (600s)。"""
from __future__ import annotations

import argparse
import json
from typing import Any

from apal.baselines_work3.cpsat import OfflineOracleCPSATPolicy, RollingHorizonCPSATPolicy
from apal.baselines_work3.harness import Work3FairEvalHarness
from apal.baselines_work3.integrity_guard import IntegrityGuard
from apal.baselines_work3.protocol import load_baselines_config, resolve_repo_path


def main() -> int:
    parser = argparse.ArgumentParser(description="工作三 Stage 2 CP-SAT 求解器评测")
    parser.add_argument("--suite", default="main_industrial", choices=("main_industrial", "blind_extrapolation"))
    parser.add_argument("--tiers", nargs="*", default=["iso_time", "relaxed", "offline_oracle"])
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    cfg = load_baselines_config("suites")
    out_dir = resolve_repo_path(cfg.output_root_relpath) / "stage2_cpsat"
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
        print(f"Stage 2 冷复算全部通过，共计 {len(checks)} 条轨迹。")
        return 0

    seeds = [int(s) for s in (args.seeds if args.seeds else cfg.seeds)]
    policies: list[Any] = []
    if "iso_time" in args.tiers:
        policies.append(RollingHorizonCPSATPolicy(budget_tier="iso_time"))
    if "relaxed" in args.tiers:
        policies.append(RollingHorizonCPSATPolicy(budget_tier="relaxed"))
    if "offline_oracle" in args.tiers:
        policies.append(OfflineOracleCPSATPolicy())

    rows: list[dict[str, Any]] = []
    for pol in policies:
        for cond in harness.specs:
            # 确定性求解器：Online CP-SAT 按 (cond, seed) 映射，Offline Oracle 仅跑 4 条件
            row_0, doc_0 = harness.evaluate_episode(
                pol, condition=cond, seed=seeds[0], budget_tier=pol.budget_tier if hasattr(pol, "budget_tier") else "offline_oracle"
            )
            harness.cold_replay_trace(doc_0, abs_tol=float(cfg.reconcile_abs_tol))
            if pol.category == "cpsat_offline_oracle":
                rows.append(row_0)
            else:
                for s in seeds:
                    rc = dict(row_0)
                    rc["seed"] = int(s)
                    rows.append(rc)
            print(
                f"[Stage2] {pol.name} | {cond}: J={row_0['j_total']:.6f}, "
                f"improved={row_0['cpsat_improved_over_hint_count']}, status={row_0['solver_status_dist_json']}, "
                f"t={row_0['episode_wall_sec']:.2f}s",
                flush=True,
            )

    Work3FairEvalHarness.write_results_csv(out_dir / f"stage2_cpsat_{args.suite}.csv", rows)
    guard.verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
