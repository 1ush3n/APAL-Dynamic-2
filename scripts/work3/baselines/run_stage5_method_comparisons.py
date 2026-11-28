"""Stage 5 执行脚本：方法学强对标（C43-Lookahead、PO-COP-BT、Standard-DPO、HAD-DRL）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apal.baselines_work3.harness import FrozenActorPolicyAdapter, Work3FairEvalHarness, load_suite_specs
from apal.baselines_work3.integrity_guard import IntegrityGuard
from apal.baselines_work3.method_comparisons import (
    C43LookaheadPolicy,
    HADDRLPolicyWrapper,
    evaluate_native_worker_head_on_counterfactuals,
    load_c43_frozen_actor,
    train_dpo_head,
    train_had_drl_two_stage,
    train_po_cop_bt_head,
)
from apal.baselines_work3.protocol import (
    configure_rtx4060_runtime,
    load_baselines_config,
    lock_all_seeds,
)

ALL_METHODS: tuple[str, ...] = ("c43_lookahead", "po_cop_bt", "standard_dpo", "had_drl")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="工作三 Stage 5 方法学强对标运行脚本")
    parser.add_argument("--method", default="all", choices=[*ALL_METHODS, "all"])
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--phase", default="phase_a", choices=["phase_a", "phase_b"])
    parser.add_argument("--resume", default=None)
    parser.add_argument("--suite", default="main_industrial", choices=["main_industrial", "blind_extrapolation"])
    parser.add_argument("--output-dir", default="runs/work3_baselines/stage5_comparisons")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_baselines_config("drl_two_stage")
    configure_rtx4060_runtime(vram_fraction=float(cfg.hardware.per_process_vram_fraction))
    lock_all_seeds(int(args.seed), deterministic_torch=True)

    guard = IntegrityGuard()
    guard.verify()

    out_dir = ROOT / Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    harness = Work3FairEvalHarness(output_dir=out_dir / "eval", suite_name=args.suite)
    cond_names = list(load_suite_specs(args.suite).keys())
    if args.verify_only:
        cond_names = cond_names[:1]

    selected = list(ALL_METHODS) if args.method == "all" else [str(args.method)]
    rows: list[dict[str, Any]] = []
    meta_records: list[dict[str, Any]] = []

    for method in selected:
        if method == "c43_lookahead":
            c43_actor = load_c43_frozen_actor(device="cuda" if __import__("torch").cuda.is_available() else "cpu")
            tiers = ("iso_time",) if args.verify_only else ("iso_time", "relaxed")
            for tier in tiers:
                pol = C43LookaheadPolicy(
                    actor=c43_actor,
                    tier=tier,
                    top_k=2 if args.verify_only else None,
                    rollout_horizon_steps=4 if args.verify_only else None,
                )
                for cond_name in cond_names:
                    row, trace_doc = harness.evaluate_episode(
                        pol,
                        condition=cond_name,
                        seed=int(args.seed),
                        budget_tier=tier,
                        save_trace=True,
                    )
                    rows.append(row)
                    if args.verify_only:
                        replay_res = harness.cold_replay_trace(trace_doc)
                        assert float(replay_res["err_J"]) <= 1e-6

        elif method in ("po_cop_bt", "standard_dpo"):
            steps = 6 if args.verify_only else int(cfg.stage5.preference_opt.steps)
            lr_list = [3.0e-3] if args.verify_only else [float(x) for x in cfg.stage5.preference_opt.lr_grid]
            for lr in lr_list:
                if method == "po_cop_bt":
                    res = train_po_cop_bt_head(
                        output_dir=out_dir / method,
                        seed=int(args.seed),
                        lr=lr,
                        steps=steps,
                        beta=float(cfg.stage5.preference_opt.po_cop_beta),
                    )
                else:
                    res = train_dpo_head(
                        output_dir=out_dir / method,
                        seed=int(args.seed),
                        lr=lr,
                        steps=steps,
                        beta=float(cfg.stage5.preference_opt.dpo_beta),
                    )
                cf_eval = evaluate_native_worker_head_on_counterfactuals(res["model"])
                meta_records.append({k: v for k, v in res.items() if k != "model"} | cf_eval)
                pol = FrozenActorPolicyAdapter(
                    name=f"{method}_lr{lr}",
                    category="frozen_c43_adapter",
                    actor=res["model"],
                    deterministic=True,
                    amp_dtype="fp32",
                )
                for cond_name in cond_names:
                    row, trace_doc = harness.evaluate_episode(
                        pol,
                        condition=cond_name,
                        seed=int(args.seed),
                        budget_tier=f"lr{lr}",
                        save_trace=True,
                    )
                    rows.append(row)
                    if args.verify_only:
                        replay_res = harness.cold_replay_trace(trace_doc)
                        assert float(replay_res["err_J"]) <= 1e-6

        elif method == "had_drl":
            res = train_had_drl_two_stage(
                output_dir=out_dir / "had_drl",
                seed=int(args.seed),
                phase=str(args.phase),
                resume_from=Path(args.resume) if args.resume else None,
                max_env_steps_override=32 if args.verify_only else None,
                rollout_steps_override=16 if args.verify_only else None,
                micro_batch_size_override=8 if args.verify_only else None,
                suite_name="main_industrial",
            )
            meta_records.append({k: v for k, v in res.items() if k != "model"})
            dev = next(res["model"].parameters()).device
            pol = HADDRLPolicyWrapper(model=res["model"], device=dev, deterministic=True)
            for cond_name in cond_names:
                row, trace_doc = harness.evaluate_episode(
                    pol,
                    condition=cond_name,
                    seed=int(args.seed),
                    budget_tier=str(args.phase),
                    save_trace=True,
                )
                rows.append(row)
                if args.verify_only:
                    replay_res = harness.cold_replay_trace(trace_doc)
                    assert float(replay_res["err_J"]) <= 1e-6

    harness.write_results_csv(out_dir / f"stage5_{args.suite}_s{args.seed}.csv", rows)
    (out_dir / f"stage5_{args.suite}_s{args.seed}_meta.json").write_text(
        json.dumps(meta_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    guard.verify()
    print(json.dumps({"status": "OK", "rows": len(rows), "meta": len(meta_records)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
