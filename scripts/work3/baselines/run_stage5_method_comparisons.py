"""Stage 5 执行脚本：方法学强对标（C43-Lookahead、PO-COP-BT、Standard-DPO、HAD-DRL）。"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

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


def _parse_seeds(seed: int, seeds_arg: str | None) -> list[int]:
    if not seeds_arg:
        return [int(seed)]
    vals = [int(part.strip()) for part in str(seeds_arg).split(",") if part.strip()]
    assert vals, "--seeds 参数不能为空"
    return vals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="工作三 Stage 5 方法学强对标运行脚本")
    parser.add_argument("--method", default="all", choices=[*ALL_METHODS, "all"])
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--seeds", default=None, help="逗号分隔种子列表，如 43,44,45,46,47（优先于 --seed）")
    parser.add_argument("--lr", type=float, default=None, help="为 PO-COP-BT / DPO 指定单个锁定学习率以跳过 lr_grid")
    parser.add_argument("--phase", default="phase_a", choices=["phase_a", "phase_b"])
    parser.add_argument("--resume", default=None)
    parser.add_argument("--suite", default="main_industrial", choices=["main_industrial", "blind_extrapolation"])
    parser.add_argument("--output-dir", default="runs/work3_baselines/stage5_comparisons")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_baselines_config("drl_two_stage")
    configure_rtx4060_runtime(vram_fraction=float(cfg.hardware.per_process_vram_fraction))
    seed_list = _parse_seeds(int(args.seed), args.seeds)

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
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    for cur_seed in seed_list:
        lock_all_seeds(cur_seed, deterministic_torch=True)
        for method in selected:
            if method == "c43_lookahead":
                c43_actor = load_c43_frozen_actor(device=device_str)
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
                            seed=cur_seed,
                            budget_tier=tier,
                            save_trace=True,
                        )
                        rows.append(row)
                        if args.verify_only:
                            replay_res = harness.cold_replay_trace(trace_doc)
                            assert float(replay_res["err_J"]) <= 1e-6

            elif method in ("po_cop_bt", "standard_dpo"):
                steps = 6 if args.verify_only else int(cfg.stage5.preference_opt.steps)
                if args.lr is not None:
                    lr_list = [float(args.lr)]
                elif args.verify_only:
                    lr_list = [3.0e-3]
                else:
                    lr_list = [float(x) for x in cfg.stage5.preference_opt.lr_grid]

                for lr in lr_list:
                    if method == "po_cop_bt":
                        res = train_po_cop_bt_head(
                            output_dir=out_dir / method,
                            seed=cur_seed,
                            lr=lr,
                            steps=steps,
                            beta=float(cfg.stage5.preference_opt.po_cop_beta),
                        )
                    else:
                        res = train_dpo_head(
                            output_dir=out_dir / method,
                            seed=cur_seed,
                            lr=lr,
                            steps=steps,
                            beta=float(cfg.stage5.preference_opt.dpo_beta),
                        )
                    cf_eval = evaluate_native_worker_head_on_counterfactuals(res["model"])
                    meta_records.append({k: v for k, v in res.items() if k != "model"} | cf_eval)
                    pol_pref = FrozenActorPolicyAdapter(
                        name=f"{method}_lr{lr}",
                        category="frozen_c43_adapter",
                        actor=res["model"],
                        deterministic=True,
                        amp_dtype="fp32",
                    )
                    for cond_name in cond_names:
                        row, trace_doc = harness.evaluate_episode(
                            pol_pref,
                            condition=cond_name,
                            seed=cur_seed,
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
                    seed=cur_seed,
                    phase=str(args.phase),
                    resume_from=Path(args.resume) if args.resume else None,
                    max_env_steps_override=32 if args.verify_only else None,
                    rollout_steps_override=16 if args.verify_only else None,
                    micro_batch_size_override=8 if args.verify_only else None,
                )
                meta_records.append({k: v for k, v in res.items() if k != "model"})
                dev = next(res["model"].parameters()).device
                pol_had = HADDRLPolicyWrapper(model=res["model"], device=dev, deterministic=True)
                for cond_name in cond_names:
                    row, trace_doc = harness.evaluate_episode(
                        pol_had,
                        condition=cond_name,
                        seed=cur_seed,
                        budget_tier=str(args.phase),
                        save_trace=True,
                    )
                    rows.append(row)
                    if args.verify_only:
                        replay_res = harness.cold_replay_trace(trace_doc)
                        assert float(replay_res["err_J"]) <= 1e-6

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stem = (
        f"stage5_{args.suite}_s{seed_list[0]}"
        if len(seed_list) == 1
        else f"stage5_{args.suite}_seeds{len(seed_list)}"
    )
    harness.write_results_csv(out_dir / f"{stem}.csv", rows)
    (out_dir / f"{stem}_meta.json").write_text(
        json.dumps(meta_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    guard.verify()
    print(json.dumps({"status": "OK", "seeds": seed_list, "rows": len(rows), "meta": len(meta_records)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
