"""From-Scratch CG-BUFA 与 E2E-PPO-Tuned / E2E-PCGrad-PPO 统一训练与评测入口脚本。

用法示例：
  快速烟雾验证（256 步 + 680/nominal 1 局 + 独立冷复算）：
    D:/Conda/envs/rag_env/python.exe -B -X utf8 scripts/work3/run_cg_bufa_train_and_eval.py --mode cg_bufa --smoke
  本地 4,096 步快速对照：
    D:/Conda/envs/rag_env/python.exe -B -X utf8 scripts/work3/run_cg_bufa_train_and_eval.py --mode cg_bufa --seed 43 --total-env-steps 4096 --out-dir runs/work3_baselines/cg_bufa_runs/cg_bufa_s43_4k
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from apal.baselines_work3.harness import (
    FrozenActorPolicyAdapter,
    RESULT_CSV_FIELDS,
    Work3FairEvalHarness,
    load_suite_specs,
)
from apal.baselines_work3.integrity_guard import IntegrityGuard
from apal.models.work3.actor_critic import ActorCriticWork3
from apal.ns_cp.cg_bufa_trainer import CGBUFAConfig, CGBUFATrainer, VALID_TRAIN_MODES

PYTHON_EXE: str = sys.executable


def run_independent_cold_replay(
    trace_jobs: list[tuple[str, str, Path]],
    out_dir: Path,
    *,
    eval_subdir: str = "eval",
) -> dict[str, Any]:
    """在全新独立 Python 子进程中冷复算全部轨迹并硬断言 err_J == 0.0、err_postpones == 0。"""
    if not trace_jobs:
        return {"checked": 0, "passed": 0, "max_abs_err_J": 0.0, "max_err_postpones": 0, "details": []}
    payload = [
        [suite_name, algo_name, str(out_dir / eval_subdir / suite_name), str(tpath)]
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


def _validate_out_dir_whitelist(out_dir: Path) -> None:
    """校验 runs/ 下的输出目录必须位于 runs/work3_baselines/ 白名单内，避免破坏 IntegrityGuard。"""
    resolved = out_dir.resolve()
    runs_root = (ROOT / "runs").resolve()
    allowed_root = (ROOT / "runs" / "work3_baselines").resolve()
    if (resolved == runs_root or resolved.is_relative_to(runs_root)) and not (
        resolved == allowed_root or resolved.is_relative_to(allowed_root)
    ):
        raise ValueError(
            "runs/ 下的输出目录必须位于 runs/work3_baselines/ 内以符合 IntegrityGuard 只读保护"
        )


def _agg(rows: list[dict[str, Any]], suite: str, scale: str | None) -> dict[str, float] | None:
    sub = [r for r in rows if r["suite"] == suite and (scale is None or str(r["dataset_scale"]) == scale)]
    if not sub:
        return None
    return {
        "j": float(np.mean([float(r["j_total"]) for r in sub])),
        "cmax_h": float(np.mean([float(r["cmax_hours"]) for r in sub])),
        "post": float(np.mean([float(r["total_postpones"]) for r in sub])),
        "wall_s": float(np.mean([float(r["episode_wall_sec"]) for r in sub])),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="From-Scratch CG-BUFA / E2E 统一训练与评测入口")
    parser.add_argument("--mode", choices=VALID_TRAIN_MODES, default="cg_bufa")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--total-env-steps", type=int, default=16384)
    parser.add_argument("--stage1-ratio", type=float, default=0.25)
    parser.add_argument("--reg-lambda", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--potential-shaping-coef", type=float, default=0.0)
    parser.add_argument("--stage2-min-lr-ratio", type=float, default=0.2)
    parser.add_argument("--val-every-steps", type=int, default=8192)
    parser.add_argument("--save-every-steps", type=int, default=4096)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-best", action="store_true", help="若存在 best.pt 则额外评测并与 final 并列写入 summary.json")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="256 步极速训练 + 680/nominal 1 局评测与冷复算")
    args = parser.parse_args(argv)

    total_steps = 256 if args.smoke else int(args.total_env_steps)
    rollout_steps = 64 if args.smoke else int(args.rollout_steps)
    val_every_steps = 0 if args.smoke else int(args.val_every_steps)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else ROOT / "runs" / "work3_baselines" / "cg_bufa_runs" / f"{args.mode}_s{args.seed}_{total_steps}"
    )
    _validate_out_dir_whitelist(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    guard = IntegrityGuard()
    g_start = guard.verify()
    assert g_start["unchanged"] is True

    cfg = CGBUFAConfig(
        mode=args.mode,
        seed=int(args.seed),
        total_env_steps=total_steps,
        stage1_ratio=float(args.stage1_ratio),
        reg_lambda=float(args.reg_lambda),
        lr=float(args.lr),
        gamma=float(args.gamma),
        potential_shaping_coef=float(args.potential_shaping_coef),
        stage2_min_lr_ratio=float(args.stage2_min_lr_ratio),
        val_every_steps=val_every_steps,
        save_every_steps=int(args.save_every_steps),
        rollout_steps=rollout_steps,
        ppo_epochs=2 if args.smoke else 4,
        minibatch_size=32,
    )
    trainer = CGBUFATrainer(cfg, out_dir=out_dir)
    train_res = trainer.train(resume_from=args.resume)

    def _run_eval_for_actor(
        actor_obj: ActorCriticWork3,
        *,
        policy_name: str,
        eval_subdir: str,
    ) -> tuple[list[dict[str, Any]], list[tuple[str, str, Path]]]:
        rows: list[dict[str, Any]] = []
        jobs: list[tuple[str, str, Path]] = []
        policy = FrozenActorPolicyAdapter(
            name=policy_name,
            category="main_method" if args.mode == "cg_bufa" else "drl_from_scratch",
            actor=actor_obj,
            deterministic=True,
            amp_dtype="fp32",
            lazy_worker_only=True,
        )
        suite_conds: list[tuple[str, list[str]]] = (
            [("main_industrial", ["680/nominal"])]
            if args.smoke
            else [
                ("main_industrial", list(load_suite_specs("main_industrial").keys())),
                ("blind_extrapolation", list(load_suite_specs("blind_extrapolation").keys())),
            ]
        )
        for suite, conds in suite_conds:
            harness = Work3FairEvalHarness(
                output_dir=out_dir / eval_subdir / suite, suite_name=suite
            )
            for cond in conds:
                row, _ = harness.evaluate_episode(
                    policy,
                    condition=cond,
                    seed=int(args.seed),
                    budget_tier=f"from_scratch_{total_steps}",
                    save_trace=True,
                )
                rows.append(row)
                safe_algo = policy.name.replace("/", "_").replace(" ", "_")
                tpath = (
                    harness.traces_dir
                    / f"{safe_algo}__from_scratch_{total_steps}__s{args.seed}__{cond.replace('/', '_')}.json"
                )
                jobs.append((suite, policy.name, tpath))
                print(
                    f"[EVAL:{policy.name}] {suite}/{cond}: J={row['j_total']:.4f} "
                    f"Cmax={row['cmax_hours']:.2f}h Post={row['total_postpones']} "
                    f"wall={row['episode_wall_sec']:.2f}s",
                    flush=True,
                )
        return rows, jobs

    def _pack_aggregates(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "main_680": _agg(rows, "main_industrial", "680"),
            "main_283": _agg(rows, "main_industrial", "283"),
            "main_all": _agg(rows, "main_industrial", None),
            "blind_2338": _agg(rows, "blind_extrapolation", "2338"),
            "blind_3182": _agg(rows, "blind_extrapolation", "3182"),
            "blind_all": _agg(rows, "blind_extrapolation", None),
        }

    eval_rows: list[dict[str, Any]] = []
    trace_jobs: list[tuple[str, str, Path]] = []
    best_eval_section: dict[str, Any] | None = None
    if not args.skip_eval:
        eval_rows, trace_jobs = _run_eval_for_actor(
            trainer.actor,
            policy_name=f"{args.mode}_s{args.seed}",
            eval_subdir="eval",
        )
        best_ckpt_str = train_res.get("best_checkpoint")
        if args.eval_best and best_ckpt_str and Path(best_ckpt_str).is_file():
            best_actor = ActorCriticWork3(
                condition_queries=True,
                query_feature_injection=True,
                query_injection_scope="worker",
            ).to(trainer.device)
            best_payload = torch.load(
                Path(best_ckpt_str), map_location="cpu", weights_only=False
            )
            best_actor.load_state_dict(best_payload["actor_critic_state_dict"], strict=True)
            best_rows, best_jobs = _run_eval_for_actor(
                best_actor,
                policy_name=f"{args.mode}_s{args.seed}_best",
                eval_subdir="eval_best",
            )
            best_cold_res = run_independent_cold_replay(
                best_jobs, out_dir, eval_subdir="eval_best"
            )
            best_eval_section = {
                "checkpoint": str(best_ckpt_str),
                "best_val_j": train_res.get("best_val_j"),
                "cold_replay": best_cold_res,
                "aggregates": _pack_aggregates(best_rows),
                "eval_rows": best_rows,
            }

    cold_res = run_independent_cold_replay(trace_jobs, out_dir, eval_subdir="eval")
    g_end = guard.verify()
    assert g_end["unchanged"] is True

    if eval_rows:
        with (out_dir / "eval_results.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(RESULT_CSV_FIELDS))
            w.writeheader()
            for r in eval_rows:
                w.writerow({k: r.get(k) for k in RESULT_CSV_FIELDS})

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(args.smoke),
        "config": {
            "mode": args.mode,
            "seed": int(args.seed),
            "total_env_steps": total_steps,
            "stage1_ratio": float(args.stage1_ratio),
            "reg_lambda": float(args.reg_lambda),
            "lr": float(args.lr),
            "gamma": float(args.gamma),
            "potential_shaping_coef": float(args.potential_shaping_coef),
            "stage2_min_lr_ratio": float(args.stage2_min_lr_ratio),
            "val_every_steps": val_every_steps,
            "save_every_steps": int(args.save_every_steps),
            "eval_best": bool(args.eval_best),
        },
        "train": train_res,
        "cold_replay": cold_res,
        "integrity_end": g_end,
        "aggregates": _pack_aggregates(eval_rows),
        "eval_rows": eval_rows,
    }
    if best_eval_section is not None:
        summary["best_eval"] = best_eval_section
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# From-Scratch `{args.mode}` 训练与评测报告（`seed={args.seed}`, `steps={total_steps}`）",
        "",
        f"- **生成时间**: `{summary['generated_at']}`（`smoke={args.smoke}`）",
        f"- **训练概况**: `updates={train_res['updates']}`, 耗时 `{train_res['train_wall_sec']:.1f}s`, "
        f"峰值显存 `allocated={train_res['peak_vram_allocated_mb']:.1f}MB / reserved={train_res['peak_vram_reserved_mb']:.1f}MB`",
        f"- **检查点**: `{train_res['checkpoint']}`",
        f"- **独立冷复算**: `{cold_res['passed']}/{cold_res['checked']}` 通过，`max_abs_err_J = {cold_res['max_abs_err_J']}`，`max_err_postpones = {cold_res['max_err_postpones']}`",
        f"- **IntegrityGuard**: `unchanged={g_end['unchanged']}`, `actor_sha={g_end['actor_critic_sha256'][:12]}...`",
        "",
    ]
    if eval_rows:
        md.extend(
            [
                "## 评测明细（FP32 + `lazy_worker_only=True`）",
                "",
                "| 套件 | 条件 | `J` | `Cmax` | `Post` | 耗时 (s) | 可行 / 账本 |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in eval_rows:
            md.append(
                f"| `{r['suite']}` | `{r['condition']}` | {float(r['j_total']):.4f} | "
                f"{float(r['cmax_hours']):.2f}h | {int(r['total_postpones'])} | "
                f"{float(r['episode_wall_sec']):.2f}s | {r['feasible']} / {r['ledger_closed']} |"
            )
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"DONE -> {out_dir / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
