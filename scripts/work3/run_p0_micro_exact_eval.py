"""P0 微尺度精确重调度评测脚本：双通道预算门控 + 动态冲突子图 CP-SAT 5 组核心对照与冷复算。

用法：
  正式运行（5 组对照 × main_industrial 4 局 + blind_extrapolation 4 局 + 独立冷复算）：
    D:/Conda/envs/rag_env/python.exe -B -X utf8 scripts/work3/run_p0_micro_exact_eval.py
  烟雾验证（仅 680/nominal 1 局极速跑通 + 独立冷复算）：
    D:/Conda/envs/rag_env/python.exe -B -X utf8 scripts/work3/run_p0_micro_exact_eval.py --smoke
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
from apal.baselines_work3.integrity_guard import IntegrityGuard, sha256_file
from apal.baselines_work3.protocol import lock_all_seeds
from apal.models.work3.actor_critic import ActorCriticWork3
from apal.ns_cp import (
    APALConstraintPlugin,
    MicroExactWrapperPolicy,
    NSCPInterface,
    SLA_QUALITY,
    SLA_REALTIME,
)
from scripts.work3.run_p0_nscp_heuristics import NSCPMWKRRule

DEFAULT_ARM_T1_CKPT: Path = (
    ROOT
    / "runs"
    / "work3_baselines"
    / "_breakthrough"
    / "task_head_20261129_01"
    / "checkpoints"
    / "arm_t1_s43.pt"
)
DEFAULT_OUT_DIR: Path = ROOT / "runs" / "work3_baselines" / "p0_micro_exact_eval_20261130"
PYTHON_EXE: str = sys.executable


def load_arm_t1_actor(ckpt_path: Path, device: torch.device) -> ActorCriticWork3:
    assert ckpt_path.is_file(), f"缺少 Arm-T1 检查点: {ckpt_path}"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload.get("actor_critic_state_dict") or payload.get("state_dict") or payload
    net = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
    )
    net.load_state_dict(sd, strict=True)
    net.to(device)
    net.eval()
    return net


def build_core_policies(
    arm_t1_actor: ActorCriticWork3,
    *,
    smoke: bool = False,
) -> list[MicroExactWrapperPolicy]:
    """构造 5 组核心对照策略（smoke 模式下仅运行主策略 ArmT1-MicroExact-Realtime 1 组）。"""
    nscp = NSCPInterface(APALConstraintPlugin())
    arm_base = FrozenActorPolicyAdapter(
        name="Arm-T1",
        category="main_method",
        actor=arm_t1_actor,
        deterministic=True,
        amp_dtype="fp32",
        lazy_worker_only=True,
    )
    all_policies = [
        MicroExactWrapperPolicy(
            name="ArmT1-MicroExact-Realtime",
            base_policy=arm_base,
            nscp=nscp,
            sla=SLA_REALTIME,
            trigger_mode="dual",
            subgraph_mode="conflict_bfs",
            use_add_hint=True,
            category="main_method",
        ),
        MicroExactWrapperPolicy(
            name="ArmT1-MicroExact-Quality",
            base_policy=arm_base,
            nscp=nscp,
            sla=SLA_QUALITY,
            trigger_mode="dual",
            subgraph_mode="conflict_bfs",
            use_add_hint=True,
            category="main_method",
        ),
        MicroExactWrapperPolicy(
            name="NSCP-MWKR-MicroExact-Realtime",
            base_policy=NSCPMWKRRule(nscp),
            nscp=nscp,
            sla=SLA_REALTIME,
            trigger_mode="phys_only",
            subgraph_mode="conflict_bfs",
            use_add_hint=True,
            category="rule",
        ),
        MicroExactWrapperPolicy(
            name="ArmT1-MicroExact-FixedWindow",
            base_policy=arm_base,
            nscp=nscp,
            sla=SLA_REALTIME,
            trigger_mode="dual",
            subgraph_mode="fixed_window",
            use_add_hint=True,
            category="main_method",
        ),
        MicroExactWrapperPolicy(
            name="ArmT1-MicroExact-ColdStart",
            base_policy=arm_base,
            nscp=nscp,
            sla=SLA_REALTIME,
            trigger_mode="dual",
            subgraph_mode="conflict_bfs",
            use_add_hint=False,
            category="main_method",
        ),
    ]
    if smoke:
        return [all_policies[0]]
    return all_policies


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
    parser = argparse.ArgumentParser(description="P0 双通道预算门控 + 动态冲突子图微尺度 CP-SAT 评测")
    parser.add_argument("--arm-t1-ckpt", type=Path, default=DEFAULT_ARM_T1_CKPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--smoke", action="store_true", help="仅跑 680/nominal 1 局极速验证与独立冷复算")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_all_seeds(int(args.seed), deterministic_torch=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    guard = IntegrityGuard()
    g_start = guard.verify()
    assert g_start["unchanged"] is True

    ckpt_sha = sha256_file(args.arm_t1_ckpt)
    arm_t1 = load_arm_t1_actor(args.arm_t1_ckpt, device)
    policies = build_core_policies(arm_t1, smoke=bool(args.smoke))

    suite_conds: list[tuple[str, list[str]]] = (
        [("main_industrial", ["680/nominal"])]
        if args.smoke
        else [
            ("main_industrial", list(load_suite_specs("main_industrial").keys())),
            ("blind_extrapolation", list(load_suite_specs("blind_extrapolation").keys())),
        ]
    )

    all_rows: list[dict[str, Any]] = []
    all_diags: list[dict[str, Any]] = []
    trace_jobs: list[tuple[str, str, Path]] = []

    for suite, conds in suite_conds:
        harness = Work3FairEvalHarness(output_dir=out_dir / "eval" / suite, suite_name=suite)
        for pol in policies:
            for cond in conds:
                row, _ = harness.evaluate_episode(
                    pol,
                    condition=cond,
                    seed=int(args.seed),
                    budget_tier="micro_exact",
                    save_trace=True,
                )
                diag = pol.get_episode_diagnostics()
                diag_entry = {
                    "algo_name": pol.name,
                    "suite": suite,
                    "condition": cond,
                    "seed": int(args.seed),
                    **diag,
                }
                all_rows.append(row)
                all_diags.append(diag_entry)
                safe_algo = pol.name.replace("/", "_").replace(" ", "_")
                tpath = harness.traces_dir / f"{safe_algo}__micro_exact__s{args.seed}__{cond.replace('/', '_')}.json"
                trace_jobs.append((suite, pol.name, tpath))
                print(
                    f"[{pol.name}] {suite}/{cond}: J={row['j_total']:.4f} Cmax={row['cmax_hours']:.2f}h "
                    f"Post={row['total_postpones']} wall={row['episode_wall_sec']:.2f}s | "
                    f"trig={diag['triggers_used']} imp={diag['strict_improve_count']} "
                    f"fb={diag['hint_fallback_count']} sub={diag['mean_subgraph_size']:.1f} "
                    f"p95={diag['step_wall_p95']:.3f}s",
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

    (out_dir / "diagnostics.json").write_text(
        json.dumps(all_diags, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "device": str(device),
        "arm_t1_ckpt": str(args.arm_t1_ckpt),
        "arm_t1_sha256": ckpt_sha,
        "integrity_end": g_end,
        "cold_replay": cold_res,
        "diagnostics": all_diags,
        "rows": all_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# P0 双通道预算门控 + 动态冲突子图微尺度 CP-SAT 评测报告",
        "",
        f"- **生成时间**: `{summary['generated_at']}`（`smoke={args.smoke}`, `seed={args.seed}`, `device={device}`）",
        f"- **独立冷复算**: `{cold_res['passed']}/{cold_res['checked']}` 通过，`max_abs_err_J = {cold_res['max_abs_err_J']}`，`max_err_postpones = {cold_res['max_err_postpones']}`",
        f"- **IntegrityGuard**: `unchanged={g_end['unchanged']}`, `actor_sha={g_end['actor_critic_sha256'][:12]}...`, `c43_sha={g_end['c43_checkpoint_sha256'][:12]}...`",
        "",
        "## 一、逐局成绩与求解诊断",
        "",
        "| 策略 | 套件 | 条件 | `J` | `Cmax` | `Post` | 耗时 | 触发 / 严优 / 回退 | 均子图 | P95 / Max 步时 |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for r, d in zip(all_rows, all_diags, strict=True):
        md.append(
            f"| `{r['algo_name']}` | `{r['suite']}` | `{r['condition']}` | "
            f"{float(r['j_total']):.4f} | {float(r['cmax_hours']):.2f}h | {int(r['total_postpones'])} | "
            f"{float(r['episode_wall_sec']):.2f}s | {d['triggers_used']} / {d['strict_improve_count']} / {d['hint_fallback_count']} | "
            f"{d['mean_subgraph_size']:.1f} | {d['step_wall_p95']:.3f}s / {d['step_wall_max']:.3f}s |"
        )

    if not args.smoke:
        md.extend(
            [
                "",
                "## 二、汇总对比（`main_industrial` & `blind_extrapolation`）",
                "",
                "| 策略 | `680` | `283` | `Main ALL` | `2338` | `3182` | `Blind ALL` |",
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
