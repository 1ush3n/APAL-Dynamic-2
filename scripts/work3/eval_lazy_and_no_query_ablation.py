"""工作三单工序惰性查询（0.0 等价性与提速）+ No-Query 语义消融独立评测脚本。

严格只读复用 Arm-T1 检查点与原版 ActorCriticWork3，零训练、零修改受保护资产。
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from apal.baselines_work3.harness import (
    FrozenActorPolicyAdapter,
    Work3FairEvalHarness,
    load_suite_specs,
)
from apal.baselines_work3.integrity_guard import IntegrityGuard, sha256_file
from apal.baselines_work3.protocol import lock_all_seeds
from apal.envs.work3.scheduling_queries import SchedulingQueries
from apal.models.work3.actor_critic import ActorCriticWork3

DEFAULT_CKPT: Path = (
    ROOT
    / "runs"
    / "work3_baselines"
    / "_breakthrough"
    / "task_head_20261129_01"
    / "checkpoints"
    / "arm_t1_s43.pt"
)
DEFAULT_OUT: Path = ROOT / "runs" / "work3_baselines" / "lazy_and_no_query_ablation_20261130"
PYTHON_EXE: str = sys.executable


@contextmanager
def count_completions_calls() -> Iterator[list[int]]:
    """无侵入统计 SchedulingQueries.completions 实际调用次数。"""
    counter = [0]
    orig = SchedulingQueries.completions

    def _wrapped(self: SchedulingQueries, task_key: str):
        counter[0] += 1
        return orig(self, task_key)

    SchedulingQueries.completions = _wrapped  # type: ignore[method-assign]
    try:
        yield counter
    finally:
        SchedulingQueries.completions = orig  # type: ignore[method-assign]


def load_arm_t1_actor(
    ckpt_path: Path,
    *,
    query_feature_injection: bool,
    device: torch.device,
) -> ActorCriticWork3:
    """加载 Arm-T1 权重（支持原生 query_feature_injection=True/False 消融开关，不改权重）。"""
    assert ckpt_path.is_file(), f"缺少检查点: {ckpt_path}"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload.get("actor_critic_state_dict") or payload.get("state_dict") or payload
    scope = "worker" if query_feature_injection else "all"
    net = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=bool(query_feature_injection),
        query_injection_scope=scope,
    )
    net.load_state_dict(sd, strict=True)
    net.to(device)
    net.eval()
    return net


def run_group_on_suite(
    *,
    group_key: str,
    policy: FrozenActorPolicyAdapter,
    suite_name: str,
    out_dir: Path,
    seed: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, Path]]]:
    """在指定评测套件上执行完整闭环评测并统计每局 completions() 调用次数。"""
    harness = Work3FairEvalHarness(output_dir=out_dir / "eval" / suite_name, suite_name=suite_name)
    specs = load_suite_specs(suite_name)
    rows: list[dict[str, Any]] = []
    trace_jobs: list[tuple[str, str, Path]] = []

    for cond_name in specs.keys():
        with count_completions_calls() as calls:
            row, trace = harness.evaluate_episode(
                policy,
                condition=cond_name,
                seed=int(seed),
                budget_tier=group_key,
                save_trace=True,
            )
        row_out = dict(row)
        row_out["group"] = group_key
        row_out["suite"] = suite_name
        row_out["completions_calls"] = int(calls[0])
        row_out["trace_path"] = str(
            harness.traces_dir
            / f"{policy.name}__{group_key}__s{seed}__{cond_name.replace('/', '_')}.json"
        )
        # 记录动作摘要便于核对逐位一致
        row_out["num_trace_actions"] = len(trace.get("trace", []))
        rows.append(row_out)
        trace_jobs.append((suite_name, group_key, Path(row_out["trace_path"])))
        print(
            f"[{group_key}] {suite_name}/{cond_name}: "
            f"J={row['j_total']:.6f} Cmax={row['cmax_hours']:.2f}h Post={row['total_postpones']} "
            f"wall={row['episode_wall_sec']:.2f}s dec={row['num_decisions']} calls={calls[0]} "
            f"feasible={row['feasible']} ledger={row['ledger_closed']}",
            flush=True,
        )
    return rows, trace_jobs


def run_independent_cold_replay(
    trace_jobs: list[tuple[str, str, Path]],
    out_dir: Path,
) -> dict[str, Any]:
    """在全新独立 Python 子进程中冷复算轨迹并硬断言 err_J == 0.0。"""
    payload = [
        [suite_name, group_key, str(out_dir / "eval" / suite_name), str(tpath)]
        for suite_name, group_key, tpath in trace_jobs
    ]
    code = r"""
import json, sys
from pathlib import Path
from apal.baselines_work3.harness import Work3FairEvalHarness

jobs = json.loads(sys.argv[1])
harnesses = {}
results = []
for suite_name, group_key, eval_dir_str, trace_str in jobs:
    if suite_name not in harnesses:
        harnesses[suite_name] = Work3FairEvalHarness(output_dir=Path(eval_dir_str), suite_name=suite_name)
    doc = json.loads(Path(trace_str).read_text(encoding="utf-8"))
    res = harnesses[suite_name].cold_replay_trace(doc, abs_tol=1e-6)
    res["suite"] = suite_name
    res["group"] = group_key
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
        raise RuntimeError(f"独立冷复算子进程失败 (rc={proc.returncode}):\n{proc.stderr}")
    details = json.loads(proc.stdout.strip().splitlines()[-1])
    max_err_j = max(float(r["err_J"]) for r in details)
    max_err_h = max(float(r["err_hours"]) for r in details)
    max_err_p = max(int(r["err_postpones"]) for r in details)
    assert max_err_j == 0.0, f"冷复算 err_J 非零: {max_err_j}"
    assert max_err_p == 0, f"冷复算 err_postpones 非零: {max_err_p}"
    return {
        "checked": len(details),
        "passed": len(details),
        "max_abs_err_J": max_err_j,
        "max_abs_err_hours": max_err_h,
        "max_err_postpones": max_err_p,
        "details": details,
    }


def _agg_scale(rows: list[dict[str, Any]], suite: str, scale: str | None) -> dict[str, float]:
    sub = [r for r in rows if r["suite"] == suite and (scale is None or str(r["dataset_scale"]) == scale)]
    assert sub, f"缺少聚合行: suite={suite}, scale={scale}"
    return {
        "j": float(np.mean([float(r["j_total"]) for r in sub])),
        "cmax_h": float(np.mean([float(r["cmax_hours"]) for r in sub])),
        "post": float(np.mean([float(r["total_postpones"]) for r in sub])),
        "wall_s": float(np.mean([float(r["episode_wall_sec"]) for r in sub])),
        "calls": float(np.mean([int(r["completions_calls"]) for r in sub])),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="工作三单工序惰性查询等价性/提速 + No-Query 语义消融")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--reuse-traces-log",
        type=Path,
        default=None,
        help="可选：从已落盘的 24 条 trace JSON 与同次运行日志中恢复 completions_calls 并执行硬断言与独立冷复算",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_all_seeds(int(args.seed), deterministic_torch=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    guard = IntegrityGuard()
    g_start = guard.verify()
    assert g_start["unchanged"] is True, "开局 IntegrityGuard 异常"

    ckpt_sha = sha256_file(args.checkpoint)
    print(f"Checkpoint: {args.checkpoint} (sha256={ckpt_sha[:12]}...) | device={device}", flush=True)

    # 加载同源权重：Eager/Lazy 共享 query_feature_injection=True(scope=worker)，No-Query 用原生 False(scope=all)
    actor_query = load_arm_t1_actor(args.checkpoint, query_feature_injection=True, device=device)
    actor_no_query = load_arm_t1_actor(args.checkpoint, query_feature_injection=False, device=device)

    pol_eager = FrozenActorPolicyAdapter(
        name="Arm-T1-Eager",
        category="main_method",
        actor=actor_query,
        deterministic=True,
        amp_dtype="fp32",
        lazy_worker_only=False,
    )
    pol_lazy = FrozenActorPolicyAdapter(
        name="Arm-T1-Lazy",
        category="main_method",
        actor=actor_query,
        deterministic=True,
        amp_dtype="fp32",
        lazy_worker_only=True,
    )
    pol_no_query = FrozenActorPolicyAdapter(
        name="Arm-T1-NoQuery",
        category="main_method",
        actor=actor_no_query,
        deterministic=True,
        amp_dtype="fp32",
        lazy_worker_only=False,
    )

    suites = ("main_industrial", "blind_extrapolation")
    all_rows: dict[str, list[dict[str, Any]]] = {"eager": [], "lazy": [], "no_query": []}
    cold_jobs: list[tuple[str, str, Path]] = []

    if args.reuse_traces_log is not None:
        import re

        calls_map: dict[tuple[str, str, str], int] = {}
        pat = re.compile(r"^\[(\w+)\]\s+(\w+)/([^:]+):.*calls=(\d+)")
        for line in args.reuse_traces_log.read_text(encoding="utf-8").splitlines():
            m = pat.match(line.strip())
            if m:
                calls_map[(m.group(1), m.group(2), m.group(3))] = int(m.group(4))
        pol_names = {"eager": "Arm-T1-Eager", "lazy": "Arm-T1-Lazy", "no_query": "Arm-T1-NoQuery"}
        for suite in suites:
            specs = load_suite_specs(suite)
            for grp in ("eager", "lazy", "no_query"):
                for cond_name in specs.keys():
                    tpath = (
                        out_dir
                        / "eval"
                        / suite
                        / "traces"
                        / f"{pol_names[grp]}__{grp}__s{args.seed}__{cond_name.replace('/', '_')}.json"
                    )
                    assert tpath.is_file(), f"缺少已落盘 trace: {tpath}"
                    doc = json.loads(tpath.read_text(encoding="utf-8"))
                    row_out = dict(doc["row"])
                    row_out["group"] = grp
                    row_out["suite"] = suite
                    row_out["completions_calls"] = calls_map[(grp, suite, cond_name)]
                    row_out["trace_path"] = str(tpath)
                    row_out["num_trace_actions"] = len(doc["trace"])
                    all_rows[grp].append(row_out)
                    if grp in ("lazy", "no_query"):
                        cold_jobs.append((suite, grp, tpath))
    else:
        # 预热一次 CUDA kernel，避免首个评估局包含一次性上下文初始化抖动
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for suite in suites:
            r_e, _ = run_group_on_suite(group_key="eager", policy=pol_eager, suite_name=suite, out_dir=out_dir, seed=args.seed)
            r_l, j_l = run_group_on_suite(group_key="lazy", policy=pol_lazy, suite_name=suite, out_dir=out_dir, seed=args.seed)
            r_n, j_n = run_group_on_suite(group_key="no_query", policy=pol_no_query, suite_name=suite, out_dir=out_dir, seed=args.seed)
            all_rows["eager"].extend(r_e)
            all_rows["lazy"].extend(r_l)
            all_rows["no_query"].extend(r_n)
            cold_jobs.extend(j_l)
            cold_jobs.extend(j_n)

    # 硬验收断言：Eager vs Lazy 逐局 0.0 等价性与动作序列逐位一致
    equiv_checks: list[dict[str, Any]] = []
    for re, rl in zip(all_rows["eager"], all_rows["lazy"], strict=True):
        assert re["suite"] == rl["suite"] and re["condition"] == rl["condition"]
        diff_j = abs(float(rl["j_total"]) - float(re["j_total"]))
        diff_cmax = abs(float(rl["cmax_hours"]) - float(re["cmax_hours"]))
        diff_post = int(rl["total_postpones"]) - int(re["total_postpones"])
        assert diff_j == 0.0, f"{re['condition']} J 不等价: {diff_j}"
        assert diff_cmax == 0.0, f"{re['condition']} Cmax 不等价: {diff_cmax}"
        assert diff_post == 0, f"{re['condition']} Post 不等价: {diff_post}"

        # 核对轨迹动作列表逐位一致
        t_e = json.loads(Path(re["trace_path"]).read_text(encoding="utf-8"))
        t_l = json.loads(Path(rl["trace_path"]).read_text(encoding="utf-8"))
        assert t_l["trace"] == t_e["trace"], f"{re['condition']} 动作序列不一致！"

        speedup = float(re["episode_wall_sec"]) / max(1e-9, float(rl["episode_wall_sec"]))
        call_ratio = float(re["completions_calls"]) / max(1, int(rl["completions_calls"]))
        call_drop_pct = 100.0 * (1.0 - float(rl["completions_calls"]) / max(1, int(re["completions_calls"])))
        equiv_checks.append(
            {
                "suite": re["suite"],
                "condition": re["condition"],
                "j_eager": float(re["j_total"]),
                "j_lazy": float(rl["j_total"]),
                "abs_diff_j": diff_j,
                "cmax_eager_h": float(re["cmax_hours"]),
                "cmax_lazy_h": float(rl["cmax_hours"]),
                "abs_diff_cmax_h": diff_cmax,
                "post_eager": int(re["total_postpones"]),
                "post_lazy": int(rl["total_postpones"]),
                "wall_eager_s": float(re["episode_wall_sec"]),
                "wall_lazy_s": float(rl["episode_wall_sec"]),
                "speedup_x": speedup,
                "calls_eager": int(re["completions_calls"]),
                "calls_lazy": int(rl["completions_calls"]),
                "calls_reduction_x": call_ratio,
                "calls_drop_pct": call_drop_pct,
                "actions_exact_match": True,
            }
        )

    # 独立子进程冷复算（Lazy 8 局 + No-Query 8 局 = 16/16）
    cold_res = run_independent_cold_replay(cold_jobs, out_dir)
    g_end = guard.verify()
    assert g_end["unchanged"] is True, "收尾 IntegrityGuard 异常"

    # 写出 CSV 与 JSON
    flat_rows = all_rows["eager"] + all_rows["lazy"] + all_rows["no_query"]
    csv_fields = [
        "group", "suite", "condition", "dataset_scale", "algo_name", "seed",
        "j_total", "cmax_hours", "total_postpones", "num_decisions",
        "episode_wall_sec", "decision_wall_sec", "completions_calls",
        "feasible", "ledger_closed",
    ]
    with (out_dir / "ablation_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in flat_rows:
            w.writerow({k: r.get(k) for k in csv_fields})

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": ckpt_sha,
        "device": str(device),
        "seed": int(args.seed),
        "integrity_end": g_end,
        "cold_replay": cold_res,
        "equiv_checks": equiv_checks,
        "aggregates": {
            grp: {
                "main_680": _agg_scale(rows, "main_industrial", "680"),
                "main_283": _agg_scale(rows, "main_industrial", "283"),
                "main_all": _agg_scale(rows, "main_industrial", None),
                "blind_2338": _agg_scale(rows, "blind_extrapolation", "2338"),
                "blind_3182": _agg_scale(rows, "blind_extrapolation", "3182"),
                "blind_all": _agg_scale(rows, "blind_extrapolation", None),
            }
            for grp, rows in all_rows.items()
        },
        "rows": flat_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成 Markdown 报告
    lines = [
        "# 工作三单工序惰性查询（`lazy_worker_only`）+ No-Query 语义消融报告",
        "",
        f"- **生成时间**: `{summary['generated_at']}`",
        f"- **基准权重**: `Arm-T1` (`{args.checkpoint.name}`, `sha256={ckpt_sha[:12]}...`, `seed={args.seed}`, `device={device}`, `FP32`)",
        f"- **独立冷复算**: `{cold_res['passed']}/{cold_res['checked']}` 通过（Lazy 8 局 + No-Query 8 局），`max_abs_err_J = {cold_res['max_abs_err_J']}`，`max_err_postpones = {cold_res['max_err_postpones']}`",
        f"- **IntegrityGuard**: `unchanged={g_end['unchanged']}`, `actor_sha={g_end['actor_critic_sha256'][:12]}...`, `c43_sha={g_end['c43_checkpoint_sha256'][:12]}...`",
        "",
        "## 一、Eager vs Lazy 逐局 0.0 等价性与提速实测",
        "",
        "| 套件 | 条件 | `J` (Eager / Lazy / 差值) | `Cmax` (Eager / Lazy / 差值) | `Post` | 壁钟耗时 (Eager → Lazy) | 加速比 | `completions()` 调用 (Eager → Lazy) | 调用降幅 |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for c in equiv_checks:
        lines.append(
            f"| `{c['suite']}` | `{c['condition']}` | "
            f"{c['j_eager']:.4f} / {c['j_lazy']:.4f} / **{c['abs_diff_j']:.1f}** | "
            f"{c['cmax_eager_h']:.2f}h / {c['cmax_lazy_h']:.2f}h / **{c['abs_diff_cmax_h']:.1f}** | "
            f"{c['post_eager']} / {c['post_lazy']} | "
            f"{c['wall_eager_s']:.2f}s → **{c['wall_lazy_s']:.2f}s** | **{c['speedup_x']:.2f}x** | "
            f"{c['calls_eager']} → **{c['calls_lazy']}** | **-{c['calls_drop_pct']:.1f}%** ({c['calls_reduction_x']:.1f}x) |"
        )

    lines.extend(
        [
            "",
            "## 二、No-Query 语义消融对比（同权重，原生 `query_feature_injection=False`）",
            "",
            "| 套件 / 规模 | Arm-T1 (With Query, Lazy) `J / Cmax / Post / s` | Arm-T1 (No-Query) `J / Cmax / Post / s` | 去掉符号查询后的 `J` 劣化 | `Cmax` 劣化 |",
            "|---|---|---|---|---|",
        ]
    )
    agg_l = summary["aggregates"]["lazy"]
    agg_n = summary["aggregates"]["no_query"]
    for key, label in (
        ("main_680", "`main_industrial` / 680"),
        ("main_283", "`main_industrial` / 283"),
        ("main_all", "**`main_industrial` / ALL**"),
        ("blind_2338", "`blind_extrapolation` / 2338"),
        ("blind_3182", "`blind_extrapolation` / 3182"),
        ("blind_all", "**`blind_extrapolation` / ALL**"),
    ):
        ml, mn = agg_l[key], agg_n[key]
        dj = mn["j"] - ml["j"]
        pct_j = 100.0 * dj / max(1e-9, ml["j"])
        dc = mn["cmax_h"] - ml["cmax_h"]
        lines.append(
            f"| {label} | {ml['j']:.4f} / {ml['cmax_h']:.2f}h / {ml['post']:.2f} / {ml['wall_s']:.2f}s | "
            f"{mn['j']:.4f} / {mn['cmax_h']:.2f}h / {mn['post']:.2f} / {mn['wall_s']:.2f}s | "
            f"+{dj:.4f} (**+{pct_j:.1f}%**) | +{dc:.2f}h |"
        )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"DONE -> {out_dir / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
