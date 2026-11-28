"""工作三对比实验三层统计检验协议（n=20 / n=10 / n=5 禁用 Wilcoxon）、IEEE 五区块 LaTeX 表与 300 DPI 双联帕累托图生成模块。

强制统计纪律：
1. 层级 A (n=20 全体配对): Friedman 检验 + 双侧配对精确 Wilcoxon + Holm-Bonferroni 校正 + 10,000 次按条件分层 Bootstrap 95% CI；
2. 层级 B (n=10 机群规模分层 680/283): 双侧配对精确 Wilcoxon + Holm-Bonferroni 校正 + 分层 Bootstrap 95% CI + 胜/平/负计数；
3. 层级 C (n=5 单条件): 严禁计算或报告 Wilcoxon p 值（强制置 None），仅报告 mean±SD、median[IQR]、10k Bootstrap 95% CI 与胜/平/负；
4. 确定性规则基线在 5 种子间零方差，强制生成 LaTeX 脚注标注 `deterministic_rule=True`；
5. Offline Oracle CP-SAT 强制隔离标示 `[OFFLINE_ORACLE]`，不参与在线主排名。
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from apal.baselines_work3.protocol import get_repo_root, lock_all_seeds

CONDITIONS_ORDER: tuple[str, ...] = (
    "680/nominal",
    "680/public_release",
    "283/nominal",
    "283/public_release",
)
SEEDS_ORDER: tuple[int, ...] = (43, 44, 45, 46, 47)

BLOCK_LABELS: dict[str, str] = {
    "main_and_internal": "Block I: 主方法与内部因果消融（含工作三定型归档）",
    "rules": "Block II: 经典与复合确定性派工规则*",
    "cpsat": "Block III: 滚动与离线 CP-SAT 运筹基准",
    "metaheuristics": "Block IV: 元启发式与双阶段大邻域搜索",
    "drl_and_comparisons": "Block V: 外部图神经网络 DRL 与方法学强对标",
}


def category_to_block(category: str, algo_name: str = "") -> str:
    """将策略类别与名称映射至 IEEE 五区块表所属区块。"""
    cat = str(category).strip().lower()
    if cat in ("main_method", "internal_ablation"):
        return "main_and_internal"
    if cat == "rule":
        return "rules"
    if cat in ("cpsat_online", "cpsat_offline_oracle"):
        return "cpsat"
    if cat == "metaheuristic":
        return "metaheuristics"
    if "a1" in algo_name.lower() or cat == "main":
        return "main_and_internal"
    return "drl_and_comparisons"


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """精确 Holm-Bonferroni 逐步向下多重检验校正（返回按原顺序对齐的校正后 p 值）。"""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        cand = min(1.0, (m - rank) * max(0.0, min(1.0, p_val)))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def exact_paired_wilcoxon(x: Sequence[float], y: Sequence[float]) -> float:
    """对成对差值 d = x - y 计算精确双侧 Wilcoxon 符号秩检验 p 值（全零差返回 1.0）。"""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    assert a.size >= 6, f"禁止在样本数 n={a.size} <= 5 时调用 Wilcoxon 检验"
    diff = a - b
    if np.all(np.abs(diff) <= 1e-12):
        return 1.0
    nz = diff[np.abs(diff) > 1e-12]
    if nz.size == 0:
        return 1.0
    try:
        res = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox", method="exact")
    except Exception:
        res = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    return float(res.pvalue)


def stratified_paired_bootstrap_ci(
    diffs_by_stratum: Mapping[str, Sequence[float]],
    *,
    n_resamples: int = 10000,
    ci_level: float = 0.95,
    seed: int = 20261128,
) -> tuple[float, float, float]:
    """按条件/分层进行 10,000 次配对分层 Bootstrap，返回 (均值, CI下界, CI上界)。"""
    strata = [np.asarray(vals, dtype=np.float64) for vals in diffs_by_stratum.values() if len(vals) > 0]
    assert len(strata) > 0, "分层 Bootstrap 输入不能为空"
    all_vals = np.concatenate(strata)
    mean_val = float(np.mean(all_vals))

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_resamples), dtype=np.float64)
    total_n = int(all_vals.size)

    for b_idx in range(int(n_resamples)):
        acc = 0.0
        for arr in strata:
            idx = rng.integers(0, arr.size, size=arr.size)
            acc += float(np.sum(arr[idx]))
        boot_means[b_idx] = acc / float(total_n)

    alpha = 1.0 - float(ci_level)
    lo = float(np.quantile(boot_means, 0.5 * alpha))
    hi = float(np.quantile(boot_means, 1.0 - 0.5 * alpha))
    return mean_val, lo, hi


def _cliffs_delta_paired(diff: np.ndarray) -> float:
    """配对符号优势度（(wins - losses) / n，范围 [-1, 1]）。"""
    if diff.size == 0:
        return 0.0
    wins = int(np.sum(diff < -1e-9))  # 指标越小越好，algo - ref < 0 表示胜出
    losses = int(np.sum(diff > 1e-9))
    return float(wins - losses) / float(diff.size)


def summarize_single_condition_n5(
    algo_vals: Sequence[float],
    ref_vals: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261128,
) -> dict[str, Any]:
    """层级 C（n=5 单条件）：严格禁用 Wilcoxon p 值，仅给出描述统计与 10k Bootstrap CI。"""
    a = np.asarray(algo_vals, dtype=np.float64)
    r = np.asarray(ref_vals, dtype=np.float64)
    assert a.shape == r.shape and a.size > 0
    diff = a - r
    mean_d, ci_lo, ci_hi = stratified_paired_bootstrap_ci(
        {"single": diff}, n_resamples=n_boot, seed=seed
    )
    q25, q50, q75 = np.quantile(a, [0.25, 0.50, 0.75])
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "delta_mean": mean_d,
        "delta_ci95_lo": ci_lo,
        "delta_ci95_hi": ci_hi,
        "wins": int(np.sum(diff < -1e-9)),
        "ties": int(np.sum(np.abs(diff) <= 1e-9)),
        "losses": int(np.sum(diff > 1e-9)),
        "wilcoxon_p": None,
        "wilcoxon_note": "N/A (n=5 prohibited)",
    }


def _resolve_reference_algo(
    rows_by_algo: Mapping[str, Any],
    reference_algo: str,
) -> str:
    """兼容 Multi-Only-A1 与 Multi-Only A1 常见别名，确保与 internal_importer 输出无缝对齐。"""
    if reference_algo in rows_by_algo:
        return reference_algo
    aliases = {
        "Multi-Only-A1": "Multi-Only A1",
        "Multi-Only A1": "Multi-Only-A1",
    }
    alt = aliases.get(reference_algo)
    if alt and alt in rows_by_algo:
        return alt
    return reference_algo


def summarize_paired_layer(
    rows_by_algo: Mapping[str, dict[tuple[str, int], dict[str, Any]]],
    *,
    reference_algo: str = "Multi-Only-A1",
    n_boot: int = 10000,
    seed: int = 20261128,
) -> dict[str, Any]:
    """对已收集的多算法多条件多局结果执行完整三层统计检验。"""
    reference_algo = _resolve_reference_algo(rows_by_algo, reference_algo)
    assert reference_algo in rows_by_algo, f"缺少基准参照算法: {reference_algo}"
    ref_map = rows_by_algo[reference_algo]

    layer_a_20: dict[str, dict[str, Any]] = {}
    layer_b_10: dict[str, dict[str, dict[str, Any]]] = {"680": {}, "283": {}}
    layer_c_5: dict[str, dict[str, dict[str, Any]]] = {}

    raw_p_20: list[tuple[str, float]] = []
    raw_p_10: dict[str, list[tuple[str, float]]] = {"680": [], "283": []}

    # 构建完整 20 对矩阵以便跑 Friedman
    friedman_candidates: list[str] = []
    for algo_name, amap in rows_by_algo.items():
        if all((c, s) in amap for c in CONDITIONS_ORDER for s in SEEDS_ORDER):
            if str(next(iter(amap.values())).get("algo_category", "")) != "cpsat_offline_oracle":
                friedman_candidates.append(algo_name)

    friedman_res: dict[str, Any] = {"computed": False, "n_algos": len(friedman_candidates)}
    if len(friedman_candidates) >= 3:
        arrays = [
            [float(rows_by_algo[an][(c, s)]["j_total"]) for c in CONDITIONS_ORDER for s in SEEDS_ORDER]
            for an in friedman_candidates
        ]
        stat_f, p_f = stats.friedmanchisquare(*arrays)
        friedman_res = {
            "computed": True,
            "n_algos": len(friedman_candidates),
            "algos": friedman_candidates,
            "chi2": float(stat_f),
            "p_value": float(p_f),
        }

    for algo_name, amap in rows_by_algo.items():
        if algo_name == reference_algo:
            continue
        # 层级 A: n=20
        paired_keys_20 = [(c, s) for c in CONDITIONS_ORDER for s in SEEDS_ORDER if (c, s) in amap and (c, s) in ref_map]
        if len(paired_keys_20) == 20:
            x_20 = [float(amap[k]["j_total"]) for k in paired_keys_20]
            y_20 = [float(ref_map[k]["j_total"]) for k in paired_keys_20]
            diff_strata = {
                c: [float(amap[(c, s)]["j_total"]) - float(ref_map[(c, s)]["j_total"]) for s in SEEDS_ORDER]
                for c in CONDITIONS_ORDER
            }
            d_mean, ci_lo, ci_hi = stratified_paired_bootstrap_ci(diff_strata, n_resamples=n_boot, seed=seed)
            p_raw = exact_paired_wilcoxon(x_20, y_20)
            diff_arr = np.asarray(x_20) - np.asarray(y_20)
            is_oracle = str(amap[paired_keys_20[0]].get("algo_category", "")) == "cpsat_offline_oracle"
            if not is_oracle:
                raw_p_20.append((algo_name, p_raw))
            layer_a_20[algo_name] = {
                "n": 20,
                "j_mean": float(np.mean(x_20)),
                "j_sd": float(np.std(x_20, ddof=1)),
                "delta_j_mean": d_mean,
                "delta_ci95_lo": ci_lo,
                "delta_ci95_hi": ci_hi,
                "wins": int(np.sum(diff_arr < -1e-9)),
                "ties": int(np.sum(np.abs(diff_arr) <= 1e-9)),
                "losses": int(np.sum(diff_arr > 1e-9)),
                "effect_size_paired": _cliffs_delta_paired(diff_arr),
                "wilcoxon_p_raw": float(p_raw),
                "wilcoxon_p_holm": None,
                "offline_oracle": is_oracle,
            }

        # 层级 B: n=10 按机群规模 (680 vs 283)
        for scale in ("680", "283"):
            scale_conds = tuple(c for c in CONDITIONS_ORDER if c.startswith(f"{scale}/"))
            keys_10 = [(c, s) for c in scale_conds for s in SEEDS_ORDER if (c, s) in amap and (c, s) in ref_map]
            if len(keys_10) == 10:
                x_10 = [float(amap[k]["j_total"]) for k in keys_10]
                y_10 = [float(ref_map[k]["j_total"]) for k in keys_10]
                d_strata = {
                    c: [float(amap[(c, s)]["j_total"]) - float(ref_map[(c, s)]["j_total"]) for s in SEEDS_ORDER]
                    for c in scale_conds
                }
                d_mean, ci_lo, ci_hi = stratified_paired_bootstrap_ci(d_strata, n_resamples=n_boot, seed=seed)
                p_raw = exact_paired_wilcoxon(x_10, y_10)
                diff_arr = np.asarray(x_10) - np.asarray(y_10)
                is_oracle = str(amap[keys_10[0]].get("algo_category", "")) == "cpsat_offline_oracle"
                if not is_oracle:
                    raw_p_10[scale].append((algo_name, p_raw))
                layer_b_10[scale][algo_name] = {
                    "n": 10,
                    "j_mean": float(np.mean(x_10)),
                    "j_sd": float(np.std(x_10, ddof=1)),
                    "delta_j_mean": d_mean,
                    "delta_ci95_lo": ci_lo,
                    "delta_ci95_hi": ci_hi,
                    "wins": int(np.sum(diff_arr < -1e-9)),
                    "ties": int(np.sum(np.abs(diff_arr) <= 1e-9)),
                    "losses": int(np.sum(diff_arr > 1e-9)),
                    "effect_size_paired": _cliffs_delta_paired(diff_arr),
                    "wilcoxon_p_raw": float(p_raw),
                    "wilcoxon_p_holm": None,
                    "offline_oracle": is_oracle,
                }

        # 层级 C: n=5 单条件（绝对禁止 Wilcoxon p）
        c5_map: dict[str, dict[str, Any]] = {}
        for cond in CONDITIONS_ORDER:
            keys_5 = [(cond, s) for s in SEEDS_ORDER if (cond, s) in amap and (cond, s) in ref_map]
            if len(keys_5) == 5:
                x_5 = [float(amap[k]["j_total"]) for k in keys_5]
                y_5 = [float(ref_map[k]["j_total"]) for k in keys_5]
                c5_map[cond] = summarize_single_condition_n5(x_5, y_5, n_boot=n_boot, seed=seed)
        if c5_map:
            layer_c_5[algo_name] = c5_map

    # 仅对非 Oracle 在线算法应用 Holm-Bonferroni 校正
    if raw_p_20:
        adj_20 = holm_bonferroni_adjust([p for _, p in raw_p_20])
        for (aname, _), p_adj in zip(raw_p_20, adj_20):
            layer_a_20[aname]["wilcoxon_p_holm"] = float(p_adj)

    for scale in ("680", "283"):
        if raw_p_10[scale]:
            adj_10 = holm_bonferroni_adjust([p for _, p in raw_p_10[scale]])
            for (aname, _), p_adj in zip(raw_p_10[scale], adj_10):
                layer_b_10[scale][aname]["wilcoxon_p_holm"] = float(p_adj)

    return {
        "reference_algo": reference_algo,
        "friedman": friedman_res,
        "layer_a_n20": layer_a_20,
        "layer_b_n10": layer_b_10,
        "layer_c_n5": layer_c_5,
    }


def load_rows_from_csv_files(csv_paths: Sequence[Path]) -> dict[str, dict[tuple[str, int], dict[str, Any]]]:
    """从多个统一评测 CSV 加载并按 (algo_name -> (condition, seed)) 索引，同时展平确定性规则五次对照槽位。"""
    grouped: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for p in csv_paths:
        if not Path(p).is_file():
            continue
        with Path(p).open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                algo = str(row["algo_name"])
                cond = str(row["condition"])
                seed = int(row["seed"])
                rec = dict(row)
                for num_k in (
                    "j_total",
                    "cmax_hours",
                    "episode_wall_sec",
                    "decision_wall_sec",
                    "peak_vram_mb",
                ):
                    if rec.get(num_k) not in (None, ""):
                        rec[num_k] = float(rec[num_k])
                for int_k in ("total_postpones", "fallback_count"):
                    if rec.get(int_k) not in (None, ""):
                        rec[int_k] = int(float(rec[int_k]))
                rec["deterministic_rule"] = str(rec.get("deterministic_rule", "")).lower() in ("true", "1")
                grouped.setdefault(algo, {})[(cond, seed)] = rec

    # 为标记 deterministic_rule=True 且只存了 seed=43 的规则基线补全 43..47 镜像行，标注零方差
    for algo, amap in grouped.items():
        first_row = next(iter(amap.values()), None)
        if first_row and bool(first_row.get("deterministic_rule", False)):
            for cond in CONDITIONS_ORDER:
                base = amap.get((cond, 43))
                if base is not None:
                    for s in SEEDS_ORDER:
                        amap.setdefault((cond, s), dict(base, seed=s))
    return grouped


def aggregate_summary_rows(
    rows_by_algo: Mapping[str, dict[tuple[str, int], dict[str, Any]]],
    stats_bundle: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """生成用于论文总表和绘图的全算法汇总指标行。"""
    summary: list[dict[str, Any]] = []
    ref_name = str(stats_bundle.get("reference_algo", "Multi-Only-A1"))
    layer_a = stats_bundle.get("layer_a_n20", {})

    for algo_name, amap in rows_by_algo.items():
        rows = list(amap.values())
        if not rows:
            continue
        cat = str(rows[0].get("algo_category", "unknown"))
        is_det = bool(rows[0].get("deterministic_rule", False))
        block = category_to_block(cat, algo_name)

        j_vals = np.asarray([float(r["j_total"]) for r in rows], dtype=np.float64)
        h_vals = np.asarray([float(r["cmax_hours"]) for r in rows], dtype=np.float64)
        p_vals = np.asarray([float(r.get("total_postpones", 0)) for r in rows], dtype=np.float64)
        w_vals = np.asarray([float(r.get("episode_wall_sec", 0.0)) for r in rows], dtype=np.float64)

        la = layer_a.get(algo_name, {})
        summary.append(
            {
                "block": block,
                "algo_name": algo_name,
                "algo_category": cat,
                "deterministic_rule": is_det,
                "offline_oracle": cat == "cpsat_offline_oracle",
                "n_episodes": int(len(rows)),
                "j_mean": float(np.mean(j_vals)),
                "j_sd": 0.0 if is_det else (float(np.std(j_vals, ddof=1)) if j_vals.size > 1 else 0.0),
                "cmax_mean": float(np.mean(h_vals)),
                "postpone_mean": float(np.mean(p_vals)),
                "wall_sec_mean": float(np.mean(w_vals)),
                "delta_j_vs_ref": 0.0 if algo_name == ref_name else la.get("delta_j_mean"),
                "wilcoxon_p_holm_n20": None if algo_name == ref_name else la.get("wilcoxon_p_holm"),
                "wins_losses": f"{la.get('wins', '-')}/{la.get('losses', '-')}" if la else "REF",
            }
        )

    block_order = {
        "main_and_internal": 0,
        "rules": 1,
        "cpsat": 2,
        "metaheuristics": 3,
        "drl_and_comparisons": 4,
    }
    summary.sort(key=lambda r: (block_order.get(r["block"], 99), r["offline_oracle"], r["j_mean"], r["algo_name"]))
    return summary


def generate_ieee_latex_table(summary_rows: Sequence[Mapping[str, Any]], out_tex: Path) -> Path:
    """生成 IEEE TSMC/T-ASE/T-II 风格五区块 LaTeX 主对照表。"""
    out_tex = Path(out_tex)
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "% Auto-generated by apal.baselines_work3.stats_and_report",
        "\\begin{table*}[t]",
        "\\centering",
        "\\begin{threeparttable}",
        "\\caption{APAL-Dynamic-2 Multi-Aircraft Collaborative Scheduling: Comprehensive T1+T2 Benchmark Comparison}",
        "\\label{tab:work3_t1_t2_main_comparison}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Method & Category & $J_{\\text{all}}$ ($\\downarrow$) & $C_{\\max}$ (h) & Postpones & Wall (s) & Holm-$p$ ($n=20$) \\\\",
        "\\midrule",
    ]

    cur_block: str | None = None
    for row in summary_rows:
        blk = str(row["block"])
        if blk != cur_block:
            cur_block = blk
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\textbf{{{BLOCK_LABELS.get(blk, blk)}}}}} \\\\")
            lines.append("\\midrule")
        name_tex = str(row["algo_name"]).replace("_", "\\_")
        if row.get("offline_oracle"):
            name_tex = f"{name_tex} $^{{\\dagger}}$"
        elif row.get("deterministic_rule"):
            name_tex = f"{name_tex} $^{{*}}$"

        j_str = f"{row['j_mean']:.4f} $\\pm$ {row['j_sd']:.4f}"
        h_str = f"{row['cmax_mean']:.2f}"
        p_str = f"{row['postpone_mean']:.1f}"
        w_str = f"{row['wall_sec_mean']:.2f}"
        p_holm = row.get("wilcoxon_p_holm_n20")
        p_tex = "---" if p_holm is None else (f"{p_holm:.2e}" if p_holm < 0.001 else f"{p_holm:.4f}")
        cat_tex = str(row["algo_category"]).replace("_", "\\_")
        lines.append(f"{name_tex} & \\texttt{{{cat_tex}}} & {j_str} & {h_str} & {p_str} & {w_str} & {p_tex} \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\begin{tablenotes}[flushleft]",
            "\\small",
            "\\item[*] Deterministic dispatching rule: identical across seeds 43--47 ($\\text{SD}=0.0000$, zero intra-condition variance).",
            "\\item[\\dagger] \\textbf{[OFFLINE\\_ORACLE]} Full-horizon clairvoyant solver; isolated from online non-clairvoyant ranking.",
            "\\item Statistical protocol: Holm--Bonferroni adjusted two-sided exact paired Wilcoxon signed-rank tests at $n=20$ (single-condition $n=5$ strictly excludes $p$-values).",
            "\\end{tablenotes}",
            "\\end{threeparttable}",
            "\\end{table*}",
        ]
    )
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_tex


def generate_pareto_frontier_figure(
    summary_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    stem: str = "fig_pareto_frontier",
) -> tuple[Path, Path]:
    """绘制 300 DPI 双联帕累托前沿图（PDF + PNG）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "figure.dpi": 300,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)

    palette = {
        "main_and_internal": "#D62728",
        "rules": "#7F7F7F",
        "cpsat": "#1F77B4",
        "metaheuristics": "#2CA02C",
        "drl_and_comparisons": "#9467BD",
    }
    markers = {
        "main_and_internal": "*",
        "rules": "s",
        "cpsat": "^",
        "metaheuristics": "D",
        "drl_and_comparisons": "o",
    }

    oracle_rows = [r for r in summary_rows if r.get("offline_oracle")]
    online_rows = [r for r in summary_rows if not r.get("offline_oracle")]

    seen_labels: set[str] = set()
    for r in online_rows:
        blk = str(r["block"])
        x_t = np.log10(max(1e-3, float(r["wall_sec_mean"])))
        y_j = float(r["j_mean"])
        is_main = any(tag in str(r["algo_name"]) for tag in ("Multi-Only-A1", "Multi-Only A1"))
        lbl = blk if blk not in seen_labels else None
        if lbl:
            seen_labels.add(lbl)
        ax1.scatter(
            x_t,
            y_j,
            c=palette.get(blk, "#333333"),
            marker=markers.get(blk, "o"),
            s=140 if is_main else 52,
            edgecolors="black" if is_main else "none",
            zorder=5 if is_main else 3,
            label=lbl,
        )
        if is_main or blk in ("cpsat", "metaheuristics"):
            ax1.annotate(
                str(r["algo_name"]),
                (x_t, y_j),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=6.8,
            )

        ax2.scatter(
            float(r["postpone_mean"]),
            float(r["cmax_mean"]),
            c=palette.get(blk, "#333333"),
            marker=markers.get(blk, "o"),
            s=140 if is_main else 52,
            edgecolors="black" if is_main else "none",
            zorder=5 if is_main else 3,
        )
        if is_main or blk in ("cpsat",):
            ax2.annotate(
                str(r["algo_name"]),
                (float(r["postpone_mean"]), float(r["cmax_mean"])),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=6.8,
            )

    for orow in oracle_rows:
        ax1.axhline(
            float(orow["j_mean"]),
            linestyle="--",
            color="#1F77B4",
            alpha=0.65,
            label=f"Offline Oracle ({orow['j_mean']:.3f})",
        )
        ax2.axhline(
            float(orow["cmax_mean"]),
            linestyle="--",
            color="#1F77B4",
            alpha=0.65,
        )

    ax1.set_title("(a) Quality vs. Inference Speed Pareto Frontier")
    ax1.set_xlabel("Log10(Mean Episode Wall-Clock Sec)")
    ax1.set_ylabel("Mean Weighted Objective J (lower is better)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="best", frameon=True)

    ax2.set_title("(b) Makespan vs. Station Postpone Stability")
    ax2.set_xlabel("Mean Postponed Operations per Episode")
    ax2.set_ylabel("Mean Makespan C_max (hours)")
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def build_publication_pack(
    *,
    csv_paths: Sequence[Path],
    output_dir: Path,
    reference_algo: str = "Multi-Only-A1",
    n_boot: int = 10000,
) -> dict[str, Any]:
    """聚合所有阶段结果并产出统计 JSON、IEEE LaTeX 表与双联帕累托图。"""
    lock_all_seeds(20261128)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_algo = load_rows_from_csv_files(csv_paths)
    reference_algo = _resolve_reference_algo(rows_by_algo, reference_algo)
    if reference_algo not in rows_by_algo and rows_by_algo:
        reference_algo = next(iter(rows_by_algo.keys()))

    stats_bundle = summarize_paired_layer(
        rows_by_algo,
        reference_algo=reference_algo,
        n_boot=n_boot,
    )
    summary_rows = aggregate_summary_rows(rows_by_algo, stats_bundle)

    stats_json = out_dir / "stats_three_layer_summary.json"
    stats_json.write_text(
        json.dumps(
            {
                "stats": stats_bundle,
                "summary_rows": summary_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    tex_path = generate_ieee_latex_table(summary_rows, out_dir / "table_ieee_main_comparison.tex")
    pdf_path, png_path = generate_pareto_frontier_figure(summary_rows, out_dir)
    return {
        "n_algos": len(summary_rows),
        "reference_algo": reference_algo,
        "stats_json": str(stats_json),
        "tex_path": str(tex_path),
        "pdf_path": str(pdf_path),
        "png_path": str(png_path),
    }
