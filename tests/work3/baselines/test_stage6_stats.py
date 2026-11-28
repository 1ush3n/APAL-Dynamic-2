"""Stage 6 三层统计检验（严禁 n=5 出 Wilcoxon p）、IEEE 五区块表与双联帕累托图生成测试。"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

from apal.baselines_work3.internal_importer import import_c43_and_a1_from_archive
from apal.baselines_work3.stats_and_report import (
    CONDITIONS_ORDER,
    SEEDS_ORDER,
    build_publication_pack,
    exact_paired_wilcoxon,
    holm_bonferroni_adjust,
    summarize_paired_layer,
)


def test_stage6_holm_and_forbid_n5_wilcoxon() -> None:
    """验证 Holm-Bonferroni 数学单调性与 n=5 强制禁算 Wilcoxon 规则。"""
    raw = [0.001, 0.04, 0.03]
    adj = holm_bonferroni_adjust(raw)
    assert adj == pytest.approx([0.003, 0.06, 0.06])

    with pytest.raises(AssertionError, match="n=5"):
        exact_paired_wilcoxon([1.0, 2.0, 3.0, 4.0, 5.0], [1.1, 2.1, 3.1, 4.1, 5.1])


def test_stage6_three_layer_stats_and_latex_figure_generation(tmp_path: Path) -> None:
    """构造多算法全覆盖 CSV，验证 n=20 / n=10 精确统计、n=5 无 p 值、确定性脚注及图表产出。"""
    csv_path = tmp_path / "synthetic_eval.csv"
    algos: list[tuple[str, str, bool, float]] = [
        ("Multi-Only A1", "main_method", False, 10.0),
        ("C43-Frozen", "internal_ablation", False, 10.3),
        ("MWKR-LWR", "rule", True, 11.2),
        ("Rolling-CPSAT(iso_time)", "cpsat_online", True, 10.6),
        ("Offline-Oracle-CPSAT", "cpsat_offline_oracle", True, 9.8),
        ("DANIEL-APAL", "drl_from_scratch", False, 10.4),
    ]
    fields = [
        "algo_name",
        "algo_category",
        "deterministic_rule",
        "condition",
        "seed",
        "j_total",
        "cmax_hours",
        "total_postpones",
        "episode_wall_sec",
        "decision_wall_sec",
        "fallback_count",
        "peak_vram_mb",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for name, cat, is_det, base_j in algos:
            for c_idx, cond in enumerate(CONDITIONS_ORDER):
                seeds = (43,) if is_det else SEEDS_ORDER
                for s in seeds:
                    jitter = 0.0 if is_det else 0.02 * ((s - 45) + 0.3 * c_idx)
                    w.writerow(
                        {
                            "algo_name": name,
                            "algo_category": cat,
                            "deterministic_rule": str(is_det),
                            "condition": cond,
                            "seed": s,
                            "j_total": round(base_j + 0.5 * c_idx + jitter, 6),
                            "cmax_hours": round(200.0 + 10.0 * c_idx + base_j + jitter, 3),
                            "total_postpones": int(2 + c_idx),
                            "episode_wall_sec": 0.5 if cat == "rule" else 12.0,
                            "decision_wall_sec": 0.01,
                            "fallback_count": 0,
                            "peak_vram_mb": 120.0,
                        }
                    )

    pack = build_publication_pack(
        csv_paths=[csv_path],
        output_dir=tmp_path / "pub_out",
        reference_algo="Multi-Only A1",
        n_boot=200,
    )
    import json

    stats_doc: dict[str, Any] = json.loads(Path(pack["stats_json"]).read_text(encoding="utf-8"))
    st = stats_doc["stats"]
    assert st["friedman"]["computed"] is True
    assert "DANIEL-APAL" in st["layer_a_n20"]
    assert st["layer_a_n20"]["DANIEL-APAL"]["wilcoxon_p_holm"] is not None
    assert st["layer_b_n10"]["680"]["DANIEL-APAL"]["wilcoxon_p_holm"] is not None
    # 核心红线：n=5 绝不允许出现 Wilcoxon p 值
    for cond_stats in st["layer_c_n5"]["DANIEL-APAL"].values():
        assert cond_stats["wilcoxon_p"] is None
        assert "prohibited" in cond_stats["wilcoxon_note"]

    tex_content = Path(pack["tex_path"]).read_text(encoding="utf-8")
    assert "Deterministic dispatching rule" in tex_content
    assert "OFFLINE\\_ORACLE" in tex_content
    assert Path(pack["pdf_path"]).is_file() and Path(pack["pdf_path"]).stat().st_size > 1000
    assert Path(pack["png_path"]).is_file() and Path(pack["png_path"]).stat().st_size > 1000


def test_stage6_default_anchor_matches_internal_importer() -> None:
    """回归 P1-1：验证 summarize_paired_layer 默认 Multi-Only-A1 锚点及别名可直接对接归档导出。"""
    arch_rows = import_c43_and_a1_from_archive()
    assert len(arch_rows) > 0
    grouped: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for r in arch_rows:
        grouped.setdefault(str(r["algo_name"]), {})[(str(r["condition"]), int(r["seed"]))] = r

    st_default = summarize_paired_layer(grouped, n_boot=50)
    assert st_default["reference_algo"] == "Multi-Only-A1"
    assert "Frozen-C43" in st_default["layer_a_n20"]

    st_alias = summarize_paired_layer(grouped, reference_algo="Multi-Only A1", n_boot=50)
    assert st_alias["reference_algo"] == "Multi-Only-A1"
