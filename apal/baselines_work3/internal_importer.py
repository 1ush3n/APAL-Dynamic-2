"""只读导入工作三已锁定主方法 (Multi-Only A1)、冻结 C43 与全套内部因果消融历史归档。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from apal.baselines_work3.protocol import load_baselines_config, resolve_repo_path


def import_c43_and_a1_from_archive() -> list[dict[str, Any]]:
    """从权威归档只读提取冻结 C43 与 Multi-Only A1 20 对工业面板基准行。"""
    cfg = load_baselines_config("suites")
    c43_path = resolve_repo_path(cfg.c43_baselines_relpath)
    a1_path = resolve_repo_path(cfg.a1_panel_csv_relpath)

    rows: list[dict[str, Any]] = []
    if c43_path.is_file():
        c43_data = json.loads(c43_path.read_text(encoding="utf-8")).get("scenarios", {})
        for cond, entry in c43_data.items():
            for seed in cfg.seeds:
                rows.append(
                    {
                        "suite": "main_industrial",
                        "algo_name": "Frozen-C43",
                        "algo_category": "frozen_c43_adapter",
                        "budget_tier": "locked_4096_ppo",
                        "seed": int(seed),
                        "condition": str(cond),
                        "dataset_scale": str(cond).split("/")[0],
                        "total_tasks": int(entry["total_tasks"]),
                        "completed_tasks": int(entry["total_tasks"]),
                        "completed": True,
                        "feasible": True,
                        "ledger_closed": True,
                        "j_total": float(entry["J"]),
                        "cmax_hours": float(entry["hours"]),
                        "total_postpones": int(entry["post_moves"]),
                        "num_decisions": int(entry["decisions"]),
                        "episode_wall_sec": float(entry["c43_fresh_seconds"]),
                        "decision_wall_sec": float(entry["c43_fresh_seconds"]),
                        "fallback_count": 0,
                        "peak_vram_mb": 0.0,
                        "trace_sha256": str(entry["trace_sha256"]),
                        "delta_J_vs_c43": 0.0,
                        "delta_hours_vs_c43": 0.0,
                    }
                )

    if a1_path.is_file():
        with a1_path.open("r", encoding="utf-8", newline="") as handle:
            for r in csv.DictReader(handle):
                arm = str(r["arm"])
                if arm not in ("arm_a1", "arm_b1_native"):
                    continue
                is_main = arm == "arm_a1"
                rows.append(
                    {
                        "suite": "main_industrial",
                        "algo_name": "Multi-Only-A1" if is_main else "B1-Native(+10D-OppCost)",
                        "algo_category": "main_method" if is_main else "internal_ablation",
                        "budget_tier": "500_steps_lr3e3",
                        "seed": int(r["seed"]),
                        "condition": str(r["scenario"]),
                        "dataset_scale": str(r["scenario"]).split("/")[0],
                        "total_tasks": int(r["total_tasks"]),
                        "completed_tasks": int(r["completed_tasks"]),
                        "completed": str(r["completed"]).lower() == "true",
                        "feasible": str(r["feasible"]).lower() == "true",
                        "ledger_closed": str(r["ledger_closed"]).lower() == "true",
                        "j_total": float(r["J"]),
                        "j_takt": float(r["j_takt"]),
                        "d_time": float(r["d_time"]),
                        "d_team": float(r["d_team"]),
                        "j_postpone": float(r["j_postpone"]),
                        "j_revision": float(r["j_revision"]),
                        "j_makespan": float(r["makespan"]),
                        "cmax_hours": float(r["hours"]),
                        "c_task_hours": float(r["C_task"]),
                        "total_postpones": int(r["post_moves"]),
                        "num_decisions": int(r["decisions"]),
                        "episode_wall_sec": float(r["eval_seconds"]),
                        "decision_wall_sec": float(r["eval_seconds"]),
                        "fallback_count": 0,
                        "peak_vram_mb": 0.0,
                        "trace_sha256": str(r["trace_sha256"]),
                        "delta_J_vs_c43": float(r["delta_J"]),
                        "delta_hours_vs_c43": float(r["delta_hours"]),
                        "delta_J_vs_a1": 0.0 if is_main else None,
                        "delta_hours_vs_a1": 0.0 if is_main else None,
                    }
                )
    return rows


def import_unified_sprint_ablations() -> list[dict[str, Any]]:
    """只读导入 unified_sprint 与 joint_crew 历史归档中的内部消融分组（Single-Only B-512, P1/P2, U1-U3）。"""
    rows: list[dict[str, Any]] = []
    sprint_csv = resolve_repo_path(
        "runs/work3_unified_sprint/unified_sprint_20261127_01/sprint_industrial_panel.csv"
    )
    if not sprint_csv.is_file():
        return rows

    label_map = {
        "Single-Only B-512": ("Single-Only-B512", "internal_ablation"),
        "Arm P1 (PCGrad λ_s=0.05)": ("Arm-P1(PCGrad)", "internal_ablation"),
        "Arm P2 (零初残差 λ_s=0.05)": ("Arm-P2(ZeroRes)", "internal_ablation"),
        "Arm U1 (低λ_s=0.005 联合残差)": ("Arm-U1(Joint-0.005)", "internal_ablation"),
        "Arm U2 (极低λ_s=0.002 联合残差)": ("Arm-U2(Joint-0.002)", "internal_ablation"),
        "Arm U3 (两阶段A1锁定+统一残差)": ("Arm-U3(TwoStageRes)", "internal_ablation"),
    }
    with sprint_csv.open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            raw_name = str(r.get("model", ""))
            if raw_name not in label_map:
                continue
            algo_name, cat = label_map[raw_name]
            sc = str(r.get("scenario", ""))
            rows.append(
                {
                    "suite": "main_industrial",
                    "algo_name": algo_name,
                    "algo_category": cat,
                    "budget_tier": "archive_readonly",
                    "seed": int(r["seed"]),
                    "condition": sc,
                    "dataset_scale": sc.split("/")[0],
                    "total_tasks": int(float(r.get("total_tasks", 0))),
                    "completed_tasks": int(float(r.get("completed_tasks", 0))),
                    "completed": str(r.get("completed", "True")).lower() == "true",
                    "feasible": str(r.get("feasible", "True")).lower() == "true",
                    "ledger_closed": str(r.get("ledger_closed", "True")).lower() == "true",
                    "j_total": float(r["J"]),
                    "cmax_hours": float(r["hours"]),
                    "total_postpones": int(float(r.get("post_moves", 0))),
                    "num_decisions": int(float(r.get("decisions", 0))),
                    "episode_wall_sec": float(r.get("eval_seconds", 0.0)),
                    "decision_wall_sec": float(r.get("eval_seconds", 0.0)),
                    "fallback_count": 0,
                    "peak_vram_mb": 0.0,
                    "delta_J_vs_c43": float(r["delta_J"]),
                    "delta_hours_vs_c43": float(r["delta_hours"]),
                }
            )
    return rows


def collect_all_internal_readonly() -> list[dict[str, Any]]:
    """汇总全部内部主方法与只读消融组。"""
    return import_c43_and_a1_from_archive() + import_unified_sprint_ablations()
