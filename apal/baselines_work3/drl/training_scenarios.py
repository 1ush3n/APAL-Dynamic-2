"""工作三外部 DRL 零泄露训练场景构造器（P0-1 修复）。

核心准则：
1. 严禁从 suites.yaml 的 main_industrial / blind_extrapolation 评测条件（含 panel.json 的 nominal / public_release）中采样训练；
2. 仅使用 680 与 283 开放训练基线图，结合 apal.utils.work3.disturbance_generator 生成随机多周期扰动；
3. 显式排除并断言与 panel.json 中全部锁定评测场景的事件 SHA-256 指纹与受扰工序组零重叠，绝不触碰 old_6 / mid_6 / 2338 / 3182。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from apal.baselines_work3.integrity_guard import sha256_file
from apal.baselines_work3.protocol import load_baselines_config, resolve_repo_path
from apal.utils.work3.disturbance_generator import (
    INTENSITY_SPECS,
    TIMING_OFFSETS,
    select_unstarted_candidates,
)
from apal.utils.work3.multi_aircraft_baseline import MultiAircraftBaseline

TRAINING_BASE_KEYS: tuple[tuple[str, str], ...] = (
    ("680", "680/nominal"),
    ("283", "283/nominal"),
)


def compute_scenario_sha256(
    baseline_sha256: str,
    scenario: dict[str, Any] | None,
) -> str:
    """对 (baseline_sha256, scenario) 计算规范化 SHA-256 指纹以实现严格零重叠校验。"""
    if scenario is None:
        raw = json.dumps(
            {"baseline_sha256": str(baseline_sha256), "nominal": True},
            sort_keys=True,
            ensure_ascii=True,
        )
    else:
        payload = {
            "baseline_sha256": str(baseline_sha256),
            "affected_task_keys": sorted(str(k) for k in scenario.get("affected_task_keys", ())),
            "tau": round(float(scenario.get("tau", 0.0)), 4),
            "recovery_time": round(float(scenario.get("recovery_time", 0.0)), 4),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _resolve_panel_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_file():
        return p
    rel = p.as_posix().split("APAL-Dynamic-2/")[-1]
    return resolve_repo_path(rel)


def collect_locked_eval_scenario_fingerprints() -> tuple[set[str], set[tuple[str, tuple[str, ...]]]]:
    """只读收集 panel.json 中全部锁定评测条件的场景指纹与受扰目标组键。"""
    cfg = load_baselines_config("suites")
    panel = json.loads(resolve_repo_path(cfg.panel_json_relpath).read_text(encoding="utf-8"))
    locked_fps: set[str] = set()
    locked_groups: set[tuple[str, tuple[str, ...]]] = set()

    for entry in panel.values():
        bpath = _resolve_panel_path(str(entry["baseline"]))
        bsha = str(entry.get("baseline_sha256") or sha256_file(bpath))
        scen = entry.get("scenario")
        locked_fps.add(compute_scenario_sha256(bsha, scen))
        if isinstance(scen, dict):
            keys = tuple(sorted(str(k) for k in scen.get("affected_task_keys", ())))
            locked_groups.add((bsha, keys))
    return locked_fps, locked_groups


def build_drl_training_specs(
    seed: int = 43,
    *,
    num_scenarios_per_base: int = 12,
) -> list[dict[str, Any]]:
    """基于 680 与 283 开放基线构造与全部锁定评测情景零重叠的 DRL 训练工况池。"""
    cfg = load_baselines_config("suites")
    panel = json.loads(resolve_repo_path(cfg.panel_json_relpath).read_text(encoding="utf-8"))
    worker_pool = resolve_repo_path(cfg.worker_pool_relpath)
    locked_fps, locked_groups = collect_locked_eval_scenario_fingerprints()

    timings = list(TIMING_OFFSETS.items())
    intensities = list(INTENSITY_SPECS.items())
    specs: list[dict[str, Any]] = []
    seen_train_fps: set[str] = set()

    for base_idx, (scale_label, panel_key) in enumerate(TRAINING_BASE_KEYS):
        base_entry = panel[panel_key]
        base_path = _resolve_panel_path(str(base_entry["baseline"]))
        raw_path = _resolve_panel_path(str(base_entry["raw"]))
        base_sha = str(base_entry.get("baseline_sha256") or sha256_file(base_path))
        slots = int(base_entry["slots"])

        baseline = MultiAircraftBaseline.load_from_json(base_path)
        h0 = float(baseline.h0)
        aircraft_ids = sorted({int(t.aircraft_id) for t in baseline.tasks.values()})
        station_ids = sorted({int(t.station_id) - 1 for t in baseline.tasks.values()})

        rng = random.Random(int(seed) * 1009 + base_idx * 97 + 17)
        created = 0
        attempts = 0
        while created < int(num_scenarios_per_base) and attempts < int(num_scenarios_per_base) * 20:
            attempts += 1
            st_id = rng.choice(station_ids)
            ac_id = rng.choice(aircraft_ids)
            st_tasks = [
                t
                for t in baseline.tasks.values()
                if int(t.aircraft_id) == ac_id and (int(t.station_id) - 1) == st_id
            ]
            if not st_tasks:
                continue
            st_tasks.sort(key=lambda t: (float(t.in_station_offset), int(t.task_id)))
            t_min = min(float(t.baseline_start) for t in st_tasks)
            t_max = max(float(t.baseline_start) for t in st_tasks)
            _, t_ratio = rng.choice(timings)
            # 确保训练扰动触发时刻严格位于 tau > 0，与 tau=0.0 的 public_release 形成明显分布区分
            tau = round(max(1.0, t_min + t_ratio * max(1.0, t_max - t_min)), 4)
            cands, inv = select_unstarted_candidates(st_tasks, tau)
            if inv is not None or not cands:
                continue

            _, i_spec = rng.choice(intensities)
            delta = round(float(i_spec["delta_ratio"]) * h0, 4)
            recovery_time = round(tau + max(0.5, delta), 4)
            k_hit = max(1, min(len(cands), math.ceil(float(i_spec["rho"]) * len(cands))))
            picked = rng.sample(cands, k_hit) if len(cands) > k_hit else list(cands)
            affected_keys = sorted(str(t.task_key) for t in picked)

            scen = {
                "scenario_id": f"DRL_TRAIN_{scale_label}_S{int(seed)}_{created:02d}",
                "tau": tau,
                "recovery_time": recovery_time,
                "affected_task_keys": affected_keys,
                "station_id": st_id,
                "aircraft_id": ac_id,
                "valid": True,
            }
            fp = compute_scenario_sha256(base_sha, scen)
            grp = (base_sha, tuple(affected_keys))
            if fp in locked_fps or grp in locked_groups or fp in seen_train_fps:
                continue

            seen_train_fps.add(fp)
            specs.append(
                {
                    "condition": f"{scale_label}/train_s{int(seed)}_{created:02d}",
                    "dataset_scale": scale_label,
                    "baseline": base_path,
                    "raw": raw_path,
                    "worker_pool": worker_pool,
                    "slots": slots,
                    "scenario": scen,
                    "size": int(base_entry["size"]),
                    "baseline_sha256": base_sha,
                    "scenario_sha256": fp,
                }
            )
            created += 1

    assert len(specs) > 0, "未生成任何有效 DRL 训练场景"
    train_fps = {str(s["scenario_sha256"]) for s in specs}
    assert not (train_fps & locked_fps), "DRL 训练场景指纹与锁定评测场景存在重叠！"
    return specs
