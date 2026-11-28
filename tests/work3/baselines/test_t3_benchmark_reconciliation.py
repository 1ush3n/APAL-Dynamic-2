"""T3 官方基线账本与冷复算 0.0 误差对账测试（校验冻结 C43 与 Multi-Only A1）。"""
from __future__ import annotations

import csv
import json
from typing import Any

import torch

from apal.baselines_work3.harness import FrozenActorPolicyAdapter, Work3FairEvalHarness
from apal.baselines_work3.integrity_guard import sha256_file
from apal.baselines_work3.protocol import load_baselines_config, resolve_repo_path
from apal.models.work3.actor_critic import ActorCriticWork3


def _load_multi_only_a1_actor(seed: int = 43, device: str = "cpu") -> ActorCriticWork3:
    cfg = load_baselines_config("suites")
    reg = json.loads(resolve_repo_path(cfg.oppcost_registry_relpath).read_text(encoding="utf-8"))["models"]
    matches = [
        m
        for m in reg
        if str(m["budget"]) == "main_lr3e3" and str(m["arm"]) == "arm_a1" and int(m["seed"]) == int(seed)
    ]
    assert len(matches) == 1
    ckpt_path = resolve_repo_path(matches[0]["path"])
    assert sha256_file(ckpt_path) == matches[0]["sha"]
    actor = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    actor.load_state_dict(state, strict=True)
    actor.to(device)
    actor.eval()
    return actor


def test_t3_frozen_c43_and_a1_reconcile_official_panel(
    eval_harness: Work3FairEvalHarness,
    c43_actor_cpu: Any,
) -> None:
    """在 680/public_release 上验证冻结 C43 与 Multi-Only A1(seed=43) 对官方记录误差 <= 1e-6 且冷复算一致。"""
    cfg = load_baselines_config("suites")
    c43_json = json.loads(resolve_repo_path(cfg.c43_baselines_relpath).read_text(encoding="utf-8"))
    ref_c43 = c43_json["scenarios"]["680/public_release"]

    c43_pol = FrozenActorPolicyAdapter(
        name="C43-Frozen",
        category="internal_ablation",
        actor=c43_actor_cpu,
        deterministic=True,
        amp_dtype="fp32",
    )
    row_c43, trace_c43 = eval_harness.evaluate_episode(
        c43_pol, condition="680/public_release", seed=43, save_trace=True
    )
    assert abs(float(row_c43["j_total"]) - float(ref_c43["J"])) <= 1e-6
    assert abs(float(row_c43["cmax_hours"]) - float(ref_c43["hours"])) <= 1e-6
    replay_c43 = eval_harness.cold_replay_trace(trace_c43)
    assert replay_c43["err_J"] <= 1e-6 and replay_c43["err_postpones"] == 0

    # 验证 Multi-Only A1 (seed=43)
    a1_csv = resolve_repo_path(cfg.a1_panel_csv_relpath)
    ref_a1 = None
    with a1_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("arm") == "arm_a1" and int(r["seed"]) == 43 and r["scenario"] == "680/public_release":
                ref_a1 = r
                break
    assert ref_a1 is not None

    a1_actor = _load_multi_only_a1_actor(seed=43, device="cpu")
    a1_pol = FrozenActorPolicyAdapter(
        name="Multi-Only A1",
        category="main_method",
        actor=a1_actor,
        deterministic=True,
        amp_dtype="fp32",
    )
    row_a1, trace_a1 = eval_harness.evaluate_episode(
        a1_pol, condition="680/public_release", seed=43, save_trace=True
    )
    assert abs(float(row_a1["j_total"]) - float(ref_a1["J"])) <= 1e-6
    assert abs(float(row_a1["cmax_hours"]) - float(ref_a1["hours"])) <= 1e-6
    replay_a1 = eval_harness.cold_replay_trace(trace_a1)
    assert replay_a1["err_J"] <= 1e-6 and replay_a1["err_postpones"] == 0
