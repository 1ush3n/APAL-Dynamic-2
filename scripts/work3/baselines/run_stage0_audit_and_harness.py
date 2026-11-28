"""Stage 0 入口脚本：受保护指纹锁定、硬件环境审计与 C43 / Multi-Only A1 双基准 0.0 误差沙盒对账。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch

from apal.baselines_work3.harness import FrozenActorPolicyAdapter, Work3FairEvalHarness
from apal.baselines_work3.integrity_guard import IntegrityGuard, sha256_file
from apal.baselines_work3.protocol import (
    configure_rtx4060_runtime,
    get_repo_root,
    load_baselines_config,
    resolve_repo_path,
)
from apal.models.work3.actor_critic import ActorCriticWork3


def load_c43_actor(device: str = "cpu") -> ActorCriticWork3:
    """加载冻结 C43 骨干网络（仅只读评估）。"""
    cfg = load_baselines_config("suites")
    ckpt_path = resolve_repo_path(cfg.protected_assets.c43_checkpoint_relpath)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
    )
    actor.load_state_dict(payload["actor_critic_state"], strict=True)
    actor.to(device)
    actor.eval()
    return actor


def load_multi_only_a1_actor(seed: int = 43, device: str = "cpu") -> ActorCriticWork3:
    """从 oppcost_20261127_01 注册表加载正式锁定的 Multi-Only A1 检查点。"""
    cfg = load_baselines_config("suites")
    reg_path = resolve_repo_path(cfg.oppcost_registry_relpath)
    reg = json.loads(reg_path.read_text(encoding="utf-8"))["models"]
    matches = [
        m for m in reg
        if str(m["budget"]) == "main_lr3e3" and str(m["arm"]) == "arm_a1" and int(m["seed"]) == int(seed)
    ]
    assert len(matches) == 1, f"未唯一找到 Multi-Only A1 (seed={seed}) 权重"
    meta = matches[0]
    ckpt_path = resolve_repo_path(meta["path"])
    assert sha256_file(ckpt_path) == meta["sha"], f"Multi-Only A1 SHA 校验失败: {ckpt_path}"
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


def run_stage0(*, verify_only: bool = False, seed: int = 43) -> dict[str, Any]:
    """执行 Stage 0 审计、指纹锁盘、T3 双基准对账与独立冷复算。"""
    hw_info = configure_rtx4060_runtime()
    cfg = load_baselines_config("suites")
    out_dir = resolve_repo_path(cfg.output_root_relpath) / "stage0_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    guard = IntegrityGuard(get_repo_root())

    if verify_only:
        guard_status = guard.verify()
        harness = Work3FairEvalHarness(output_dir=out_dir, suite_name="main_industrial")
        cold_checks: list[dict[str, Any]] = []
        for tpath in sorted(harness.traces_dir.glob("*.json")):
            doc = json.loads(tpath.read_text(encoding="utf-8"))
            cold_checks.append(harness.cold_replay_trace(doc, abs_tol=float(cfg.reconcile_abs_tol)))
        summary = {"mode": "verify_only", "guard": guard_status, "cold_replays": cold_checks}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary

    # 1. 首次生成或校验受保护文件与 runs/ 历史指纹清单
    manifest_path = guard.default_manifest_path()
    if not manifest_path.is_file():
        guard.write_manifest(manifest_path)
    guard_status = guard.verify(manifest_path)

    # 2. T3 双基准沙盒回放对账（C43 与 Multi-Only A1 seed=43，纯 FP32）
    device = "cuda" if torch.cuda.is_available() else "cpu"
    harness = Work3FairEvalHarness(
        output_dir=out_dir,
        suite_name="main_industrial",
        max_decisions=int(cfg.max_decisions_per_episode),
        ledger_abs_tol=float(cfg.ledger_abs_tol),
    )

    c43_ref = json.loads(resolve_repo_path(cfg.c43_baselines_relpath).read_text(encoding="utf-8"))["scenarios"]
    a1_ref: dict[str, dict[str, Any]] = {}
    with resolve_repo_path(cfg.a1_panel_csv_relpath).open("r", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["arm"] == "arm_a1" and int(r["seed"]) == int(seed):
                a1_ref[str(r["scenario"])] = r

    c43_policy = FrozenActorPolicyAdapter(
        name="Frozen-C43", category="frozen_c43_adapter", actor=load_c43_actor(device), amp_dtype="fp32"
    )
    a1_policy = FrozenActorPolicyAdapter(
        name="Multi-Only-A1", category="main_method", actor=load_multi_only_a1_actor(seed, device), amp_dtype="fp32"
    )

    rows: list[dict[str, Any]] = []
    reconcile_report: list[dict[str, Any]] = []
    tol = float(cfg.reconcile_abs_tol)

    for cond in cfg.suites.main_industrial.conditions:
        cond_str = str(cond)
        row_c43, doc_c43 = harness.evaluate_episode(
            c43_policy, condition=cond_str, seed=seed, budget_tier="locked_4096_ppo"
        )
        harness.cold_replay_trace(doc_c43, abs_tol=tol)
        err_c43_j = abs(float(row_c43["j_total"]) - float(c43_ref[cond_str]["J"]))
        err_c43_h = abs(float(row_c43["cmax_hours"]) - float(c43_ref[cond_str]["hours"]))
        assert err_c43_j <= tol and err_c43_h <= tol, f"C43 对账失败 ({cond_str}): {err_c43_j}, {err_c43_h}"
        assert row_c43["trace_sha256"] == c43_ref[cond_str]["trace_sha256"], "C43 轨迹哈希不一致"
        rows.append(row_c43)
        reconcile_report.append(
            {"model": "Frozen-C43", "condition": cond_str, "err_J": err_c43_j, "err_hours": err_c43_h}
        )

        row_a1, doc_a1 = harness.evaluate_episode(
            a1_policy, condition=cond_str, seed=seed, budget_tier="500_steps_lr3e3"
        )
        harness.cold_replay_trace(doc_a1, abs_tol=tol)
        err_a1_j = abs(float(row_a1["j_total"]) - float(a1_ref[cond_str]["J"]))
        err_a1_h = abs(float(row_a1["cmax_hours"]) - float(a1_ref[cond_str]["hours"]))
        assert err_a1_j <= tol and err_a1_h <= tol, f"A1 对账失败 ({cond_str}): {err_a1_j}, {err_a1_h}"
        assert row_a1["trace_sha256"] == a1_ref[cond_str]["trace_sha256"], "A1 轨迹哈希不一致"
        rows.append(row_a1)
        reconcile_report.append(
            {"model": "Multi-Only-A1", "condition": cond_str, "err_J": err_a1_j, "err_hours": err_a1_h}
        )

    Work3FairEvalHarness.write_results_csv(out_dir / "t3_reconciliation_results.csv", rows)
    audit_payload = {
        "hardware": hw_info,
        "guard": guard_status,
        "reconcile_seed": seed,
        "max_abs_err_J": max(r["err_J"] for r in reconcile_report),
        "max_abs_err_hours": max(r["err_hours"] for r in reconcile_report),
        "reconcile_details": reconcile_report,
    }
    (out_dir / "stage0_audit_report.json").write_text(
        json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit_payload, ensure_ascii=False, indent=2))
    return audit_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="工作三 Stage 0 审计与双基准 0.0 误差对账")
    parser.add_argument("--verify-only", action="store_true", help="仅执行指纹校验与独立轨迹冷复算")
    parser.add_argument("--seed", type=int, default=43, help="对账随机种子")
    args = parser.parse_args()
    run_stage0(verify_only=bool(args.verify_only), seed=int(args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
