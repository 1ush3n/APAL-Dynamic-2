"""Stage 5 方法学强对标测试（C43-Lookahead、PO-COP-BT、Standard-DPO、HAD-DRL）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from apal.baselines_work3.harness import Work3FairEvalHarness
from apal.baselines_work3.method_comparisons import (
    C43LookaheadPolicy,
    HADDRLPolicyWrapper,
    evaluate_native_worker_head_on_counterfactuals,
    load_c43_frozen_actor,
    train_dpo_head,
    train_had_drl_two_stage,
    train_po_cop_bt_head,
)


def test_stage5_c43_lookahead_and_budget_fallback(
    eval_harness: Work3FairEvalHarness,
) -> None:
    """验证 C43-Lookahead 正常有限前瞻与预算归零时强制 fallback 机制。"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c43_actor = load_c43_frozen_actor(device=dev)
    la = C43LookaheadPolicy(
        actor=c43_actor,
        tier="iso_time",
        top_k=2,
        rollout_horizon_steps=2,
        budget_sec_override=15.0,
    )
    row, trace = eval_harness.evaluate_episode(la, condition="680/nominal", seed=43, save_trace=True)
    assert row["feasible"] is True
    assert eval_harness.cold_replay_trace(trace)["err_J"] <= 1e-6
    # 回归 P0-3：不确定性门控下高置信步应跳过前瞻，仅不确定步触发前瞻
    assert la.high_confidence_skips > 0
    assert la.lookahead_triggers > 0

    # 强制预算为 0s，验证必然触发 fallback 回到 C43 原生决策
    la_zero = C43LookaheadPolicy(
        actor=c43_actor,
        tier="iso_time",
        top_k=2,
        rollout_horizon_steps=2,
        budget_sec_override=0.0,
    )
    row_fb, _ = eval_harness.evaluate_episode(
        la_zero, condition="680/nominal", seed=43, time_budget_sec=0.0, save_trace=False
    )
    assert row_fb["fallback_count"] > 0


def test_stage5_po_cop_bt_and_dpo_freeze_backbone_and_had_drl(
    tmp_path: Path,
    eval_harness: Work3FairEvalHarness,
    c43_actor_cpu: Any,
) -> None:
    """验证 PO-COP-BT 与 DPO 严格仅更新 10,400 参数原生选人头（骨干权重 0 变化），且 HAD-DRL 闭环可行。"""
    bt_res = train_po_cop_bt_head(output_dir=tmp_path / "bt", seed=43, lr=3e-3, steps=3, beta=1.0)
    dpo_res = train_dpo_head(output_dir=tmp_path / "dpo", seed=43, lr=3e-3, steps=3, beta=0.5)

    head_keys = ("worker_score_fc.", "worker_graph_score.", "query_worker_score.")
    c43_sd = c43_actor_cpu.state_dict()

    for res in (bt_res, dpo_res):
        mod = res["model"]
        trainable = [n for n, p in mod.named_parameters() if p.requires_grad]
        assert sum(p.numel() for n, p in mod.named_parameters() if p.requires_grad) == 10400
        assert all(any(n.startswith(hk) for hk in head_keys) for n in trainable)

        mod_sd = mod.state_dict()
        for k, ref_tensor in c43_sd.items():
            if not any(k.startswith(hk) for hk in head_keys):
                assert torch.equal(mod_sd[k].cpu(), ref_tensor.cpu()), f"骨干参数 {k} 发生非预期改动！"

    cf = evaluate_native_worker_head_on_counterfactuals(bt_res["model"])
    assert "old_train_pair_acc" in cf and "mid_train_pair_acc" in cf
    # 回归 P1-2：确认封存 old_6 与 mid_6 只读评测指标齐全
    for key in ("old6_pair_acc", "mid6_early_acc", "mid6_shared_acc", "mid6_third_acc"):
        assert key in cf, f"缺少封存留出评测字段: {key}"

    # 回归 P1-2 & P1-3：验证 Stage 5 CLI 的 --lr 与 --seeds 参数单步闭环可执行
    from scripts.work3.baselines.run_stage5_method_comparisons import main as stage5_main
    rc5 = stage5_main(
        [
            "--method",
            "po_cop_bt",
            "--seeds",
            "43",
            "--lr",
            "0.003",
            "--output-dir",
            str(tmp_path / "stage5_cli"),
            "--verify-only",
        ]
    )
    assert rc5 == 0

    had_res = train_had_drl_two_stage(
        output_dir=tmp_path / "had",
        seed=43,
        phase="phase_a",
        max_env_steps_override=12,
        rollout_steps_override=6,
        micro_batch_size_override=4,
    )
    had_pol = HADDRLPolicyWrapper(
        model=had_res["model"],
        device=next(had_res["model"].parameters()).device,
        deterministic=True,
    )
    h_row, h_trace = eval_harness.evaluate_episode(had_pol, condition="680/nominal", seed=43, save_trace=True)
    assert h_row["feasible"] is True
    assert eval_harness.cold_replay_trace(h_trace)["err_J"] <= 1e-6
