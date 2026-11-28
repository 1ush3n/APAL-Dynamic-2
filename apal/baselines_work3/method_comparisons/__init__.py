"""工作三方法学强对标模块（Stage 5）：C43-Lookahead、PO-COP-BT、Standard-DPO 与 HAD-DRL。"""
from __future__ import annotations

from apal.baselines_work3.method_comparisons.c43_lookahead import C43LookaheadPolicy
from apal.baselines_work3.method_comparisons.had_drl import (
    HADDRLModel,
    HADDRLPolicyWrapper,
    train_had_drl_two_stage,
)
from apal.baselines_work3.method_comparisons.preference_heads import (
    evaluate_native_worker_head_on_counterfactuals,
    load_c43_frozen_actor,
    train_dpo_head,
    train_po_cop_bt_head,
)

__all__ = [
    "C43LookaheadPolicy",
    "HADDRLModel",
    "HADDRLPolicyWrapper",
    "train_had_drl_two_stage",
    "load_c43_frozen_actor",
    "train_po_cop_bt_head",
    "train_dpo_head",
    "evaluate_native_worker_head_on_counterfactuals",
]
