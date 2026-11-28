"""工作三统一外部对比算法与可证伪评测沙盒包。"""
from __future__ import annotations

from apal.baselines_work3.protocol import (
    WORK3_OFFICIAL_WEIGHTS,
    PolicyCategory,
    PolicyDecisionMeta,
    Work3BaselinePolicy,
    configure_rtx4060_runtime,
    load_baselines_config,
    lock_all_seeds,
    resolve_repo_path,
)

__all__ = [
    "WORK3_OFFICIAL_WEIGHTS",
    "PolicyCategory",
    "PolicyDecisionMeta",
    "Work3BaselinePolicy",
    "configure_rtx4060_runtime",
    "load_baselines_config",
    "lock_all_seeds",
    "resolve_repo_path",
]
