"""工作三外部基线统一策略协议、官方权重、种子锁定与 Windows RTX 4060 显存护栏。"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from apal.utils.work3.objective_evaluator import ObjectiveWeights

if TYPE_CHECKING:
    from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy

# 锁定官方工业终验目标权重（显式包含 w_makespan=1.0）
WORK3_OFFICIAL_WEIGHTS = ObjectiveWeights(
    w_h=1.0,
    w_t=0.2,
    w_w=0.05,
    w_p=1.0,
    lambda_1=0.1,
    lambda_2=0.2,
    normalize_by_n=True,
    w_revision_time=None,
    w_revision_team=None,
    w_makespan=1.0,
)

PolicyCategory = Literal[
    "rule",
    "cpsat_online",
    "cpsat_offline_oracle",
    "metaheuristic",
    "drl_from_scratch",
    "frozen_c43_adapter",
    "internal_ablation",
    "main_method",
]


def get_repo_root() -> Path:
    """基于 pathlib 自动定位仓库根目录（跨 Windows/Linux 兼容）。"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "apal").is_dir():
            return parent
    return here.parents[2]


def resolve_repo_path(rel_or_abs: str | Path) -> Path:
    """将配置中的 POSIX 相对路径安全转换为当前操作系统的 Path。"""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    parts = [part for part in str(rel_or_abs).replace("\\", "/").split("/") if part and part != "."]
    return get_repo_root().joinpath(*parts)


def load_baselines_config(name: str) -> DictConfig:
    """从 conf/work3/baselines/<name>.yaml 读取外置 YAML 配置。"""
    cfg_path = get_repo_root() / "conf" / "work3" / "baselines" / f"{name}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"未找到基线配置文件: {cfg_path}")
    loaded = OmegaConf.load(cfg_path)
    assert isinstance(loaded, DictConfig)
    return loaded


def lock_all_seeds(seed: int, *, deterministic_torch: bool = True) -> None:
    """在应用入口全局锁定 random / numpy / torch / CUDA 随机种子与确定性算法。"""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def configure_rtx4060_runtime(*, vram_fraction: float = 0.85) -> dict[str, Any]:
    """配置 Windows RTX 4060 (8 GB) 显存优化护栏，严禁使用 expandable_segments:True。"""
    alloc_conf = "max_split_size_mb:128,garbage_collection_threshold:0.75"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction), device=0)
    return {
        "cuda_available": cuda_available,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if cuda_available else False,
        "pytorch_cuda_alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
        "vram_fraction": float(vram_fraction),
    }


@dataclass(frozen=True)
class PolicyDecisionMeta:
    """单步决策诊断元数据（用于统计回退、CP-SAT 热启动改进与求解状态）。"""

    decision_wall_sec: float = 0.0
    fallback_triggered: bool = False
    solver_status: str = ""
    improved_over_hint: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Work3BaselinePolicy(Protocol):
    """工作三所有对比算法统一的极简策略协议。"""

    name: str
    category: PolicyCategory
    deterministic_rule: bool

    def reset_episode(
        self,
        proxy: "VisibleOnlyEnvProxy",
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        """每局开始时重置内部状态与局部 RNG，禁止持有裸 env 引用。"""
        ...

    def select_action(
        self,
        proxy: "VisibleOnlyEnvProxy",
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        """仅依据可见代理返回合法 Work3 动作字典与单步诊断元数据。"""
        ...
