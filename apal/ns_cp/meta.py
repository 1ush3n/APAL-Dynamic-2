"""NS-CP Layer 0/1：完全领域无关的元抽象数据结构、插件协议与统一调度门面。"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True, slots=True)
class FrontierProjection:
    """单道待排任务在当前状态下的可行前沿投影（领域无关只读值对象）。"""

    task_key: str
    feasible_branch_mask: tuple[bool, bool]
    feasible_resource_mask: tuple[bool, ...]
    feasible_resource_ids: tuple[int, ...]
    earliest_start: float | None
    earliest_end: float | None
    best_team: tuple[int, ...]
    raw_table: Any

    def __post_init__(self) -> None:
        if len(self.feasible_branch_mask) != 2:
            raise ValueError(f"feasible_branch_mask 长度必须为 2，实际为 {len(self.feasible_branch_mask)}")
        if self.earliest_start is not None and not math.isfinite(float(self.earliest_start)):
            raise ValueError(f"earliest_start 必须为有限值: {self.earliest_start}")
        if self.earliest_end is not None and not math.isfinite(float(self.earliest_end)):
            raise ValueError(f"earliest_end 必须为有限值: {self.earliest_end}")
        if (
            self.earliest_start is not None
            and self.earliest_end is not None
            and float(self.earliest_end) < float(self.earliest_start) - 1e-9
        ):
            raise ValueError(
                f"earliest_end ({self.earliest_end}) 不得早于 earliest_start ({self.earliest_start})"
            )


@dataclass(frozen=True, slots=True)
class PhysicalTension:
    """3 维严格无量纲化的通用调度物理张力。

    - slack_delta: 归一化最早完工偏移（相对参考完工时刻，除以站位平均工时）；
    - resource_contention: 候选任务对稀缺资源的争用密度，严格有界于 [0, 1]；
    - violation_margin: 距硬约束违约/被迫后移/节拍超期的归一化安全余量（<=0 表示逼近或已违约）。
    """

    slack_delta: float
    resource_contention: float
    violation_margin: float

    def __post_init__(self) -> None:
        for name, val in (
            ("slack_delta", self.slack_delta),
            ("resource_contention", self.resource_contention),
            ("violation_margin", self.violation_margin),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"PhysicalTension.{name} 必须为有限数值，实际为 {val}")
        if not (0.0 <= float(self.resource_contention) <= 1.0):
            raise ValueError(
                f"PhysicalTension.resource_contention 必须落在 [0, 1]，实际为 {self.resource_contention}"
            )


@dataclass(frozen=True, slots=True)
class ConflictSubgraph:
    """局部主动冲突子图：界定可重排未开工子问题与外部冻结边界接口。"""

    seed_task_key: str
    subproblem_task_keys: tuple[str, ...]
    frozen_wip_intervals: tuple[tuple[int, float, float, str], ...]
    cross_boundary_successors: tuple[tuple[str, str], ...]
    tail_lengths: Mapping[str, float]
    window_start: float
    window_end: float

    def __post_init__(self) -> None:
        keys = tuple(str(k) for k in self.subproblem_task_keys)
        if len(keys) != len(set(keys)):
            raise ValueError("subproblem_task_keys 存在重复工序键")
        if keys and self.seed_task_key not in keys:
            raise ValueError(f"seed_task_key ({self.seed_task_key}) 必须包含在 subproblem_task_keys 中")
        if not math.isfinite(float(self.window_start)) or not math.isfinite(float(self.window_end)):
            raise ValueError("ConflictSubgraph 时间窗起止必须为有限数值")
        if float(self.window_end) < float(self.window_start) - 1e-9:
            raise ValueError("ConflictSubgraph window_end 不得早于 window_start")
        for wid, s, e, tk in self.frozen_wip_intervals:
            if not math.isfinite(float(s)) or not math.isfinite(float(e)) or float(e) < float(s) - 1e-9:
                raise ValueError(f"非法冻结区间: {(wid, s, e, tk)}")
        clean_tails: dict[str, float] = {}
        for k, v in self.tail_lengths.items():
            fv = float(v)
            if not math.isfinite(fv) or fv < -1e-9:
                raise ValueError(f"tail_lengths[{k!r}] 必须为有限非负数，实际为 {v}")
            clean_tails[str(k)] = max(0.0, fv)
        if set(clean_tails.keys()) != set(keys):
            raise ValueError("tail_lengths 的键集必须与 subproblem_task_keys 严格一致")
        object.__setattr__(self, "subproblem_task_keys", keys)
        object.__setattr__(self, "tail_lengths", MappingProxyType(clean_tails))


class ConstraintDomainPlugin(ABC):
    """Layer 0 领域约束插件抽象基类：所有领域专有物理规则必须封装在子类中。"""

    @abstractmethod
    def project_frontier(
        self,
        state: Any,
        task_key: str,
        *,
        lazy: bool = True,
        cached_table: Any | None = None,
    ) -> FrontierProjection:
        """计算单道任务在当前状态下的可行前沿投影。"""

    @abstractmethod
    def compute_physical_tension(
        self,
        state: Any,
        task_key: str,
    ) -> PhysicalTension:
        """导出单道任务的 3 维无量纲物理张力。"""

    @abstractmethod
    def extract_conflict_subgraph(
        self,
        state: Any,
        seed_task_key: str,
        *,
        k_min: int = 8,
        k_max: int = 20,
    ) -> ConflictSubgraph:
        """从种子任务出发提取规模受控的局部主动冲突子图。"""


class NSCPInterface:
    """Layer 1 统一调度门面：对外严格只暴露 3 个领域无关元接口。"""

    __slots__ = ("_plugin",)

    def __init__(self, plugin: ConstraintDomainPlugin) -> None:
        if not isinstance(plugin, ConstraintDomainPlugin):
            raise TypeError("plugin 必须继承自 ConstraintDomainPlugin")
        self._plugin = plugin

    def project_frontier(
        self,
        state: Any,
        task_key: str,
        *,
        lazy: bool = True,
        cached_table: Any | None = None,
    ) -> FrontierProjection:
        return self._plugin.project_frontier(
            state, task_key, lazy=lazy, cached_table=cached_table
        )

    def compute_physical_tension(
        self,
        state: Any,
        task_key: str,
    ) -> PhysicalTension:
        return self._plugin.compute_physical_tension(state, task_key)

    def extract_conflict_subgraph(
        self,
        state: Any,
        seed_task_key: str,
        *,
        k_min: int = 8,
        k_max: int = 20,
    ) -> ConflictSubgraph:
        if k_min < 1 or k_max < k_min:
            raise ValueError(f"非法子图规模区间: k_min={k_min}, k_max={k_max}")
        subgraph = self._plugin.extract_conflict_subgraph(
            state, seed_task_key, k_min=int(k_min), k_max=int(k_max)
        )
        assert len(subgraph.subproblem_task_keys) <= k_max, (
            f"子图节点数 {len(subgraph.subproblem_task_keys)} 超过上限 k_max={k_max}"
        )
        return subgraph
