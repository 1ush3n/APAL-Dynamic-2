"""DCP 路线一的决策事实与双轨金字塔。"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.utils import softmax

from apal.envs.work3.core_types import TaskRuntimeState, TaskStatus, TimeInterval

LEGACY_FUSION = "legacy"
DCP_ROUTE1 = "dcp_route1"
DCP_FACT_VERSION = "dcp_route1_facts_v1"
DCP_HIERARCHY_VERSION = "dcp_route1_hierarchy_v1"
ACTIVE = (TaskStatus.RESERVED, TaskStatus.RUNNING)
STATIONS = 5
SKILLS = 5
TIGHT_GAP_H0 = 0.05


def known_schedule(task: TaskRuntimeState) -> tuple[float | None, float | None]:
    """读取已发生或已绑定的开完工窗口。"""
    if task.status == TaskStatus.COMPLETED:
        return task.actual_start, task.actual_end
    if task.status not in ACTIVE:
        return None, None
    start = task.actual_start if task.status == TaskStatus.RUNNING else task.scheduled_start
    duration = task.execution_duration
    return start, None if start is None or duration is None else float(start) + float(duration)


def valid_interval(
    interval: TimeInterval, task: TaskRuntimeState, worker_id: int, tolerance: float,
) -> bool:
    """日历不携带代数，按当前有效安排匹配身份、时间和团队。"""
    if task.status not in ACTIVE or worker_id not in task.assigned_team:
        return False
    start, end = known_schedule(task)
    return (start is not None and end is not None and abs(interval.start - start) <= tolerance
            and abs(interval.end - end) <= tolerance)


def gap_features(
    gap: float | None, *, actual: bool, resource_support: int = 0,
) -> tuple[float, ...]:
    known = gap is not None and math.isfinite(gap)
    measured = known and actual
    return (
        float(resource_support > 0),
        float(gap) if known else 0.0,
        float(measured),
        float(known and not actual),
        float(not known),
        float(measured and float(gap) <= TIGHT_GAP_H0),
        float(resource_support),
    )


def precedence_features(
    index: Tensor, windows: np.ndarray, release: np.ndarray, h0: float,
) -> Tensor:
    """物理边的实际承诺间隙、释放估计与未知分别编码。"""
    src, dst = index.numpy()
    end = windows[src, 1]
    start = windows[dst, 0]
    actual = np.isfinite(end) & np.isfinite(start)
    estimated = np.isfinite(end) & ~np.isfinite(start) & np.isfinite(release[dst])
    values = np.zeros((len(src), 7), dtype=np.float32)
    values[actual, 1] = (start[actual] - end[actual]) / h0
    values[estimated, 1] = np.maximum(0, release[dst][estimated] - end[estimated]) / h0
    values[:, 2] = actual
    values[:, 3] = estimated
    values[:, 4] = ~(actual | estimated)
    values[:, 5] = actual & (values[:, 1] <= TIGHT_GAP_H0)
    return torch.from_numpy(values)


def _mlp(in_dim: int, dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.LeakyReLU(0.1))


def _sum_rows(values: Tensor, index: Tensor, size: int) -> Tensor:
    # [N, D] → [G, D]，空组保持零。
    return values.new_zeros((size, values.size(-1))).index_add(0, index, values)


def _masked_mean(values: Tensor, mask: Tensor, dim: int) -> Tensor:
    weights = mask.unsqueeze(-1).to(values.dtype)
    return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1)


def _edge_mean(values: Tensor, source: Tensor, target: Tensor, size: int) -> Tensor:
    count = _sum_rows(values.new_ones((target.numel(), 1)), target, size)
    return _sum_rows(values[source], target, size) / count.clamp_min(1)


class DirectedTaskEdges(nn.Module):
    """只有一条入边时，间隙也会通过消息值传到目标工序。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.node_value = nn.Linear(dim, dim, bias=False)
        self.edge_value = nn.Linear(7, dim, bias=False)
        self.node_score = nn.Linear(dim, 2, bias=False)
        self.edge_score = nn.Linear(7, 1, bias=False)

    def attention(self, nodes: Tensor, index: Tensor, edges: Tensor) -> Tensor:
        source, target = index
        scores = self.node_score(nodes)
        logits = scores[source, 0] + scores[target, 1] + self.edge_score(edges).squeeze(-1)
        return softmax(F.leaky_relu(logits, 0.1), target, num_nodes=nodes.size(0))

    def forward(self, nodes: Tensor, index: Tensor, edges: Tensor) -> Tensor:
        assert index.shape == (2, edges.shape[0]) and edges.shape[1] == 7
        source, target = index
        weights = self.attention(nodes, index, edges)
        messages = self.node_value(nodes)[source] + self.edge_value(edges)
        return nodes + _sum_rows((weights.unsqueeze(-1) * messages).to(nodes.dtype),
                                 target, nodes.size(0))


class DCPRoute1(nn.Module):
    """工序、阶段、周期、整线与工人、技能池、站位资源的双轨融合。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.task_edges = DirectedTaskEdges(dim)
        self.task_from_workers = nn.Linear(dim, dim, bias=False)
        self.worker_from_tasks = nn.Linear(dim, dim, bias=False)
        self.stage = _mlp(dim + 8, dim)
        self.pool = _mlp(dim + 2, dim)
        self.resource = _mlp(2 * dim + 2, dim)
        self.cycle = _mlp(2 * dim + 8, dim)
        self.line = _mlp(3 * dim + 3, dim)
        self.aircraft = _mlp(3 * dim, dim)
        self.task_down = nn.Linear(3 * dim, dim, bias=False)
        self.worker_down = nn.Linear(4 * dim, dim, bias=False)
        self.station_summary = _mlp(3 * dim, dim)

    def forward(
        self, encoded: Mapping[str, Tensor], facts: Mapping[str, Tensor], role_facts: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        tasks, workers = encoded["task"], encoded["worker"]
        assert role_facts.shape == (tasks.size(0), 7)
        device, dtype = tasks.device, tasks.dtype
        facts = {key: value.to(device, non_blocking=True) for key, value in facts.items()}
        tasks = self.task_edges(tasks, facts["edge_index"], facts["edge_attr"].to(dtype))
        task_rows, worker_rows = facts["worker_edges"]
        l0 = tasks + self.task_from_workers(_edge_mean(workers, worker_rows, task_rows, len(tasks)))
        w0 = workers + self.worker_from_tasks(_edge_mean(tasks, task_rows, worker_rows, len(workers)))

        # 各架次按真实站位分组，[T, D] → [A×5, D]。
        stage_index, task_role = facts["task_stage"], facts["task_role"]
        valid = task_role >= 0
        stage_weights = valid.unsqueeze(-1).to(dtype)
        cycle_aircraft = facts["cycle_aircraft"]
        aircraft_count = facts["aircraft_roles"].size(0)
        stage_count = aircraft_count * STATIONS
        counts = _sum_rows(stage_weights, stage_index, stage_count)
        remaining = facts["task_remaining"].to(dtype).unsqueeze(-1)
        raw_roles = torch.cat((role_facts.to(device=device, dtype=dtype), remaining), dim=-1)
        raw_roles = _sum_rows(raw_roles * stage_weights, stage_index, stage_count)
        stage_features = _sum_rows(l0 * stage_weights, stage_index, stage_count) / counts.clamp_min(1)
        stages = self.stage(torch.cat((stage_features, raw_roles), dim=-1)) * (counts > 0)

        # 虚拟行在任何聚合、归一化或可训练算子前切除，[6, 5, W] → [5, 5, W]。
        memberships = facts["pool_membership"][:STATIONS].to(dtype)
        assert memberships.shape == (STATIONS, SKILLS, len(workers))
        worker_stations = facts["worker_stations"].to(dtype)
        availability = facts["worker_availability"].to(dtype)
        skill_count = memberships.sum(dim=1, keepdim=True).clamp_min(1)
        skill_hours = ((memberships / skill_count) * availability).sum(dim=-1)
        pool_size = memberships.sum(dim=-1)
        pool_inputs = (memberships @ w0) / pool_size.clamp_min(1).unsqueeze(-1)
        pools = self.pool(torch.cat((pool_inputs, pool_size.unsqueeze(-1),
                                     skill_hours.unsqueeze(-1)), dim=-1)) * (pool_size > 0).unsqueeze(-1)
        station_supply = worker_stations @ availability
        resources = self.resource(torch.cat((
            _masked_mean(pools, pool_size > 0, dim=1), encoded["station"],
            station_supply.unsqueeze(-1), worker_stations.sum(dim=1, keepdim=True),
        ), dim=-1))

        # 取本周期、下一周期各站的物理阶段，[2, 5] → [2, 5, D]。
        cycle_occupied = cycle_aircraft >= 0
        site_ids = torch.arange(STATIONS, device=device)
        cycle_stage_ids = cycle_aircraft.clamp_min(0) * STATIONS + site_ids
        cycle_stages = stages[cycle_stage_ids] * cycle_occupied.unsqueeze(-1)
        readiness = facts["readiness"].to(dtype)
        # 标记保留站位比例，时间下界保留全线最大值。
        cycle_readiness = torch.cat((readiness[:, :, :3].mean(dim=1),
                                     readiness[:, :, 3:].amax(dim=1)), dim=-1)
        cycle_inputs = torch.cat((
            _masked_mean(cycle_stages, cycle_occupied, dim=1), resources.mean(dim=0).expand(2, -1),
            cycle_readiness,
        ), dim=-1)
        cycles = self.cycle(cycle_inputs)

        roles = facts["aircraft_roles"]
        own_roles = stages.reshape(aircraft_count, STATIONS, -1)
        aircraft = self.aircraft(torch.cat([
            _masked_mean(own_roles, (roles == role) & (counts.reshape_as(roles) > 0), dim=1)
            for role in range(3)
        ], dim=-1)) * (roles >= 0).any(dim=1, keepdim=True)
        summary = self.station_summary(torch.cat((resources, cycle_stages[0], cycle_stages[1]), dim=-1))
        line = self.line(torch.cat((
            cycles.mean(dim=0), summary.mean(dim=0),
            _masked_mean(aircraft, (roles >= 0).any(dim=1), dim=0),
            facts["line_facts"].to(dtype),
        ), dim=-1))

        # 远期工序的周期通道为零，整线上下文直接回传。
        task_cycle = cycles[task_role.clamp(0, 1)] * ((task_role >= 0) & (task_role < 2)).unsqueeze(-1)
        task_context = self.task_down(torch.cat(
            (stages[stage_index], task_cycle, line.expand(len(tasks), -1)), dim=-1,
        ))
        worker_pools = memberships.reshape(STATIONS * SKILLS, len(workers)).T
        worker_pools = ((worker_pools @ pools.flatten(0, 1))
                        / worker_pools.sum(dim=1, keepdim=True).clamp_min(1))
        worker_context = self.worker_down(torch.cat((
            worker_pools, worker_stations.T @ resources, cycles[0].expand(len(workers), -1),
            line.expand(len(workers), -1),
        ), dim=-1))
        return l0 + task_context * stage_weights, w0 + worker_context, {
            "aircraft": aircraft,
            "station_current": cycle_stages[0],
            "station_next": cycle_stages[1],
            "station_summary": summary,
            "line": line,
        }
