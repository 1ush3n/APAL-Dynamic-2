"""根据当前公开预约和事件计算调度窗口摘要。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from apal.envs.work3.core_types import TaskStatus
from apal.envs.work3.event_queue import DiscreteEventQueue, EventType, SimulationEvent
from apal.envs.work3.scheduling_queries import ScheduleCondition

if TYPE_CHECKING:
    from apal.envs.work3.decision_snapshot import TeamCompletionContext
    from apal.envs.work3.environment import AirLineEnvWork3

PUBLIC_EVENTS = frozenset((EventType.TASK_START, EventType.TASK_FINISH,
                           EventType.MATERIAL_ARRIVE, EventType.SYNCHRONOUS_TRANSFER))


@dataclass(frozen=True, slots=True)
class WindowSummary:
    tasks: torch.Tensor
    gate: torch.Tensor
    valid: tuple[bool, ...]
    line_floor: float
    next_time: float | None
    release_flags: tuple[bool, bool, bool]


def public_next_events(queue: DiscreteEventQueue, now: float, eps: float) -> tuple[SimulationEvent, ...]:
    earliest = float("inf")
    events = []
    for event in queue._heap:
        if event.event_type not in PUBLIC_EVENTS or not queue._is_event_valid(event):
            continue
        if event.timestamp <= now + eps:
            continue
        if event.timestamp < earliest - eps:
            events.clear()
            earliest = event.timestamp
        if abs(event.timestamp - earliest) <= eps:
            events.append(event)
    return tuple(events)


def window_values(*, now: float, next_time: float, floor: float,
                  end: float, duration: float, h0: float) -> tuple[float, float, float, float]:
    assert h0 > 0 and next_time >= now
    waited_end = max(end, next_time + duration)
    slack = floor - end
    return (max(-2., min(2., slack / h0)), min(2., (waited_end - end) / h0),
            float(slack >= 0 and waited_end > floor), float(slack < 0))


def collect_summary(env: AirLineEnvWork3, contexts: tuple[TeamCompletionContext, ...],
                    masks: tuple[tuple[bool, bool], ...],
                    conditions: tuple[ScheduleCondition, ...]) -> WindowSummary:
    now, h0 = float(env.state.current_time), float(env.state.h0)
    eps = env.tolerance
    floor = now
    occupied = dict.fromkeys(range(env.state.num_stations), 0)
    for site, keys in env._station_occupied_tasks.items():
        for key in keys:
            task = env.state.tasks[key]
            if task.status not in (TaskStatus.RUNNING, TaskStatus.RESERVED) or task.scheduled_start is None:
                continue
            end = task.scheduled_start + task.execution_duration
            floor = max(floor, end)
            occupied[site] += int(task.scheduled_start <= now + eps < end)
    events = public_next_events(env.event_queue, now, eps)
    next_time = min((event.timestamp for event in events), default=None)
    finished = tuple(env.state.tasks[event.task_key] for event in events
                     if event.event_type == EventType.TASK_FINISH and event.task_key is not None)
    released_keys = {event.task_key for event in events if event.event_type == EventType.MATERIAL_ARRIVE}
    for task in finished:
        successors = env._successors_map[task.aircraft_id][task.task_id]
        released_keys.update(f"{task.aircraft_id}_{successor}" for successor in successors)
    released = []
    for key in released_keys:
        task = env.state.tasks.get(key)
        if (task is None or task.status != TaskStatus.UNREADY or task.material_ready_time > next_time + eps
                or task.current_station != env.state.aircraft[task.aircraft_id].current_station):
            continue
        pred = env._predecessor_release_time(task)
        if pred is not None and pred <= next_time + eps:
            released.append(task)
    free_crew = {worker for task in finished for worker in task.assigned_team}
    flags = [False, False, False]
    rows, valid, ready_rows = [], [], []
    pools = {}
    for context, mask, condition in zip(contexts, masks, conditions, strict=True):
        task = env.state.tasks[context.task_key]
        if not mask[0] or condition.end is None or condition.duration is None:
            rows.append((0.,) * 7)
            valid.append(False)
            continue
        site = context.station_id
        pool_key = (site, context.required_skill)
        if pool_key not in pools:
            pools[pool_key] = sum(
                (context.required_skill < 0 or context.required_skill in worker.skills)
                and not any(start <= now + eps < end for start, end, _ in worker.calendar_intervals)
                for worker in context.workers
            )
        last_slot = env.max_slots_per_station - occupied[site] == 1
        reference = task.baseline_assignment.get("position")
        urgency = 0. if reference is None else (now - env.state.last_transfer_time - reference) / h0
        values = window_values(now=now, next_time=next_time if next_time is not None else now,
                               floor=floor, end=condition.end, duration=condition.duration, h0=h0)
        row = (*values, min(1., task.demand / max(1, pools[pool_key])),
               float(last_slot), max(-2., min(2., urgency)))
        rows.append(row)
        valid.append(True)
        ready_rows.append(row)
        if next_time is None:
            continue
        # 同站近况是筛选指标，整线收益由完整回放判定。
        flags[0] |= any(other.current_station == site and
                        (other.skill == task.skill or last_slot) and other.duration > task.duration
                        for other in released)
        planned = set(task.baseline_assignment.get("team") or ())
        flags[1] |= (bool(planned & free_crew) and planned != set(condition.team)
                     and planned.issubset(w.worker_id for w in context.workers))
        flags[2] |= last_slot and any(other.current_station == site for other in released)
    n = len(ready_rows)
    count_lost = sum(row[2] for row in ready_rows)
    gate = (float(count_lost > 0), count_lost / max(1, n),
            min((row[0] for row in ready_rows if row[0] >= 0.), default=2.),
            max((row[1] for row in ready_rows), default=0.),
            0. if next_time is None else min(2., (next_time - now) / h0),
            float(bool(finished)), float(bool(released)), float(any(flags)))
    # 工序行 [N, 7] 与门控向量 [8] 始终保存在 CPU。
    tasks = torch.tensor(rows, dtype=torch.float32) if rows else torch.empty((0, 7), dtype=torch.float32)
    return WindowSummary(tasks, torch.tensor(gate, dtype=torch.float32), tuple(valid),
                         floor, next_time, (flags[0], flags[1], flags[2]))
