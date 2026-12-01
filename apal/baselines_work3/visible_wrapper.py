"""工作三零未来信息泄露只读代理、静态 DAG/资格缓存与安全状态克隆工厂。"""
from __future__ import annotations

import copy
import heapq
from dataclasses import dataclass
from typing import Any, Sequence

from apal.envs.work3.core_types import (
    ActionBranch,
    MultiAircraftState,
    TaskRuntimeState,
    TaskStatus,
)
from apal.envs.work3.environment import AirLineEnvWork3
from apal.envs.work3.event_queue import DiscreteEventQueue, EventType
from apal.envs.work3.scheduling_queries import ScheduleCondition, SchedulingQueries


@dataclass(frozen=True)
class StaticTopologyCache:
    """静态物理工艺 DAG 与站位-技能资格只读缓存（随规模动态构建，零维度硬编码）。"""

    task_keys: tuple[str, ...]
    predecessors: dict[str, tuple[str, ...]]
    successors: dict[str, tuple[str, ...]]
    remaining_cp_work: dict[str, float]
    eligible_workers_by_station_skill: dict[tuple[int, int], tuple[int, ...]]
    worker_efficiencies: dict[int, float]
    worker_skills: dict[int, frozenset[int]]


class VisibleOnlyEnvProxy:
    """零未来泄露环境只读代理：封锁未揭示 DISTURBANCE 事件，提供安全前推克隆。"""

    def __init__(
        self,
        env: AirLineEnvWork3,
        static_cache: StaticTopologyCache | None = None,
    ) -> None:
        self._env = env
        self.static_cache = (
            static_cache if static_cache is not None else self._build_static_cache(env)
        )

    @staticmethod
    def _build_static_cache(env: AirLineEnvWork3) -> StaticTopologyCache:
        """按拓扑逆序计算关键路径最长剩余工时并缓存各站各技能合格工人。"""
        tasks = env.state.tasks
        preds: dict[str, tuple[str, ...]] = {
            k: tuple(t.predecessor_keys) for k, t in tasks.items()
        }
        succs: dict[str, list[str]] = {k: [] for k in tasks}
        for k, pkeys in preds.items():
            for pk in pkeys:
                if pk in succs:
                    succs[pk].append(k)

        indeg: dict[str, int] = {
            k: sum(1 for pk in pkeys if pk in tasks) for k, pkeys in preds.items()
        }
        queue: list[str] = [k for k, d in indeg.items() if d == 0]
        topo_order: list[str] = []
        while queue:
            u = queue.pop()
            topo_order.append(u)
            for v in succs[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)

        cp_tail: dict[str, float] = {}
        for k in reversed(topo_order):
            dur = float(tasks[k].standard_duration if tasks[k].standard_duration is not None else tasks[k].duration)
            cp_tail[k] = dur + max((cp_tail[v] for v in succs[k]), default=0.0)

        elig: dict[tuple[int, int], tuple[int, ...]] = {}
        skill_ids = sorted(
            {int(t.skill) for t in tasks.values() if int(t.skill) >= 0} | set(range(5))
        )
        for s_id, w_list in env.state.station_worker_bindings.items():
            for sk in skill_ids:
                elig[(int(s_id), sk)] = tuple(
                    int(w) for w in w_list if sk in env.worker_skills.get(int(w), ())
                )

        return StaticTopologyCache(
            task_keys=tuple(sorted(tasks.keys())),
            predecessors=preds,
            successors={k: tuple(v) for k, v in succs.items()},
            remaining_cp_work=cp_tail,
            eligible_workers_by_station_skill=elig,
            worker_efficiencies=dict(env.worker_efficiencies),
            worker_skills=dict(env.worker_skills),
        )

    @property
    def current_time(self) -> float:
        return float(self._env.state.current_time)

    @property
    def current_cycle(self) -> int:
        return int(self._env.state.current_cycle)

    @property
    def h0(self) -> float:
        return float(self._env.state.h0)

    @property
    def last_transfer_time(self) -> float:
        return float(self._env.state.last_transfer_time)

    @property
    def num_stations(self) -> int:
        return int(self._env.state.num_stations)

    @property
    def num_aircraft(self) -> int:
        return int(self._env.state.num_aircraft)

    @property
    def total_tasks(self) -> int:
        return int(self._env.total_tasks)

    @property
    def max_slots_per_station(self) -> int:
        return int(self._env.max_slots_per_station)

    @property
    def tolerance(self) -> float:
        return float(self._env.tolerance)

    @property
    def step_count(self) -> int:
        return int(self._env.step_count)

    @property
    def weights(self) -> Any:
        return self._env.weights

    @property
    def cumulative_cost(self) -> float:
        return float(self._env.cumulative_cost)

    @property
    def baseline_json_path(self) -> Any:
        return self._env.baseline_json_path

    @property
    def transfer_policy(self) -> str:
        return str(self._env.transfer_policy)

    @property
    def state_readonly(self) -> MultiAircraftState:
        """返回独立深拷贝后的状态副本，杜绝策略反向篡改真实环境状态。"""
        snap = self._env.state.snapshot()
        cloned_state = copy.copy(self._env.state)
        cloned_state.restore(snap)
        return cloned_state

    def get_candidates_with_masks(self) -> list[tuple[TaskRuntimeState, tuple[bool, bool]]]:
        """返回候选工序深拷贝与原生 (can_reserve, can_postpone) 分支掩码。"""
        return [(t.copy(), mask) for t, mask in self._env.get_action_candidates_with_masks()]

    def advance_available(self) -> bool:
        """查询当前状态是否允许执行显式推进事件 (ADVANCE_TO_NEXT_EVENT)。"""
        has_reserved = any(
            t.status == TaskStatus.RESERVED for t in self._env.state.tasks.values()
        )
        return has_reserved and len(self._env.get_action_candidates()) > 0

    def valid_team_workers(
        self,
        task_key: str,
        prefix: Sequence[int] = (),
        *,
        station_id: int | None = None,
    ) -> tuple[int, ...]:
        """查询在当前已选工人前缀下仍可合法补全团队的站内工人 ID。"""
        task = self._env.state.tasks[task_key]
        return tuple(
            self._env.valid_team_completion_workers(task, prefix, station_id=station_id)
        )

    def duration_for_team(self, task_key: str, team: Sequence[int]) -> float:
        """计算给定团队加工指定工序的实际工时。"""
        task = self._env.state.tasks[task_key]
        return float(self._env.duration_for_team(task, tuple(int(w) for w in team)))

    def query_fixed_team(
        self,
        task_key: str,
        team: Sequence[int],
        *,
        align: int = 0,
    ) -> ScheduleCondition:
        """只读查询指定团队在当前已知日历下的精确最早可执行窗口。"""
        return SchedulingQueries(self._env).fixed_team(
            task_key, tuple(int(w) for w in team), align=align
        )

    def find_team_earliest_slot(
        self,
        station_id: int,
        team: Sequence[int],
        search_start: float,
        duration: float,
    ) -> float:
        """只读查询给定团队与站位的最早无冲突槽位起点。"""
        return float(
            self._env._find_team_earliest_slot(
                station_id=int(station_id),
                team=tuple(int(w) for w in team),
                search_start=float(search_start),
                duration=float(duration),
            )
        )

    def build_model_snapshot(
        self,
        actor: Any,
        *,
        allow_postpone: bool = True,
        lazy_worker_only: bool = False,
    ) -> Any:
        """为神经网络策略构造只读 CPU DecisionSnapshot（不泄露未揭示未来扰动）。"""
        import torch

        if lazy_worker_only:
            from apal.envs.work3.decision_snapshot import (
                build_decision_snapshot,
                validate_lazy_worker_only_for_actor,
            )
            from apal.models.work3.actor_critic import DCP_ROUTE1

            validate_lazy_worker_only_for_actor(actor)
            return build_decision_snapshot(
                self._env,
                actor._get_graph_builder(self._env),
                torch.zeros(32),
                torch.zeros(2),
                worker_id=0,
                episode_id=-1,
                episode_index=int(self._env.step_count),
                estimated_cmax=None,
                allow_postpone=allow_postpone,
                condition_queries=actor.condition_queries,
                query_program=actor.query_program,
                include_dcp_facts=actor.state_fusion == DCP_ROUTE1,
                include_window_summary=False,
                lazy_worker_only=True,
            )

        return actor.make_decision_snapshot(
            self._env,
            torch.zeros(32),
            torch.zeros(2),
            episode_index=int(self._env.step_count),
            allow_postpone=allow_postpone,
        )

    def build_graph_observation(
        self,
        graph_builder: Any,
        *,
        include_role_facts: bool = False,
    ) -> Any:
        """构造工作三异构图观测（仅反映当前已揭示状态，绝不读事件队列未来扰动）。"""
        return graph_builder.build_graph(
            self._env,
            include_role_facts=include_role_facts,
            include_dcp_facts=False,
        )

    def clone_visible_only(self) -> AirLineEnvWork3:
        """构造彻底剥离未来未揭示 DISTURBANCE 事件的独立可步进克隆环境。"""
        env = self._env
        cloned = copy.copy(env)

        cloned.state = copy.copy(env.state)
        cloned.state.restore(env.state.snapshot())
        cloned._station_occupied_tasks = {
            int(s): set(keys) for s, keys in env._station_occupied_tasks.items()
        }
        cloned.step_rewards = list(env.step_rewards)
        cloned._step_cycle_records = list(env._step_cycle_records)
        cloned.disturbance_event_results = copy.deepcopy(env.disturbance_event_results)
        # 静态只读字段共享引用（不会被 step 改写），避免冗余深拷贝开销
        cloned._successors_map = env._successors_map
        cloned.constraint_engine = env.constraint_engine
        cloned.worker_efficiencies = env.worker_efficiencies
        cloned.worker_skills = env.worker_skills

        new_queue = DiscreteEventQueue()
        new_queue._current_time = float(env.event_queue._current_time)
        new_queue._event_counter = int(env.event_queue._event_counter)
        new_queue._task_generations = dict(env.event_queue._task_generations)
        now = float(env.state.current_time)
        tol = float(env.tolerance)

        # 关键安全过滤：剔除所有尚未到达揭示时刻的未来 DISTURBANCE 事件
        visible_events = [
            copy.deepcopy(ev)
            for ev in env.event_queue._heap
            if env.event_queue._is_event_valid(ev)
            and not (
                ev.event_type == EventType.DISTURBANCE and float(ev.timestamp) > now + tol
            )
        ]
        heapq.heapify(visible_events)
        new_queue._heap = visible_events
        cloned.event_queue = new_queue
        return cloned
