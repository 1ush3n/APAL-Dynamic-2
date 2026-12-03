"""NS-CP Layer 2：飞机脉动装配线（APAL 工作三）领域约束插件实现。

严格封装 APAL 物理规律：
1. 5 站位同步脉动与名义节拍死线 (last_transfer_time + h0)；
2. 站位绑定多技能工人日历交集与合法团队补全；
3. 不可撤销在制承诺（RUNNING / RESERVED 严禁纳入可重排子图，作为外部冻结 WIP 占位）；
4. can_reserve 零级联单工序后移触发边界。
"""
from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Any

from apal.envs.work3.core_types import TaskRuntimeState, TaskStatus
from apal.envs.work3.query_program import LazyCompletionTable
from apal.envs.work3.scheduling_queries import QueryStatus, SchedulingQueries
from apal.ns_cp.meta import (
    ConflictSubgraph,
    ConstraintDomainPlugin,
    FrontierProjection,
    PhysicalTension,
)

if TYPE_CHECKING:
    from apal.envs.work3.environment import AirLineEnvWork3

# 严禁进入局部可重排子图的在制/已完工状态（RUNNING/COMPLETED 物理不可逆，RESERVED 为不可撤销承诺）
_FROZEN_OR_DONE_STATUSES = frozenset({TaskStatus.RUNNING, TaskStatus.COMPLETED, TaskStatus.RESERVED})


def _unwrap_env(state: Any) -> AirLineEnvWork3:
    """兼容 AirLineEnvWork3 与 VisibleOnlyEnvProxy，仅只读访问已揭示现场状态。"""
    if hasattr(state, "_env") and hasattr(state._env, "state"):
        return state._env
    if hasattr(state, "state") and hasattr(state, "get_action_branch_mask"):
        return state
    raise TypeError(f"APALConstraintPlugin 不支持的 state 类型: {type(state)!r}")


def _task_base_duration(task: TaskRuntimeState) -> float:
    raw = task.standard_duration if task.standard_duration is not None else task.duration
    return max(1e-3, float(raw))


def _compute_remaining_cp_tails(env: AirLineEnvWork3) -> dict[str, float]:
    """按逆拓扑序计算各未完工工序到本机剩余关键路径末端的尾长。"""
    tasks = env.state.tasks
    succs: dict[str, list[str]] = {k: [] for k in tasks}
    indeg: dict[str, int] = {k: 0 for k in tasks}
    for k, task in tasks.items():
        for pk in task.predecessor_keys:
            if pk in tasks:
                succs[pk].append(k)
                indeg[k] += 1

    stack = [k for k, d in indeg.items() if d == 0]
    topo: list[str] = []
    while stack:
        u = stack.pop()
        topo.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)

    tails: dict[str, float] = {}
    for k in reversed(topo):
        task = tasks[k]
        if task.status == TaskStatus.COMPLETED:
            tails[k] = 0.0
        else:
            dur = _task_base_duration(task)
            tails[k] = dur + max((tails.get(v, 0.0) for v in succs[k]), default=0.0)
    return tails


class APALConstraintPlugin(ConstraintDomainPlugin):
    """APAL 工作三领域约束插件（零未来信息泄露、复用 LazyCompletionTable）。"""

    def project_frontier(
        self,
        state: Any,
        task_key: str,
        *,
        lazy: bool = True,
        cached_table: Any | None = None,
    ) -> FrontierProjection:
        """基于 SchedulingQueries / LazyCompletionTable 计算单道工序的零误差可行前沿投影。

        若调用方在同状态快照中已物化对应 task_key 的 CompletionTable / LazyCompletionTable，
        可通过 cached_table 零重复 completions() 安全复用（数值 0.0 等价）。
        """
        env = _unwrap_env(state)
        if task_key not in env.state.tasks:
            raise KeyError(f"工序不存在: {task_key}")
        task = env.state.tasks[task_key]
        can_reserve, can_postpone = env.get_action_branch_mask(task)

        if cached_table is not None and str(getattr(cached_table, "task_key", "")) == str(task_key):
            table: Any = cached_table
        else:
            query = SchedulingQueries(env)
            if lazy:
                table = LazyCompletionTable(
                    task_key,
                    env,
                    query,
                    in_scope=True,
                    skip_task_level_best=False,
                )
            else:
                table = query.completions(task_key)

        cond = table.best((), 0)
        station_workers = tuple(
            int(w) for w in env.state.station_worker_bindings.get(int(task.current_station), ())
        )
        eligible_ids = tuple(int(w) for w in table.eligible_worker_ids)
        elig_set = frozenset(eligible_ids)
        resource_mask = tuple(w in elig_set for w in station_workers)

        if cond.status in (QueryStatus.EXACT, QueryStatus.LOWER_BOUND) and cond.start is not None and cond.end is not None:
            earliest_start: float | None = float(cond.start)
            earliest_end: float | None = float(cond.end)
            best_team = tuple(int(w) for w in cond.team)
        else:
            earliest_start = None
            earliest_end = None
            best_team = ()

        return FrontierProjection(
            task_key=str(task_key),
            feasible_branch_mask=(bool(can_reserve), bool(can_postpone)),
            feasible_resource_mask=resource_mask,
            feasible_resource_ids=eligible_ids,
            earliest_start=earliest_start,
            earliest_end=earliest_end,
            best_team=best_team,
            raw_table=table,
        )

    def compute_physical_tension(
        self,
        state: Any,
        task_key: str,
    ) -> PhysicalTension:
        """由前沿投影导出严格无量纲的 3 维 APAL 物理张力。"""
        env = _unwrap_env(state)
        proj = self.project_frontier(env, task_key, lazy=True)
        task = env.state.tasks[task_key]
        station_id = int(task.current_station)
        now = float(env.state.current_time)
        h0 = max(1e-3, float(env.state.h0))
        last_transfer = float(env.state.last_transfer_time)
        dur_i = _task_base_duration(task)

        # 站位平均工时（优先统计本站在途/未完工序，空则回退全局均值）
        st_durs = [
            _task_base_duration(t)
            for t in env.state.tasks.values()
            if int(t.current_station) == station_id and t.status != TaskStatus.COMPLETED
        ]
        if not st_durs:
            st_durs = [_task_base_duration(t) for t in env.state.tasks.values()]
        mean_dur = max(1e-3, sum(st_durs) / max(1, len(st_durs)))

        # 1. slack_delta：归一化最早完工偏移 / 站位平均工时
        ref_end = last_transfer + float(task.in_station_offset) + dur_i
        if proj.earliest_end is not None:
            slack_delta = (float(proj.earliest_end) - ref_end) / mean_dur
        else:
            est_end = max(now, float(task.material_ready_time)) + dur_i
            slack_delta = (est_end - ref_end) / mean_dur + 1.0

        # 2. resource_contention：本站同技能候选争用压力 + 未来 h0 窗口工人日历占用率，严格 [0, 1]
        cap = len(proj.feasible_resource_ids)
        if cap == 0:
            resource_contention = 1.0
        else:
            cands = env.get_action_candidates()
            skill_req = int(task.skill)
            same_skill_demand = sum(
                int(c.demand)
                for c in cands
                if int(c.current_station) == station_id and int(c.skill) == skill_req
            )
            demand_pressure = float(same_skill_demand) / float(same_skill_demand + cap)

            win_end = now + h0
            busy_sum = 0.0
            for wid in proj.feasible_resource_ids:
                cal = env.state.workers.get(wid)
                if cal is None:
                    continue
                occ = 0.0
                for iv in cal.intervals:
                    ov = min(win_end, float(iv.end)) - max(now, float(iv.start))
                    if ov > 0.0:
                        occ += ov
                busy_sum += min(1.0, occ / h0)
            busy_ratio = busy_sum / float(cap)
            resource_contention = min(1.0, max(0.0, 0.5 * demand_pressure + 0.5 * busy_ratio))

        # 3. violation_margin：距被迫后移（can_reserve=False）或同步脉动节拍超期的归一化安全余量
        cycle_deadline = last_transfer + h0
        can_reserve = proj.feasible_branch_mask[0]
        if not can_reserve or proj.earliest_end is None:
            overrun = max(0.0, (float(task.material_ready_time) - cycle_deadline) / h0)
            violation_margin = -1.0 - overrun
        else:
            violation_margin = (cycle_deadline - float(proj.earliest_end)) / h0

        return PhysicalTension(
            slack_delta=float(slack_delta),
            resource_contention=float(resource_contention),
            violation_margin=float(violation_margin),
        )

    def extract_conflict_subgraph(
        self,
        state: Any,
        seed_task_key: str,
        *,
        k_min: int = 8,
        k_max: int = 20,
    ) -> ConflictSubgraph:
        """从 seed_task_key 沿三类主动冲突边做带权 BFS，严格排除已开工/已完成/已锁定 WIP。"""
        env = _unwrap_env(state)
        tasks = env.state.tasks
        if seed_task_key not in tasks:
            raise KeyError(f"种子工序不存在: {seed_task_key}")

        seed_task = tasks[seed_task_key]
        if seed_task.status in _FROZEN_OR_DONE_STATUSES:
            raise ValueError(
                f"种子工序 {seed_task_key} 已处于不可重排状态 {seed_task.status.name}"
            )

        now = float(env.state.current_time)
        h0 = max(1e-3, float(env.state.h0))
        last_transfer = float(env.state.last_transfer_time)
        tol = float(env.tolerance)

        # 优先聚焦当前在场飞机的未开工工序（飞机位于该工序所在站位，真实抢占当前周期资源与节拍）
        all_unstarted = sorted(
            k for k, t in tasks.items() if t.status not in _FROZEN_OR_DONE_STATUSES
        )
        present_unstarted = [
            k
            for k in all_unstarted
            if int(env.state.aircraft[tasks[k].aircraft_id].current_station) == int(tasks[k].current_station)
        ]
        if seed_task_key in present_unstarted and len(present_unstarted) >= min(len(all_unstarted), int(k_min)):
            unstarted_keys = present_unstarted
        else:
            unstarted_keys = all_unstarted
        unstarted_set = set(unstarted_keys)

        # 构建双向工艺邻接表
        succs: dict[str, list[str]] = {k: [] for k in tasks}
        for k, t in tasks.items():
            for pk in t.predecessor_keys:
                if pk in tasks:
                    succs[pk].append(k)

        # 估计每道未开工工序的局部时间窗 [est_s, est_e]
        est_win: dict[str, tuple[float, float]] = {}
        for k in unstarted_keys:
            t = tasks[k]
            s = max(now, float(t.material_ready_time), last_transfer + float(t.in_station_offset))
            e = s + _task_base_duration(t)
            est_win[k] = (s, e)

        def _is_delayed_or_disturbed(t: TaskRuntimeState) -> bool:
            nom_start = last_transfer + float(t.in_station_offset)
            return float(t.material_ready_time) > nom_start + tol or int(t.postpone_count) > 0

        # 同站位未开工工序索引，加速冲突边枚举
        by_station: dict[int, list[str]] = {}
        for k in unstarted_keys:
            by_station.setdefault(int(tasks[k].current_station), []).append(k)

        def _neighbors_with_weight(u: str) -> list[tuple[float, str]]:
            tu = tasks[u]
            us, ue = est_win[u]
            out: dict[str, float] = {}

            def _relax(v: str, w: float) -> None:
                if v == u or v not in unstarted_set:
                    return
                if v not in out or w < out[v]:
                    out[v] = w

            # 边类 1：零松弛紧前/紧后工艺边
            for pk in tu.predecessor_keys:
                if pk in unstarted_set:
                    _, pe = est_win[pk]
                    slack = max(0.0, us - pe) / h0
                    _relax(pk, 0.1 + 0.5 * slack)
            for sk in succs[u]:
                if sk in unstarted_set:
                    ss, _ = est_win[sk]
                    slack = max(0.0, ss - ue) / h0
                    _relax(sk, 0.1 + 0.5 * slack)

            # 边类 2（同站位稀缺技能时间窗重叠边）与 边类 3（突发延迟抢占边）
            u_station = int(tu.current_station)
            u_skill = int(tu.skill)
            u_delayed = _is_delayed_or_disturbed(tu)
            for v in by_station.get(u_station, ()):
                if v == u:
                    continue
                tv = tasks[v]
                vs, ve = est_win[v]
                overlap = min(ue, ve) - max(us, vs)
                same_skill = int(tv.skill) == u_skill
                v_delayed = _is_delayed_or_disturbed(tv)
                if overlap > -0.15 * h0 and (u_delayed or v_delayed):
                    # 突发延迟抢占边（优先扩展）
                    _relax(v, 0.25 if same_skill else 0.45)
                elif overlap > -tol and same_skill:
                    # 同站位稀缺技能时间窗重叠边
                    _relax(v, 0.50)

            return sorted((w, v) for v, w in out.items())

        # 带权优先级 BFS 扩展
        target_cap = min(len(unstarted_keys), int(k_max))
        min_need = min(len(unstarted_keys), int(k_min))

        selected: list[str] = []
        visited: set[str] = set()
        pq: list[tuple[float, str]] = [(0.0, seed_task_key)]
        best_dist: dict[str, float] = {seed_task_key: 0.0}

        while pq and len(selected) < target_cap:
            dist_u, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)
            selected.append(u)
            for w, v in _neighbors_with_weight(u):
                nd = dist_u + w
                if v not in visited and nd < best_dist.get(v, float("inf")):
                    best_dist[v] = nd
                    heapq.heappush(pq, (nd, v))

        # 若冲突连通分量不足 k_min 且全局未开工工序足够，按同站位与时间窗邻近度补齐至 min_need
        if len(selected) < min_need:
            seed_st = int(seed_task.current_station)
            seed_s, _ = est_win[seed_task_key]
            remaining = [k for k in unstarted_keys if k not in visited]
            remaining.sort(
                key=lambda k: (
                    0 if int(tasks[k].current_station) == seed_st else 1,
                    abs(est_win[k][0] - seed_s),
                    k,
                )
            )
            for k in remaining[: min_need - len(selected)]:
                visited.add(k)
                selected.append(k)

        sub_set = set(selected)
        # 硬不变式校验：严禁任何已开工/已完成/已锁定 WIP 进入 subproblem_task_keys
        assert all(tasks[k].status not in _FROZEN_OR_DONE_STATUSES for k in selected)

        # 计算局部时间窗
        win_start = min([now, *(est_win[k][0] for k in selected)])
        win_end = max([now + h0, *(est_win[k][1] for k in selected)])

        # 收集落在局部时间窗内的外部冻结 WIP 与工人不可用占位区间
        sub_stations = {int(tasks[k].current_station) for k in selected}
        frozen_intervals_set: set[tuple[int, float, float, str]] = set()
        for st_id in sorted(sub_stations):
            for wid in env.state.station_worker_bindings.get(st_id, ()):
                cal = env.state.workers.get(int(wid))
                if cal is None:
                    continue
                for iv in cal.intervals:
                    s_iv, e_iv, tk_iv = float(iv.start), float(iv.end), str(iv.task_key)
                    if tk_iv in sub_set:
                        continue
                    if max(s_iv, win_start) < min(e_iv, win_end) - tol:
                        frozen_intervals_set.add((int(wid), s_iv, e_iv, tk_iv))
        frozen_wip_intervals = tuple(sorted(frozen_intervals_set))

        # 收集跨界未开工下游紧后接口
        cross_succ_set: set[tuple[str, str]] = set()
        for u in selected:
            for v in succs.get(u, ()):
                if v not in sub_set and tasks[v].status not in (TaskStatus.RUNNING, TaskStatus.COMPLETED):
                    cross_succ_set.add((u, v))
        cross_boundary_successors = tuple(sorted(cross_succ_set))

        # 各工序到同步节拍/关键路径末端的剩余关键路径尾长
        if hasattr(state, "static_cache") and hasattr(state.static_cache, "remaining_cp_work"):
            cp_map = state.static_cache.remaining_cp_work
            tail_lengths = {k: max(0.0, float(cp_map.get(k, _task_base_duration(tasks[k])))) for k in selected}
        else:
            cp_map = _compute_remaining_cp_tails(env)
            tail_lengths = {k: max(0.0, float(cp_map.get(k, _task_base_duration(tasks[k])))) for k in selected}

        return ConflictSubgraph(
            seed_task_key=str(seed_task_key),
            subproblem_task_keys=tuple(selected),
            frozen_wip_intervals=frozen_wip_intervals,
            cross_boundary_successors=cross_boundary_successors,
            tail_lengths=tail_lengths,
            window_start=float(win_start),
            window_end=float(win_end),
        )
