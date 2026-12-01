"""NS-CP 动态冲突子图微尺度 CP-SAT 求解器与通用零泄露包装策略。

实现 4 条硬边界防线：
1. 不可撤销 WIP 与工人班次时空隔离（NewFixedSizeIntervalVar + AddNoOverlap）；
2. 多技能班组可选区间（Top-K 合法班组 AddExactlyOne）与工艺前驱/释放下界；
3. 防死锁跨界软松弛（cross_boundary_successors 非负松弛惩罚）+ 全局同步脉动尾长感知；
4. AddHint 热启动 + 墙钟硬限时 + 严格单调接收保底（0% 劣化、0% 非法动作）。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

import numpy as np
import torch

from apal.baselines_work3.protocol import PolicyCategory, PolicyDecisionMeta
from apal.baselines_work3.rules.classic_rules import enumerate_candidate_teams_bounded
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, MultiAircraftState, TaskStatus
from apal.ns_cp.apal_plugin import (
    APALConstraintPlugin,
    _FROZEN_OR_DONE_STATUSES,
    _compute_remaining_cp_tails,
    _task_base_duration,
    _unwrap_env,
)
from apal.ns_cp.meta import ConflictSubgraph, NSCPInterface
from apal.ns_cp.trigger import BudgetSLAConfig, DualChannelBudgetGate, SLA_REALTIME

TIME_SCALE: int = 100
VALID_SUBGRAPH_MODES: tuple[str, ...] = ("conflict_bfs", "fixed_window")
VALID_OBJECTIVE_MODES: tuple[str, ...] = ("default", "tail_dominant")


@dataclass(frozen=True, slots=True)
class MicroExactSolveResult:
    """单次微尺度 CP-SAT 求解结果与诊断元数据。"""

    action: dict[str, Any]
    status: str
    strict_improved: bool
    used_fallback: bool
    subgraph_size: int
    solve_wall_sec: float
    hint_obj: int | None = None
    solved_obj: int | None = None
    plan_actions: tuple[dict[str, Any], ...] = ()
    hint_makespan_tail: int | None = None
    solved_makespan_tail: int | None = None


def _extract_fixed_window_subgraph(
    proxy: VisibleOnlyEnvProxy,
    seed_task_key: str,
    *,
    k_max: int = 20,
) -> ConflictSubgraph:
    """P0 消融对照：按静态站内偏移/预计开工时间取紧邻固定 k_max 道未开工工序，复用同等边界提取。"""
    env = _unwrap_env(proxy)
    tasks = env.state.tasks
    if seed_task_key not in tasks:
        raise KeyError(f"种子工序不存在: {seed_task_key}")
    seed_task = tasks[seed_task_key]
    if seed_task.status in _FROZEN_OR_DONE_STATUSES:
        raise ValueError(f"种子工序 {seed_task_key} 已处于不可重排状态 {seed_task.status.name}")

    now = float(env.state.current_time)
    h0 = max(1e-3, float(env.state.h0))
    last_transfer = float(env.state.last_transfer_time)
    tol = float(env.tolerance)

    all_unstarted = [
        k for k, t in tasks.items() if t.status not in _FROZEN_OR_DONE_STATUSES
    ]
    present_unstarted = [
        k
        for k in all_unstarted
        if int(env.state.aircraft[tasks[k].aircraft_id].current_station) == int(tasks[k].current_station)
    ]
    unstarted_keys = (
        present_unstarted
        if (seed_task_key in present_unstarted and len(present_unstarted) >= min(len(all_unstarted), int(k_max)))
        else all_unstarted
    )
    seed_st = int(seed_task.current_station)
    others = [k for k in unstarted_keys if k != seed_task_key]
    others.sort(
        key=lambda k: (
            0 if int(tasks[k].current_station) == seed_st else 1,
            float(tasks[k].in_station_offset),
            float(tasks[k].material_ready_time),
            k,
        )
    )
    selected = [seed_task_key] + others[: max(0, int(k_max) - 1)]
    sub_set = set(selected)
    assert all(tasks[k].status not in _FROZEN_OR_DONE_STATUSES for k in selected)

    est_s = {
        k: max(now, float(tasks[k].material_ready_time), last_transfer + float(tasks[k].in_station_offset))
        for k in selected
    }
    est_e = {k: est_s[k] + _task_base_duration(tasks[k]) for k in selected}
    win_start = min([now, *est_s.values()])
    win_end = max([now + h0, *est_e.values()])

    sub_stations = {int(tasks[k].current_station) for k in selected}
    frozen_set: set[tuple[int, float, float, str]] = set()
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
                    frozen_set.add((int(wid), s_iv, e_iv, tk_iv))

    succs: dict[str, list[str]] = {k: [] for k in tasks}
    for k, t in tasks.items():
        for pk in t.predecessor_keys:
            if pk in tasks:
                succs[pk].append(k)
    cross_succ = tuple(
        sorted(
            {
                (u, v)
                for u in selected
                for v in succs.get(u, ())
                if v not in sub_set and tasks[v].status not in (TaskStatus.RUNNING, TaskStatus.COMPLETED)
            }
        )
    )
    if hasattr(proxy, "static_cache") and hasattr(proxy.static_cache, "remaining_cp_work"):
        cp_map = proxy.static_cache.remaining_cp_work
    else:
        cp_map = _compute_remaining_cp_tails(env)
    tail_lengths = {k: max(0.0, float(cp_map.get(k, _task_base_duration(tasks[k])))) for k in selected}

    return ConflictSubgraph(
        seed_task_key=seed_task_key,
        subproblem_task_keys=tuple(selected),
        frozen_wip_intervals=tuple(sorted(frozen_set)),
        cross_boundary_successors=cross_succ,
        tail_lengths=tail_lengths,
        window_start=float(win_start),
        window_end=float(win_end),
    )


def _find_earliest_slot_int(
    worker_busy: dict[int, list[tuple[int, int]]],
    team: tuple[int, ...],
    lb: int,
    dur: int,
) -> int:
    """在整数刻度工人日历上精确搜索团队所有成员同时空闲的最早起点。"""
    cand = int(lb)
    while True:
        bumped = False
        for wid in team:
            for s, e in worker_busy.get(wid, ()):
                if cand + dur <= s:
                    break
                if cand < e:
                    cand = e
                    bumped = True
                    break
            if bumped:
                break
        if not bumped:
            return cand


def _insert_busy_int(
    worker_busy: dict[int, list[tuple[int, int]]],
    team: tuple[int, ...],
    start: int,
    end: int,
) -> None:
    for wid in team:
        lst = worker_busy.setdefault(wid, [])
        lst.append((int(start), int(end)))
        lst.sort()


def _is_action_legal_in_proxy(
    proxy: VisibleOnlyEnvProxy,
    action: dict[str, Any],
    stay_keys: set[str],
) -> bool:
    """在真实 proxy 当前状态下 100% 校验首步动作合法性。"""
    if action.get("branch") != ActionBranch.STATION_EXECUTE:
        return False
    tk = str(action.get("task_key", ""))
    if tk not in stay_keys:
        return False
    team = tuple(int(w) for w in action.get("team", ()))
    state = proxy.state_readonly
    task = state.tasks.get(tk)
    if task is None or len(team) != int(task.demand) or len(set(team)) != len(team):
        return False
    prefix: tuple[int, ...] = ()
    for wid in sorted(team):
        legal = proxy.valid_team_workers(tk, prefix)
        if wid not in legal:
            return False
        prefix = (*prefix, wid)
    return True


class MicroExactCPSATSolver:
    """基于 OR-Tools CP-SAT 与 NS-CP 的微尺度冲突子图精确求解器。"""

    def __init__(
        self,
        *,
        nscp: NSCPInterface | None = None,
        k_min: int = 8,
        k_max: int = 20,
        top_k_teams: int = 8,
        subgraph_mode: str = "conflict_bfs",
        use_add_hint: bool = True,
        commit_steps: int = 1,
        min_rel_improve: float = 0.0,
        objective_mode: Literal["default", "tail_dominant"] = "default",
        time_scale: int = TIME_SCALE,
        num_search_workers: int = 4,
    ) -> None:
        if subgraph_mode not in VALID_SUBGRAPH_MODES:
            raise ValueError(f"不支持的 subgraph_mode={subgraph_mode!r}，可选 {VALID_SUBGRAPH_MODES}")
        if objective_mode not in VALID_OBJECTIVE_MODES:
            raise ValueError(f"不支持的 objective_mode={objective_mode!r}，可选 {VALID_OBJECTIVE_MODES}")
        if int(commit_steps) < 1:
            raise ValueError(f"commit_steps 必须 >= 1，收到 {commit_steps}")
        if not (0.0 <= float(min_rel_improve) < 1.0):
            raise ValueError(f"min_rel_improve 必须在 [0.0, 1.0) 内，收到 {min_rel_improve}")
        self.nscp = nscp if nscp is not None else NSCPInterface(APALConstraintPlugin())
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.top_k_teams = max(1, int(top_k_teams))
        self.subgraph_mode = str(subgraph_mode)
        self.use_add_hint = bool(use_add_hint)
        self.commit_steps = int(commit_steps)
        self.min_rel_improve = float(min_rel_improve)
        self.objective_mode = str(objective_mode)
        self.time_scale = int(time_scale)
        self.num_search_workers = max(1, int(num_search_workers))

    def extract_subgraph(
        self,
        proxy: VisibleOnlyEnvProxy,
        seed_task_key: str,
    ) -> ConflictSubgraph:
        if self.subgraph_mode == "fixed_window":
            return _extract_fixed_window_subgraph(proxy, seed_task_key, k_max=self.k_max)
        return self.nscp.extract_conflict_subgraph(
            proxy, seed_task_key, k_min=self.k_min, k_max=self.k_max
        )

    def solve(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed_task_key: str,
        base_action: dict[str, Any],
        time_limit_sec: float = 1.5,
        seed: int = 43,
    ) -> MicroExactSolveResult:
        """构建并求解微尺度 CP-SAT 子模型；未严格优于参考解或不可行时无条件回退 base_action。"""
        from ortools.sat.python import cp_model

        t0 = perf_counter()
        cands_with_masks = proxy.get_candidates_with_masks()
        stay_keys = {t.task_key for t, mask in cands_with_masks if mask[0]}
        if seed_task_key not in stay_keys or base_action.get("branch") != ActionBranch.STATION_EXECUTE:
            return MicroExactSolveResult(
                action=base_action,
                status="FALLBACK",
                strict_improved=False,
                used_fallback=True,
                subgraph_size=0,
                solve_wall_sec=float(perf_counter() - t0),
            )

        subgraph = self.extract_subgraph(proxy, seed_task_key)
        sub_keys = list(subgraph.subproblem_task_keys)
        if not sub_keys:
            return MicroExactSolveResult(
                action=base_action,
                status="FALLBACK",
                strict_improved=False,
                used_fallback=True,
                subgraph_size=0,
                solve_wall_sec=float(perf_counter() - t0),
            )

        state: MultiAircraftState = proxy.state_readonly
        scale = self.time_scale
        now_f = float(state.current_time)
        now_i = int(math.floor(now_f * scale))
        last_transfer_f = float(state.last_transfer_time)

        # 为子图内每道工序准备候选多技能班组（确保包含 base_action 班组与前沿最优班组）
        base_tk = str(base_action.get("task_key", ""))
        base_team = tuple(sorted(int(w) for w in base_action.get("team", ())))
        cand_teams: dict[str, list[tuple[int, ...]]] = {}
        team_durs_i: dict[tuple[str, tuple[int, ...]], int] = {}
        active_keys: list[str] = []
        involved_workers: set[int] = set()

        for tk in sub_keys:
            task = state.tasks[tk]
            teams: list[tuple[int, ...]] = []
            if tk == base_tk and base_team:
                teams.append(base_team)
            # 利用 project_frontier 纳入最早完工班组（仅对当前可留站候选做前沿查询，避免非在场工序误查）
            if tk in stay_keys:
                proj = self.nscp.project_frontier(proxy, tk, lazy=True)
                if proj.best_team and proj.best_team not in teams:
                    teams.append(tuple(sorted(int(w) for w in proj.best_team)))
            for t_cand in enumerate_candidate_teams_bounded(proxy, task, state, limit=self.top_k_teams):
                t_sorted = tuple(sorted(int(w) for w in t_cand))
                if t_sorted not in teams:
                    teams.append(t_sorted)
                if len(teams) >= self.top_k_teams:
                    break
            if not teams:
                continue
            active_keys.append(tk)
            cand_teams[tk] = teams
            for tm in teams:
                dur_f = float(proxy.duration_for_team(tk, tm))
                team_durs_i[(tk, tm)] = max(1, int(round(dur_f * scale)))
                involved_workers.update(tm)

        if base_tk not in cand_teams or not (set(active_keys) & stay_keys):
            return MicroExactSolveResult(
                action=base_action,
                status="FALLBACK",
                strict_improved=False,
                used_fallback=True,
                subgraph_size=len(active_keys),
                solve_wall_sec=float(perf_counter() - t0),
            )

        active_set = set(active_keys)

        # 计算每道活跃工序的外部释放下界（物料到达 + 非子图紧前工序释放时刻）
        ext_lb_i: dict[str, int] = {}
        for tk in active_keys:
            task = state.tasks[tk]
            lb_f = max(now_f, float(task.material_ready_time))
            for pk in task.predecessor_keys:
                if pk in active_set or pk not in state.tasks:
                    continue
                pt = state.tasks[pk]
                if pt.status == TaskStatus.COMPLETED and pt.actual_end is not None:
                    lb_f = max(lb_f, float(pt.actual_end))
                elif pt.status in (TaskStatus.RUNNING, TaskStatus.RESERVED):
                    ps = pt.actual_start if pt.actual_start is not None else pt.scheduled_start
                    pd = pt.execution_duration if pt.execution_duration is not None else pt.duration
                    if ps is not None:
                        lb_f = max(lb_f, float(ps) + float(pd))
            ext_lb_i[tk] = max(now_i, int(math.ceil(lb_f * scale)))

        # 防线 1 准备：收集外部冻结 WIP 与工人日历占位（覆盖 subgraph.frozen_wip_intervals 与全部涉及工人）
        frozen_by_worker: dict[int, list[tuple[int, int]]] = {}
        frozen_seen: set[tuple[int, int, int]] = set()

        def _add_frozen(wid: int, s_f: float, e_f: float) -> None:
            s_i = int(round(s_f * scale))
            e_i = int(round(e_f * scale))
            if e_i <= s_i:
                return
            key_iv = (int(wid), s_i, e_i)
            if key_iv not in frozen_seen:
                frozen_seen.add(key_iv)
                frozen_by_worker.setdefault(int(wid), []).append((s_i, e_i))

        for wid, s_f, e_f, tk_iv in subgraph.frozen_wip_intervals:
            if tk_iv not in active_set:
                _add_frozen(wid, s_f, e_f)
        for wid in involved_workers:
            cal = state.workers.get(wid)
            if cal is None:
                continue
            for iv in cal.intervals:
                if str(iv.task_key) not in active_set:
                    _add_frozen(wid, float(iv.start), float(iv.end))
        for lst in frozen_by_worker.values():
            lst.sort()

        # 构造子图内部拓扑序，用于生成 100% 合法的整数刻度热启动参考解（防线 4）
        internal_preds: dict[str, list[str]] = {
            tk: [pk for pk in state.tasks[tk].predecessor_keys if pk in active_set]
            for tk in active_keys
        }
        internal_succs: dict[str, list[str]] = {tk: [] for tk in active_keys}
        indeg: dict[str, int] = {}
        for tk, pks in internal_preds.items():
            indeg[tk] = len(pks)
            for pk in pks:
                internal_succs[pk].append(tk)

        # 优先将 base_tk 排在首位（若入度为 0，在 stay_keys 中必然入度为 0）
        ready_list = [tk for tk in active_keys if indeg[tk] == 0]
        topo_order: list[str] = []
        while ready_list:
            ready_list.sort(
                key=lambda tk: (
                    0 if tk == base_tk else 1,
                    ext_lb_i[tk],
                    float(state.tasks[tk].in_station_offset),
                    tk,
                )
            )
            u = ready_list.pop(0)
            topo_order.append(u)
            for v in internal_succs[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready_list.append(v)

        # 整数刻度贪心排程生成 100% 合法 hint_schedule（与 CP-SAT 约束完全同构）
        sim_busy: dict[int, list[tuple[int, int]]] = {
            w: list(ivs) for w, ivs in frozen_by_worker.items()
        }
        hint_start: dict[str, int] = {}
        hint_end: dict[str, int] = {}
        hint_team_idx: dict[str, int] = {}

        for tk in topo_order:
            lb_t = ext_lb_i[tk]
            for pk in internal_preds[tk]:
                lb_t = max(lb_t, hint_end[pk])
            if tk == base_tk:
                chosen_m = 0  # cand_teams[base_tk][0] 即 base_team
                tm = cand_teams[tk][0]
                dur_m = team_durs_i[(tk, tm)]
                st_m = _find_earliest_slot_int(sim_busy, tm, lb_t, dur_m)
                en_m = st_m + dur_m
            else:
                best_pair: tuple[int, int, int] | None = None
                chosen_m = 0
                st_m = lb_t
                en_m = lb_t + 1
                for m_idx, tm in enumerate(cand_teams[tk]):
                    dur_m = team_durs_i[(tk, tm)]
                    s_cand = _find_earliest_slot_int(sim_busy, tm, lb_t, dur_m)
                    e_cand = s_cand + dur_m
                    cand_key = (e_cand, s_cand, m_idx)
                    if best_pair is None or cand_key < best_pair:
                        best_pair = cand_key
                        chosen_m = m_idx
                        st_m = s_cand
                        en_m = e_cand
                tm = cand_teams[tk][chosen_m]
            hint_start[tk] = st_m
            hint_end[tk] = en_m
            hint_team_idx[tk] = chosen_m
            _insert_busy_int(sim_busy, tm, st_m, en_m)

        # 计算各工序除自身之外的剩余关键路径尾长（整数刻度）
        tail_after_i: dict[str, int] = {}
        for tk in active_keys:
            dur_base = _task_base_duration(state.tasks[tk])
            rem_after = max(0.0, float(subgraph.tail_lengths[tk]) - dur_base)
            tail_after_i[tk] = int(round(rem_after * scale))

        # 计算合法安全上界 horizon_i（覆盖全部 hint 完工与冻结区间）
        max_frozen_end = max(
            (e for lst in frozen_by_worker.values() for _, e in lst),
            default=now_i,
        )
        max_hint_end = max(hint_end.values())
        sum_max_durs = sum(max(team_durs_i[(tk, tm)] for tm in cand_teams[tk]) for tk in active_keys)
        horizon_i = max(max_hint_end, max_frozen_end, now_i) + sum_max_durs + max(100, int(round(state.h0 * scale)))

        # 构建 OR-Tools CP-SAT 微尺度子模型
        model = cp_model.CpModel()
        worker_iv_vars: dict[int, list[Any]] = {}

        # 防线 1：编译全部外部冻结 WIP 与工人占班为固定不可移动区间
        for wid, ivs in frozen_by_worker.items():
            iv_list = worker_iv_vars.setdefault(wid, [])
            for idx_iv, (s_i, e_i) in enumerate(ivs):
                iv_list.append(
                    model.NewFixedSizeIntervalVar(s_i, e_i - s_i, f"wip_w{wid}_{idx_iv}")
                )

        # 防线 2：多技能班组可选区间 + AddExactlyOne + 工艺前驱
        start_vars: dict[str, Any] = {}
        end_vars: dict[str, Any] = {}
        x_vars: dict[tuple[str, int], Any] = {}

        for tk in active_keys:
            lb_t = ext_lb_i[tk]
            max_dur_t = max(team_durs_i[(tk, tm)] for tm in cand_teams[tk])
            s_var = model.NewIntVar(lb_t, horizon_i - max_dur_t, f"s_{tk}")
            e_var = model.NewIntVar(lb_t + 1, horizon_i, f"e_{tk}")
            start_vars[tk] = s_var
            end_vars[tk] = e_var

            sel_lits: list[Any] = []
            for m_idx, tm in enumerate(cand_teams[tk]):
                dur_m = team_durs_i[(tk, tm)]
                x_m = model.NewBoolVar(f"x_{tk}_{m_idx}")
                x_vars[(tk, m_idx)] = x_m
                sel_lits.append(x_m)
                model.Add(e_var == s_var + dur_m).OnlyEnforceIf(x_m)
                opt_iv = model.NewOptionalFixedSizeIntervalVar(
                    s_var, dur_m, x_m, f"opt_{tk}_{m_idx}"
                )
                for wid in tm:
                    worker_iv_vars.setdefault(wid, []).append(opt_iv)
            model.AddExactlyOne(sel_lits)

        for wid, iv_list in worker_iv_vars.items():
            if len(iv_list) >= 2:
                model.AddNoOverlap(iv_list)

        for tk in active_keys:
            for pk in internal_preds[tk]:
                model.Add(start_vars[tk] >= end_vars[pk])

        # 防线 3：防死锁跨界软松弛 + 全局脉动尾长感知目标
        active_cross = [
            (u, v) for (u, v) in subgraph.cross_boundary_successors if u in active_set and v in state.tasks
        ]
        shift_vars: list[Any] = []
        hint_shifts: list[int] = []
        for idx_c, (u, v) in enumerate(active_cross):
            tv = state.tasks[v]
            ref_v_f = max(now_f, float(tv.material_ready_time), last_transfer_f + float(tv.in_station_offset))
            ref_v_i = int(round(ref_v_f * scale))
            sh = model.NewIntVar(0, horizon_i, f"shift_{idx_c}")
            model.Add(end_vars[u] - ref_v_i <= sh)
            shift_vars.append(sh)
            hint_shifts.append(max(0, hint_end[u] - ref_v_i))

        max_tail_add = max(tail_after_i.values(), default=0)
        makespan_tail = model.NewIntVar(now_i, horizon_i + max_tail_add, "makespan_tail")
        for tk in active_keys:
            model.Add(makespan_tail >= end_vars[tk] + tail_after_i[tk])

        hint_makespan_tail = max(hint_end[tk] + tail_after_i[tk] for tk in active_keys)
        sum_end_expr = sum(end_vars[tk] for tk in active_keys)
        shift_sum_expr = sum(shift_vars) if shift_vars else 0
        # 统一整数目标函数（支持 default 与 tail_dominant 两种权重校准，精确匹配 hint_obj 计算）
        if self.objective_mode == "tail_dominant":
            w_tail = 100 * len(active_keys)
            w_shift = 20 * len(active_keys)
        else:
            w_tail = 10 * len(active_keys)
            w_shift = 2 * len(active_keys)
        model.Minimize(w_tail * makespan_tail + w_shift * shift_sum_expr + sum_end_expr)

        hint_obj = int(
            w_tail * hint_makespan_tail
            + w_shift * sum(hint_shifts)
            + sum(hint_end[tk] for tk in active_keys)
        )

        # 防线 4：AddHint 热启动（受 use_add_hint 消融开关控制）
        if self.use_add_hint:
            for tk in active_keys:
                model.AddHint(start_vars[tk], hint_start[tk])
                model.AddHint(end_vars[tk], hint_end[tk])
                for m_idx in range(len(cand_teams[tk])):
                    model.AddHint(x_vars[(tk, m_idx)], 1 if m_idx == hint_team_idx[tk] else 0)
            for sh_var, sh_val in zip(shift_vars, hint_shifts, strict=True):
                model.AddHint(sh_var, sh_val)
            model.AddHint(makespan_tail, hint_makespan_tail)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(max(1e-4, time_limit_sec))
        solver.parameters.num_search_workers = int(self.num_search_workers)
        solver.parameters.random_seed = int(seed)
        solver.parameters.log_search_progress = False

        status_code = solver.Solve(model)
        status_name = str(solver.StatusName(status_code))
        solve_sec = float(perf_counter() - t0)

        # 严格单调接收规则：OPTIMAL/FEASIBLE + 满足 min_rel_improve 门槛 + tail_dominant 不拉长尾长 + 动作合法
        if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return MicroExactSolveResult(
                action=base_action,
                status=status_name,
                strict_improved=False,
                used_fallback=True,
                subgraph_size=len(active_keys),
                solve_wall_sec=solve_sec,
                hint_obj=hint_obj,
                solved_obj=None,
                hint_makespan_tail=hint_makespan_tail,
                solved_makespan_tail=None,
            )

        solved_obj = int(round(solver.ObjectiveValue()))
        solved_tail = int(solver.Value(makespan_tail))
        rel_threshold = float(hint_obj) * (1.0 - self.min_rel_improve)
        meets_obj = (solved_obj < hint_obj) and (float(solved_obj) < rel_threshold)
        meets_tail = (
            (solved_tail <= hint_makespan_tail) if self.objective_mode == "tail_dominant" else True
        )
        if not (meets_obj and meets_tail):
            return MicroExactSolveResult(
                action=base_action,
                status=status_name,
                strict_improved=False,
                used_fallback=True,
                subgraph_size=len(active_keys),
                solve_wall_sec=solve_sec,
                hint_obj=hint_obj,
                solved_obj=solved_obj,
                hint_makespan_tail=hint_makespan_tail,
                solved_makespan_tail=solved_tail,
            )

        # 提取子图全部已解工序按 (start_val, end_val, task_key) 升序排列的计划序列
        ordered_plan: list[tuple[int, int, str, tuple[int, ...]]] = []
        for tk in active_keys:
            s_val = int(solver.Value(start_vars[tk]))
            e_val = int(solver.Value(end_vars[tk]))
            chosen_team: tuple[int, ...] = ()
            for m_idx, tm in enumerate(cand_teams[tk]):
                if solver.Value(x_vars[(tk, m_idx)]) == 1:
                    chosen_team = tm
                    break
            if chosen_team:
                ordered_plan.append((s_val, e_val, tk, chosen_team))
        ordered_plan.sort(key=lambda item: (item[0], item[1], item[2]))

        # 从当前可立即留站执行的子图工序中抽取最早开工的首步动作
        first_item = next((item for item in ordered_plan if item[2] in stay_keys), None)
        if first_item is None:
            return MicroExactSolveResult(
                action=base_action,
                status=status_name,
                strict_improved=False,
                used_fallback=True,
                subgraph_size=len(active_keys),
                solve_wall_sec=solve_sec,
                hint_obj=hint_obj,
                solved_obj=solved_obj,
                hint_makespan_tail=hint_makespan_tail,
                solved_makespan_tail=solved_tail,
            )

        _, _, chosen_tk, chosen_tm = first_item
        proposed = {
            "task_key": chosen_tk,
            "branch": ActionBranch.STATION_EXECUTE,
            "team": tuple(chosen_tm),
            "align": 0,
        }
        if not _is_action_legal_in_proxy(proxy, proposed, stay_keys):
            return MicroExactSolveResult(
                action=base_action,
                status=status_name,
                strict_improved=False,
                used_fallback=True,
                subgraph_size=len(active_keys),
                solve_wall_sec=solve_sec,
                hint_obj=hint_obj,
                solved_obj=solved_obj,
                hint_makespan_tail=hint_makespan_tail,
                solved_makespan_tail=solved_tail,
            )

        # 按 (start_val, end_val, task_key) 升序从当前可预约就绪工序中提取前 commit_steps 个动作块
        plan_actions: list[dict[str, Any]] = [proposed]
        if self.commit_steps > 1:
            for item in ordered_plan:
                if len(plan_actions) >= self.commit_steps:
                    break
                if item[2] == chosen_tk or item[2] not in stay_keys:
                    continue
                plan_actions.append(
                    {
                        "task_key": item[2],
                        "branch": ActionBranch.STATION_EXECUTE,
                        "team": tuple(item[3]),
                        "align": 0,
                    }
                )

        return MicroExactSolveResult(
            action=proposed,
            status=status_name,
            strict_improved=True,
            used_fallback=False,
            subgraph_size=len(active_keys),
            solve_wall_sec=solve_sec,
            hint_obj=hint_obj,
            solved_obj=solved_obj,
            plan_actions=tuple(plan_actions),
            hint_makespan_tail=hint_makespan_tail,
            solved_makespan_tail=solved_tail,
        )


def _extract_actor_task_logits(actor: Any, snapshot: Any) -> np.ndarray | None:
    """只读提取原生 ActorCriticWork3 的候选 task_logits（零修改 actor_critic.py）。"""
    if not snapshot.candidate_task_keys or len(snapshot.candidate_task_keys) < 2:
        return None
    device = next(actor.parameters()).device
    with torch.inference_mode():
        _, e_fused, task_nodes, _, hier_dict = actor._encode_state_components(
            snapshot.state_features.to(device),
            snapshot.time_features.to(device),
            snapshot.graph_snapshot,
        )
        query_task_features = (
            torch.stack(
                [table.best().features(snapshot.current_time, snapshot.h0) for table in snapshot.query_tables]
            )
            if getattr(actor, "condition_queries", False)
            else None
        )
        cand_feats = snapshot.candidate_task_features.to(device)
        meta = {
            "candidate_task_node_indices": snapshot.candidate_task_node_indices,
            "candidate_aircraft_ids": getattr(snapshot, "candidate_aircraft_ids", ()),
            "candidate_station_ids": getattr(snapshot, "candidate_station_ids", ()),
        }
        cand_embed = actor._candidate_embeddings(cand_feats, task_nodes, hier_dict, meta, query_task_features)
        task_logits = actor._task_logits(e_fused, cand_embed, None)
        return task_logits.detach().cpu().numpy()


def _disturbance_signature(state: MultiAircraftState) -> tuple[int, tuple[tuple[str, float], ...]]:
    """构造当前已揭示扰动的只读签名（绝不读取未揭示未来事件，用于检测块队列期间是否发生新突发扰动）。"""
    last_tr = float(state.last_transfer_time)
    delayed = tuple(
        sorted(
            (str(t.task_key), round(float(t.material_ready_time), 5))
            for t in state.tasks.values()
            if float(t.material_ready_time) > last_tr + float(t.in_station_offset) + 1e-5
        )
    )
    return (int(getattr(state, "cumulative_material_delays_hit", 0)), delayed)


class MicroExactWrapperPolicy:
    """通用微尺度 CP-SAT 推理包装策略：可无缝包装任意基础策略（如 Arm-T1 或 NSCP-MWKR）。"""

    def __init__(
        self,
        *,
        name: str,
        base_policy: Any,
        gate: DualChannelBudgetGate | None = None,
        solver: MicroExactCPSATSolver | None = None,
        nscp: NSCPInterface | None = None,
        sla: BudgetSLAConfig = SLA_REALTIME,
        trigger_mode: str = "dual",
        subgraph_mode: str = "conflict_bfs",
        use_add_hint: bool = True,
        k_min: int = 8,
        k_max: int = 20,
        k_max_triggers: int | None = None,
        solver_time_limit_sec: float | None = None,
        commit_steps: int = 1,
        min_rel_improve: float = 0.0,
        objective_mode: Literal["default", "tail_dominant"] = "default",
        category: PolicyCategory | None = None,
    ) -> None:
        self.name = str(name)
        self.base_policy = base_policy
        self.category: PolicyCategory = (
            category if category is not None else getattr(base_policy, "category", "main_method")
        )
        self.deterministic_rule: bool = bool(getattr(base_policy, "deterministic_rule", False))

        self.nscp = nscp if nscp is not None else NSCPInterface(APALConstraintPlugin())
        self.gate = (
            gate
            if gate is not None
            else DualChannelBudgetGate(
                sla=sla,
                mode=trigger_mode,
                k_max=k_max_triggers,
                solver_time_limit_sec=solver_time_limit_sec,
            )
        )
        self.solver = (
            solver
            if solver is not None
            else MicroExactCPSATSolver(
                nscp=self.nscp,
                k_min=k_min,
                k_max=k_max,
                subgraph_mode=subgraph_mode,
                use_add_hint=use_add_hint,
                commit_steps=commit_steps,
                min_rel_improve=min_rel_improve,
                objective_mode=objective_mode,
            )
        )
        self.commit_steps = int(self.solver.commit_steps)
        self._seed: int = 43
        self._plan_queue: deque[dict[str, Any]] = deque()
        self._queue_disturbance_sig: tuple[int, tuple[tuple[str, float], ...]] | None = None
        self._reset_diag()

    def _reset_diag(self) -> None:
        self._triggers_used: int = 0
        self._status_counts: dict[str, int] = {
            "OPTIMAL": 0,
            "FEASIBLE": 0,
            "UNKNOWN": 0,
            "INFEASIBLE": 0,
        }
        self._strict_improve_count: int = 0
        self._hint_fallback_count: int = 0
        self._queued_steps_executed: int = 0
        self._queue_invalidated_count: int = 0
        self._subgraph_sizes: list[int] = []
        self._solve_secs: list[float] = []
        self._step_walls: list[float] = []
        self._plan_queue.clear()
        self._queue_disturbance_sig = None

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        self._seed = int(seed)
        self.base_policy.reset_episode(proxy, seed=seed, time_budget_sec=time_budget_sec)
        self.gate.reset(seed=seed)
        self._reset_diag()

    def get_episode_diagnostics(self) -> dict[str, Any]:
        """返回本局完整微尺度求解诊断统计。"""
        walls = np.asarray(self._step_walls, dtype=np.float64) if self._step_walls else np.zeros(1)
        return {
            "triggers_used": int(self._triggers_used),
            "status_counts": dict(self._status_counts),
            "strict_improve_count": int(self._strict_improve_count),
            "hint_fallback_count": int(self._hint_fallback_count),
            "queued_steps_executed": int(self._queued_steps_executed),
            "queue_invalidated_count": int(self._queue_invalidated_count),
            "mean_subgraph_size": (
                float(np.mean(self._subgraph_sizes)) if self._subgraph_sizes else 0.0
            ),
            "mean_solve_sec": (
                float(np.mean(self._solve_secs)) if self._solve_secs else 0.0
            ),
            "step_wall_p50": float(np.percentile(walls, 50)),
            "step_wall_p95": float(np.percentile(walls, 95)),
            "step_wall_p99": float(np.percentile(walls, 99)),
            "step_wall_max": float(np.max(walls)),
        }

    def _run_base_policy_with_logits(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        """运行基础策略获取首选动作；若为原生 ActorCritic 包装器则一并只读提取 task_logits。"""
        if hasattr(self.base_policy, "actor"):
            actor = self.base_policy.actor
            lazy_flag = bool(getattr(self.base_policy, "lazy_worker_only", False))
            det_flag = bool(getattr(self.base_policy, "deterministic", True))
            snap = proxy.build_model_snapshot(actor, allow_postpone=True, lazy_worker_only=lazy_flag)
            with torch.inference_mode():
                base_action, _, _, _ = actor.select_snapshot(snap, deterministic=det_flag)
            assert base_action is not None
            task_logits = _extract_actor_task_logits(actor, snap)
            return base_action, task_logits

        base_action, _ = self.base_policy.select_action(proxy)
        return base_action, None

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        t0 = perf_counter()
        cands_with_masks = proxy.get_candidates_with_masks()
        stay_mask_map = {t.task_key: bool(m[0]) for t, m in cands_with_masks}
        stay_keys = {tk for tk, ok in stay_mask_map.items() if ok}

        # 多步块提交队列优先检查：若无新突发扰动且队头动作合法，以 0 求解耗时直接弹出执行
        if self._plan_queue:
            cur_sig = _disturbance_signature(proxy.state_readonly)
            head_action = self._plan_queue[0]
            if (
                self._queue_disturbance_sig == cur_sig
                and _is_action_legal_in_proxy(proxy, head_action, stay_keys)
            ):
                act = self._plan_queue.popleft()
                if not self._plan_queue:
                    self._queue_disturbance_sig = None
                self._queued_steps_executed += 1
                dt = float(perf_counter() - t0)
                self._step_walls.append(dt)
                return act, PolicyDecisionMeta(
                    decision_wall_sec=dt,
                    fallback_triggered=False,
                    solver_status="QUEUED_PLAN",
                    improved_over_hint=True,
                )
            # 新突发扰动或队头不再合法：立刻清空队列，安全回落基础策略/门控
            self._plan_queue.clear()
            self._queue_disturbance_sig = None
            self._queue_invalidated_count += 1

        base_action, task_logits = self._run_base_policy_with_logits(proxy)

        # 仅在基础策略选中具体工序（STATION_EXECUTE 或 POSTPONE）且存在合法留站候选时评估触发
        base_tk = base_action.get("task_key")

        if not cands_with_masks or base_tk is None or base_tk not in stay_mask_map:
            dt = float(perf_counter() - t0)
            self._step_walls.append(dt)
            return base_action, PolicyDecisionMeta(decision_wall_sec=dt)

        top1_can_reserve = bool(stay_mask_map[base_tk])
        # 若门控模式关闭或预算耗尽，跳过物理张力计算保持零额外开销
        if self.gate.mode == "off" or self.gate.k_used >= self.gate.k_max:
            triggered, _ = self.gate.should_trigger(
                logits_or_probs=task_logits,
                tension=None,
                top1_can_reserve=top1_can_reserve,
            )
            dt = float(perf_counter() - t0)
            self._step_walls.append(dt)
            return base_action, PolicyDecisionMeta(decision_wall_sec=dt)

        tension = self.nscp.compute_physical_tension(proxy, str(base_tk))
        triggered, _gate_info = self.gate.should_trigger(
            logits_or_probs=task_logits,
            tension=tension,
            top1_can_reserve=top1_can_reserve,
        )

        if not triggered:
            dt = float(perf_counter() - t0)
            self._step_walls.append(dt)
            return base_action, PolicyDecisionMeta(decision_wall_sec=dt)

        # 触发微尺度 CP-SAT 精确重调度
        self._triggers_used += 1
        # 若基础动作恰好是 POSTPONE（top1_can_reserve=False），选择当前任一合法留站候选作为种子，否则以 base_tk 为种子
        seed_tk = str(base_tk)
        if not top1_can_reserve:
            stay_only = [t.task_key for t, m in cands_with_masks if m[0]]
            if not stay_only:
                self._hint_fallback_count += 1
                dt = float(perf_counter() - t0)
                self._step_walls.append(dt)
                return base_action, PolicyDecisionMeta(
                    decision_wall_sec=dt,
                    fallback_triggered=True,
                    solver_status="FALLBACK",
                    improved_over_hint=False,
                )
            seed_tk = stay_only[0]

        res = self.solver.solve(
            proxy,
            seed_task_key=seed_tk,
            base_action=base_action,
            time_limit_sec=self.gate.solver_time_limit_sec,
            seed=self._seed + self._triggers_used,
        )
        self._status_counts[res.status] = self._status_counts.get(res.status, 0) + 1
        self._subgraph_sizes.append(int(res.subgraph_size))
        self._solve_secs.append(float(res.solve_wall_sec))
        if res.strict_improved:
            self._strict_improve_count += 1
            if self.commit_steps > 1 and len(res.plan_actions) > 1:
                self._plan_queue.clear()
                self._plan_queue.extend(res.plan_actions[1:])
                self._queue_disturbance_sig = _disturbance_signature(proxy.state_readonly)
        if res.used_fallback:
            self._hint_fallback_count += 1

        dt = float(perf_counter() - t0)
        self._step_walls.append(dt)
        return res.action, PolicyDecisionMeta(
            decision_wall_sec=dt,
            fallback_triggered=res.used_fallback,
            solver_status=res.status,
            improved_over_hint=res.strict_improved,
        )
