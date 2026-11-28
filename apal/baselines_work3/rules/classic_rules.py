"""工作三经典派工与修复规则基线（校准仓库旧 4 规则至多架次脉动环境）。"""
from __future__ import annotations

from itertools import combinations
from time import perf_counter
from typing import Any, Sequence

from apal.baselines_work3.protocol import (
    PolicyCategory,
    PolicyDecisionMeta,
    load_baselines_config,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, MultiAircraftState, TaskRuntimeState


def enumerate_candidate_teams_bounded(
    proxy: VisibleOnlyEnvProxy,
    task: TaskRuntimeState,
    state: MultiAircraftState,
    *,
    limit: int = 32,
) -> list[tuple[int, ...]]:
    """按工人空闲度与基准团队亲和性预排序，生成至多 limit 支合法候选班组（防组合爆炸）。"""
    elig = proxy.valid_team_workers(task.task_key, ())
    demand = int(task.demand)
    if len(elig) < demand:
        return []

    base_set = set(task.base_team)
    now = float(state.current_time)

    def _worker_load(wid: int) -> float:
        cal = state.workers.get(wid)
        if cal is None:
            return 0.0
        return sum(max(0.0, float(iv.end) - max(now, float(iv.start))) for iv in cal.intervals)

    eff = proxy.static_cache.worker_efficiencies
    # 优先：属于基准班组 -> 当前未来占用负荷低 -> 效率高 -> ID 升序
    ranked = sorted(
        elig,
        key=lambda w: (
            0 if w in base_set else 1,
            _worker_load(w),
            -float(eff.get(w, 1.0)),
            int(w),
        ),
    )

    teams: list[tuple[int, ...]] = []
    if len(task.base_team) == demand and set(task.base_team).issubset(set(elig)):
        teams.append(tuple(sorted(int(w) for w in task.base_team)))

    # 从预排序前缀窗口抽取组合，确保不超过 limit（适配 2338/3182 大站位人数）
    pool_size = min(len(ranked), max(demand + 4, 10))
    for comb in combinations(ranked[:pool_size], demand):
        t = tuple(sorted(int(w) for w in comb))
        if t not in teams:
            teams.append(t)
        if len(teams) >= limit:
            break
    return teams


class Work3RuleBase:
    """工作三确定性规则基类，统一接入 VisibleOnlyEnvProxy 与真实合法掩码。"""

    name: str = "RuleBase"
    category: PolicyCategory = "rule"
    deterministic_rule: bool = True

    def __init__(self, *, allow_postpone: bool = True, top_team_limit: int | None = None) -> None:
        cfg = load_baselines_config("rules_and_cpsat")
        self.allow_postpone = bool(allow_postpone)
        self.top_team_limit = int(
            cfg.rules.top_team_candidates_limit if top_team_limit is None else top_team_limit
        )
        self.spt_postpone_wait_ratio = float(cfg.rules.spt_postpone_wait_ratio)

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        del proxy, seed, time_budget_sec

    def _task_priority(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[float, ...]:
        """返回用于 min(...) 选择最优工序的排序元组（越小越优先）。"""
        raise NotImplementedError

    def _should_postpone(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
        can_reserve: bool,
        can_postpone: bool,
    ) -> bool:
        if not self.allow_postpone or not can_postpone:
            return False
        if not can_reserve:
            return True
        wait_h = max(0.0, float(task.material_ready_time) - float(state.current_time))
        return wait_h > self.spt_postpone_wait_ratio * proxy.h0

    def _select_team_and_align(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[tuple[int, ...], int]:
        teams = enumerate_candidate_teams_bounded(
            proxy, task, state, limit=self.top_team_limit
        )
        assert teams, f"工序 {task.task_key} 无合法候选班组"
        base_set = set(task.base_team)
        best_score: tuple[float, float, int, tuple[int, ...]] | None = None
        best_choice: tuple[tuple[int, ...], int] | None = None
        for team in teams:
            cond0 = proxy.query_fixed_team(task.task_key, team, align=0)
            end0 = float(cond0.end) if cond0.end is not None else float("inf")
            diff_ratio = 1.0 - len(set(team) & base_set) / max(1, int(task.demand))
            key0 = (end0, diff_ratio, 0, team)
            if best_score is None or key0 < best_score:
                best_score = key0
                best_choice = (team, 0)
        assert best_choice is not None
        return best_choice

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        t0 = perf_counter()
        cands = proxy.get_candidates_with_masks()
        if not cands:
            return {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}, PolicyDecisionMeta(
                decision_wall_sec=float(perf_counter() - t0)
            )

        state = proxy.state_readonly
        if not self.allow_postpone:
            stay_cands = [(t, mask) for t, mask in cands if mask[0]]
            if not stay_cands:
                if proxy.advance_available():
                    return {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}, PolicyDecisionMeta(
                        decision_wall_sec=float(perf_counter() - t0)
                    )
                # 仅在完全无留站且无法推进时才被迫按掩码兜底
                stay_cands = cands
            cands = stay_cands

        best_task, (can_res, can_post) = min(
            cands,
            key=lambda item: (self._task_priority(proxy, state, item[0]), item[0].task_key),
        )
        if self._should_postpone(proxy, state, best_task, can_res, can_post):
            act = {"task_key": best_task.task_key, "branch": ActionBranch.POSTPONE}
        else:
            team, align = self._select_team_and_align(proxy, state, best_task)
            act = {
                "task_key": best_task.task_key,
                "branch": ActionBranch.STATION_EXECUTE,
                "team": team,
                "align": align,
            }
        return act, PolicyDecisionMeta(decision_wall_sec=float(perf_counter() - t0))


class NoRescheduleRule(Work3RuleBase):
    """不重排/零后移基线：严格禁止一切主动 POSTPONE，按基准站内偏移优先复原。"""

    name = "NoReschedule"

    def __init__(self) -> None:
        super().__init__(allow_postpone=False)

    def _task_priority(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[float, ...]:
        del proxy, state
        return (float(task.in_station_offset), float(task.current_station))

    def _select_team_and_align(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[tuple[int, ...], int]:
        teams = enumerate_candidate_teams_bounded(
            proxy, task, state, limit=self.top_team_limit
        )
        assert teams
        base_team = tuple(sorted(int(w) for w in task.base_team))
        # 优先保留原基准团队并尝试 align=1（仅当不延迟于当前周期名义结束）
        if base_team in teams:
            cond1 = proxy.query_fixed_team(task.task_key, base_team, align=1)
            cond0 = proxy.query_fixed_team(task.task_key, base_team, align=0)
            if cond1.end is not None and cond0.end is not None:
                if float(cond1.end) <= float(state.last_transfer_time) + proxy.h0 + proxy.tolerance:
                    return base_team, 1
            return base_team, 0
        return super()._select_team_and_align(proxy, state, task)


class SPTRepairRule(Work3RuleBase):
    """最短加工时间优先规则（Shortest Processing Time）。"""

    name = "SPTRepair"

    def _task_priority(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[float, ...]:
        del proxy, state
        dur = float(task.standard_duration if task.standard_duration is not None else task.duration)
        return (dur, float(task.in_station_offset))


class LPTRepairRule(Work3RuleBase):
    """最长加工时间优先规则（Longest Processing Time）。"""

    name = "LPTRepair"

    def _task_priority(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[float, ...]:
        del proxy, state
        dur = float(task.standard_duration if task.standard_duration is not None else task.duration)
        return (-dur, float(task.in_station_offset))


class EDDRepairRule(Work3RuleBase):
    """最早基准完工时刻优先规则（Earliest Due Date）。"""

    name = "EDDRepair"

    def _task_priority(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[float, ...]:
        del proxy, state
        dur = float(task.standard_duration if task.standard_duration is not None else task.duration)
        return (float(task.in_station_offset) + dur, float(task.in_station_offset))
