"""工作三强复合派工与多遍滚动前推规则（MWKR-LWR / ATC / MPRH）。"""
from __future__ import annotations

import math
from time import perf_counter
from typing import Any

from apal.baselines_work3.protocol import (
    PolicyDecisionMeta,
    load_baselines_config,
)
from apal.baselines_work3.rules.classic_rules import (
    EDDRepairRule,
    LPTRepairRule,
    NoRescheduleRule,
    SPTRepairRule,
    Work3RuleBase,
    enumerate_candidate_teams_bounded,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, MultiAircraftState, TaskRuntimeState
from apal.utils.work3.objective_evaluator import evaluate_trajectory_objective


class MWKRLWRRule(Work3RuleBase):
    """最大关键路径剩余工量 + 负荷均衡班组选择（MWKR-LWR）。"""

    name = "MWKR-LWR"

    def __init__(self, *, allow_postpone: bool = True) -> None:
        super().__init__(allow_postpone=allow_postpone)
        cfg = load_baselines_config("rules_and_cpsat")
        self.load_w = float(cfg.rules.lwr_load_weight)
        self.diff_w = float(cfg.rules.lwr_team_diff_weight)

    def _task_priority(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[float, ...]:
        cp_tail = float(proxy.static_cache.remaining_cp_work.get(task.task_key, task.duration))
        wait_h = max(0.0, float(task.material_ready_time) - float(state.current_time))
        score = -(cp_tail / proxy.h0) + 0.15 * (wait_h / proxy.h0)
        return (score, float(task.in_station_offset))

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
        now = float(state.current_time)
        h0 = proxy.h0
        base_set = set(task.base_team)

        def _worker_future_load(wid: int) -> float:
            cal = state.workers.get(wid)
            if cal is None:
                return 0.0
            return sum(max(0.0, float(iv.end) - max(now, float(iv.start))) for iv in cal.intervals)

        best_val = float("inf")
        best_choice: tuple[tuple[int, ...], int] | None = None
        for team in teams:
            avg_load_h0 = (
                sum(_worker_future_load(w) for w in team) / max(1, len(team))
            ) / h0
            diff_ratio = 1.0 - len(set(team) & base_set) / max(1, int(task.demand))
            cond0 = proxy.query_fixed_team(task.task_key, team, align=0)
            if cond0.end is None:
                continue
            end0 = float(cond0.end)
            val0 = (end0 - now) / h0 + self.load_w * avg_load_h0 + self.diff_w * diff_ratio
            if val0 < best_val:
                best_val = val0
                best_choice = (team, 0)

            # 仅当 align=1 相比 align=0 几乎不推迟当前站完工且改善位置偏置时采用
            cond1 = proxy.query_fixed_team(task.task_key, team, align=1)
            if cond1.end is not None and float(cond1.end) <= end0 + 0.02 * h0:
                val1 = (float(cond1.end) - now) / h0 + self.load_w * avg_load_h0 + self.diff_w * diff_ratio - 0.01
                if val1 < best_val:
                    best_val = val1
                    best_choice = (team, 1)

        if best_choice is None:
            return super()._select_team_and_align(proxy, state, task)
        return best_choice


class ATCRule(MWKRLWRRule):
    """表观拖期代价复合规则（Apparent Tardiness Cost, k=2.0）。"""

    name = "ATC"

    def __init__(self, *, allow_postpone: bool = True, k: float | None = None) -> None:
        super().__init__(allow_postpone=allow_postpone)
        cfg = load_baselines_config("rules_and_cpsat")
        self.atc_k = float(cfg.rules.atc_k if k is None else k)
        self._p_bar_cache: float = 1.0

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        cands = proxy.get_candidates_with_masks()
        if cands:
            durs = [
                max(1e-3, float(t.standard_duration if t.standard_duration is not None else t.duration))
                for t, _ in cands
            ]
            self._p_bar_cache = max(1e-3, sum(durs) / len(durs))
        return super().select_action(proxy)

    def _task_priority(
        self,
        proxy: VisibleOnlyEnvProxy,
        state: MultiAircraftState,
        task: TaskRuntimeState,
    ) -> tuple[float, ...]:
        p_i = max(
            1e-3,
            float(task.standard_duration if task.standard_duration is not None else task.duration),
        )
        d_eff = float(state.last_transfer_time) + float(task.in_station_offset) + p_i
        slack = max(0.0, d_eff - p_i - float(state.current_time))
        denom = max(1e-3, self.atc_k * self._p_bar_cache)
        atc_val = (1.0 / p_i) * math.exp(-slack / denom)
        return (-atc_val, float(task.in_station_offset))


def _instantiate_pass_rule(rule_name: str, allow_postpone: bool) -> Work3RuleBase:
    if rule_name == "MWKR-LWR":
        return MWKRLWRRule(allow_postpone=allow_postpone)
    if rule_name == "ATC":
        return ATCRule(allow_postpone=allow_postpone)
    if rule_name == "SPTRepair":
        return SPTRepairRule(allow_postpone=allow_postpone)
    if rule_name == "LPTRepair":
        return LPTRepairRule(allow_postpone=allow_postpone)
    if rule_name == "EDDRepair":
        return EDDRepairRule(allow_postpone=allow_postpone)
    if rule_name == "NoReschedule":
        return NoRescheduleRule()
    raise ValueError(f"未知 MPRH 子规则: {rule_name!r}")


class MPRHRule:
    """多遍滚动前推启发式（Multi-Pass Rolling Heuristic）：8 组正交规则零泄露前推择优。"""

    name = "MPRH"
    category = "rule"
    deterministic_rule = True

    def __init__(self) -> None:
        cfg = load_baselines_config("rules_and_cpsat")
        mprh_cfg = cfg.rules.mprh
        self.max_rollout_steps_per_pass = int(mprh_cfg.max_rollout_steps_per_pass)
        self.trigger_on_start = bool(mprh_cfg.trigger_on_start)
        self.trigger_on_disturbance = bool(mprh_cfg.trigger_on_disturbance)
        self.trigger_on_transfer = bool(mprh_cfg.trigger_on_transfer)
        self.pass_specs = [
            (str(p.name), str(p.rule), bool(p.allow_postpone))
            for p in mprh_cfg.passes
        ]
        self._active_rule: Work3RuleBase = MWKRLWRRule(allow_postpone=True)
        self._last_cycle: int = -1
        self._last_cum_hits: int = -1
        self._initialized: bool = False

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        del proxy, seed, time_budget_sec
        self._active_rule = MWKRLWRRule(allow_postpone=True)
        self._last_cycle = -1
        self._last_cum_hits = -1
        self._initialized = False

    def _rollout_one_pass(
        self,
        proxy: VisibleOnlyEnvProxy,
        rule_name: str,
        allow_postpone: bool,
    ) -> float:
        """在零泄露克隆环境中前推单组规则，返回目标估价值（越小越好）。"""
        sim_env = proxy.clone_visible_only()
        sim_proxy = VisibleOnlyEnvProxy(sim_env, static_cache=proxy.static_cache)
        sub_policy = _instantiate_pass_rule(rule_name, allow_postpone)
        sub_policy.reset_episode(sim_proxy, seed=43)

        steps = 0
        while not sim_env._check_terminated() and steps < self.max_rollout_steps_per_pass:
            act, _ = sub_policy.select_action(sim_proxy)
            _, _, terminated, truncated, _ = sim_env.step(act)
            steps += 1
            if terminated or truncated:
                break

        j_val = float(
            evaluate_trajectory_objective(sim_env, weights=sim_env.weights).j_total
        )
        if not sim_env._check_terminated():
            # 若在大图护栏步数截断，附加剩余未完工序负荷下界惩罚以保持可比性
            rem_work = sum(
                float(t.duration)
                for t in sim_env.state.tasks.values()
                if t.status.name != "COMPLETED"
            )
            j_val += rem_work / max(1.0, float(sim_env.state.h0) * float(max(1, sim_env.state.num_stations)))
        return j_val

    def _should_reselect(self, proxy: VisibleOnlyEnvProxy) -> bool:
        state = proxy.state_readonly
        cur_cycle = int(state.current_cycle)
        cur_hits = int(state.cumulative_material_delays_hit)
        if not self._initialized:
            self._initialized = True
            self._last_cycle = cur_cycle
            self._last_cum_hits = cur_hits
            return self.trigger_on_start
        hit_new = cur_hits > self._last_cum_hits
        cycle_new = cur_cycle > self._last_cycle
        self._last_cycle = cur_cycle
        self._last_cum_hits = cur_hits
        return (self.trigger_on_disturbance and hit_new) or (
            self.trigger_on_transfer and cycle_new
        )

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        t0 = perf_counter()
        if self._should_reselect(proxy):
            best_j = float("inf")
            best_rule: Work3RuleBase | None = None
            for _, r_name, allow_post in self.pass_specs:
                j_score = self._rollout_one_pass(proxy, r_name, allow_post)
                if j_score < best_j:
                    best_j = j_score
                    best_rule = _instantiate_pass_rule(r_name, allow_post)
            if best_rule is not None:
                self._active_rule = best_rule

        act, _ = self._active_rule.select_action(proxy)
        return act, PolicyDecisionMeta(decision_wall_sec=float(perf_counter() - t0))
