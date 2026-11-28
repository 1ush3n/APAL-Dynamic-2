"""工作三滚动时域 OR-Tools CP-SAT 与离线 Oracle 精确运筹求解器。"""
from __future__ import annotations

import copy
import math
from time import perf_counter
from typing import Any

from apal.baselines_work3.protocol import (
    PolicyCategory,
    PolicyDecisionMeta,
    load_baselines_config,
)
from apal.baselines_work3.rules.classic_rules import enumerate_candidate_teams_bounded
from apal.baselines_work3.rules.composite_rules import MWKRLWRRule
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, MultiAircraftState, TaskStatus
from apal.envs.work3.event_queue import EventType
from apal.utils.work3.objective_evaluator import evaluate_trajectory_objective


class RollingHorizonCPSATPolicy:
    """在线零未来泄露滚动 CP-SAT 求解器（支持 Iso-Time 50s 与 Relaxed 300s 双档）。"""

    def __init__(
        self,
        *,
        budget_tier: str = "iso_time",
        name: str | None = None,
    ) -> None:
        cfg = load_baselines_config("rules_and_cpsat").cpsat
        self.budget_tier = str(budget_tier)
        if budget_tier not in ("iso_time", "relaxed"):
            raise ValueError(f"在线 CP-SAT 仅支持 iso_time / relaxed，收到: {budget_tier!r}")
        tier_cfg = cfg[budget_tier]
        self.name = name if name is not None else f"Rolling-CPSAT({budget_tier})"
        self.category: PolicyCategory = "cpsat_online"
        self.deterministic_rule: bool = True

        self.time_scale = int(cfg.time_scale)
        self.top_k_teams = int(cfg.top_k_teams)
        self.num_search_workers = int(cfg.num_search_workers)
        self.safety_buffer_sec = float(cfg.safety_buffer_sec)
        self.total_budget_sec = float(tier_cfg.total_budget_sec)
        self.max_call_sec = float(tier_cfg.max_call_sec)

        self._ep_start_wall: float = 0.0
        self._last_cycle: int = -1
        self._last_cum_hits: int = -1
        self._initialized: bool = False
        self._planned_queue: list[dict[str, Any]] = []
        self._fallback_rule = MWKRLWRRule(allow_postpone=True)

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        del seed
        if time_budget_sec is not None:
            self.total_budget_sec = float(time_budget_sec)
        self._ep_start_wall = perf_counter()
        self._last_cycle = -1
        self._last_cum_hits = -1
        self._initialized = False
        self._planned_queue.clear()
        self._fallback_rule.reset_episode(proxy, seed=43)

    def _clone_for_eval(self, proxy: VisibleOnlyEnvProxy) -> Any:
        """构造内部前向与回放校验的仿真副本（在线模式严格剥离未揭示未来扰动）。"""
        return proxy.clone_visible_only()

    def _oracle_ready_time_overrides(self, proxy: VisibleOnlyEnvProxy) -> dict[str, float]:
        """返回未来全知延迟下界覆盖（在线模式固定为空字典，确保零未来泄露）。"""
        del proxy
        return {}

    def _compute_mwkr_hint(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[float, dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """在指定口径克隆上运行 MWKR-LWR 获取合法热启动计划、目标值与动作序列。"""
        sim_env = self._clone_for_eval(proxy)
        sim_proxy = VisibleOnlyEnvProxy(sim_env, static_cache=proxy.static_cache)
        hint_rule = MWKRLWRRule(allow_postpone=True)
        hint_rule.reset_episode(sim_proxy, seed=43)

        actions: list[dict[str, Any]] = []
        while not sim_env._check_terminated():
            act, _ = hint_rule.select_action(sim_proxy)
            actions.append(act)
            _, _, terminated, truncated, _ = sim_env.step(act)
            if terminated or truncated:
                break

        hint_j = float(evaluate_trajectory_objective(sim_env, weights=sim_env.weights).j_total)
        task_hints: dict[str, dict[str, Any]] = {}
        for tkey, task in sim_env.state.tasks.items():
            if task.actual_start is not None and task.actual_end is not None:
                task_hints[tkey] = {
                    "station": int(task.current_station),
                    "team": tuple(int(w) for w in task.assigned_team),
                    "start": float(task.actual_start),
                    "end": float(task.actual_end),
                    "postponed_from": int(task.base_station) if task.postpone_count > 0 else None,
                }
        return hint_j, task_hints, actions

    def _should_reoptimize(self, proxy: VisibleOnlyEnvProxy) -> bool:
        state = proxy.state_readonly
        cur_cycle = int(state.current_cycle)
        cur_hits = int(state.cumulative_material_delays_hit)
        if not self._initialized:
            self._initialized = True
            self._last_cycle = cur_cycle
            self._last_cum_hits = cur_hits
            return True
        reopt = (cur_hits > self._last_cum_hits) or (cur_cycle > self._last_cycle)
        self._last_cycle = cur_cycle
        self._last_cum_hits = cur_hits
        return reopt or (not self._planned_queue)

    def _remaining_budget(self, state: MultiAircraftState) -> float:
        elapsed = perf_counter() - self._ep_start_wall
        remain = max(0.0, self.total_budget_sec - self.safety_buffer_sec - elapsed)
        rem_cycles = max(1, (state.num_aircraft + state.num_stations - 1) - state.current_cycle + 1)
        return min(self.max_call_sec, remain / rem_cycles)

    def _solve_visible_window(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        solve_source_env: Any | None = None,
    ) -> tuple[list[dict[str, Any]], str, bool]:
        """构建并求解当前周期可见窗口 CP-SAT 模型，返回有序 Work3 动作队列。"""
        from ortools.sat.python import cp_model  # 延迟导入，防止缺包阻塞其他阶段

        state = proxy.state_readonly if solve_source_env is None else solve_source_env.state
        call_budget = self._remaining_budget(state)
        hint_j, task_hints, hint_actions = self._compute_mwkr_hint(proxy)
        if call_budget <= 0.25:
            return hint_actions, "BUDGET_FALLBACK", False

        scale = self.time_scale
        now_i = int(round(float(state.current_time) * scale))
        p_prev_i = int(round(float(state.last_transfer_time) * scale))
        h0_f = float(state.h0)
        h0_i = max(1, int(round(h0_f * scale)))

        # 收集当前在场飞机需要决策的未决工序（UNREADY / READY）以及已冻结工序（RUNNING / RESERVED）
        horizon_end_f = max(
            float(state.current_time) + 4.0 * h0_f,
            max((h["end"] for h in task_hints.values()), default=float(state.current_time) + 2.0 * h0_f),
        )
        horizon_i = int(math.ceil(horizon_end_f * scale)) + h0_i

        active_station_tasks: list[Any] = []
        frozen_tasks: list[Any] = []
        for s in range(state.num_stations):
            for t in state.get_tasks_for_station(s):
                if t.status in (TaskStatus.RUNNING, TaskStatus.RESERVED):
                    frozen_tasks.append(t)
                elif t.status in (TaskStatus.UNREADY, TaskStatus.READY):
                    active_station_tasks.append(t)

        if not active_station_tasks:
            return hint_actions, "NO_ACTIVE_TASKS", False

        model = cp_model.CpModel()
        worker_intervals: dict[int, list[Any]] = {w: [] for w in state.workers}
        station_intervals: dict[int, list[Any]] = {s: [] for s in range(state.num_stations)}

        # 1. 硬冻结 RUNNING / RESERVED 工序与现有工人不可用区间
        frozen_end_vars: dict[str, Any] = {}
        for t in frozen_tasks:
            s_val = t.actual_start if t.actual_start is not None else t.scheduled_start
            dur_val = t.execution_duration if t.execution_duration is not None else t.duration
            if s_val is None:
                continue
            s_i = int(round(float(s_val) * scale))
            d_i = max(0, int(round(float(dur_val) * scale)))
            e_i = s_i + d_i
            iv = model.NewIntervalVar(s_i, d_i, e_i, f"frz_{t.task_key}")
            station_intervals[int(t.current_station)].append(iv)
            for w in t.assigned_team:
                if w in worker_intervals:
                    worker_intervals[int(w)].append(iv)
            frozen_end_vars[t.task_key] = model.NewConstant(e_i)

        # 2. 为当前在场未决工序创建变量与 Top-10 合法班组可选区间
        start_vars: dict[str, Any] = {}
        end_vars: dict[str, Any] = {}
        stay_vars: dict[str, Any] = {}
        post_vars: dict[str, Any] = {}
        mode_vars: dict[str, list[tuple[tuple[int, ...], Any, int]]] = {}

        active_keys = {t.task_key for t in active_station_tasks}
        env_for_check = proxy._env if solve_source_env is None else solve_source_env
        oracle_ready_map = self._oracle_ready_time_overrides(proxy)

        for t in active_station_tasks:
            tkey = t.task_key
            eff_ready = max(float(t.material_ready_time), float(oracle_ready_map.get(tkey, 0.0)))
            r_i = max(now_i, int(round(eff_ready * scale)))
            s_var = model.NewIntVar(r_i, horizon_i, f"s_{tkey}")
            e_var = model.NewIntVar(r_i, horizon_i, f"e_{tkey}")
            start_vars[tkey] = s_var
            end_vars[tkey] = e_var

            # 枚举最多 Top-10 合法班组
            teams = enumerate_candidate_teams_bounded(
                proxy, t, state, limit=self.top_k_teams
            )
            if not teams:
                # 若当前站在场工序居然无合法班组，回退给 MWKR-LWR
                return hint_actions, "NO_TEAM_FALLBACK", False

            modes: list[tuple[tuple[int, ...], Any, int]] = []
            stay_x_list: list[Any] = []
            for m_idx, team in enumerate(teams):
                d_f = proxy.duration_for_team(tkey, team)
                d_i = max(0, int(round(d_f * scale)))
                x_m = model.NewBoolVar(f"x_{tkey}_{m_idx}")
                stay_x_list.append(x_m)
                modes.append((team, x_m, d_i))
                opt_iv = model.NewOptionalIntervalVar(s_var, d_i, e_var, x_m, f"iv_{tkey}_{m_idx}")
                station_intervals[int(t.current_station)].append(opt_iv)
                for w in team:
                    worker_intervals[int(w)].append(opt_iv)
                model.Add(e_var == s_var + d_i).OnlyEnforceIf(x_m)

            mode_vars[tkey] = modes
            can_post = env_for_check.validate_postpone(t) is None
            if can_post:
                y_i = model.NewBoolVar(f"y_{tkey}")
                post_vars[tkey] = y_i
                model.Add(sum(stay_x_list) + y_i == 1)
                model.Add(e_var == s_var).OnlyEnforceIf(y_i)
                stay_i = model.NewBoolVar(f"st_{tkey}")
                model.Add(stay_i + y_i == 1)
                stay_vars[tkey] = stay_i
            else:
                y_i = model.NewConstant(0)
                post_vars[tkey] = y_i
                model.Add(sum(stay_x_list) == 1)
                stay_vars[tkey] = model.NewConstant(1)

            # 注入 MWKR-LWR 热启动 Hint
            h_info = task_hints.get(tkey)
            if h_info is not None:
                model.AddHint(s_var, max(r_i, min(horizon_i, int(round(h_info["start"] * scale)))))

        # 3. 物理前序约束 + 无连带迁移单工序后移一致性约束
        for t in active_station_tasks:
            tkey = t.task_key
            for pkey in t.predecessor_keys:
                if pkey in frozen_end_vars:
                    model.Add(start_vars[tkey] >= frozen_end_vars[pkey])
                elif pkey in end_vars:
                    # 若前驱在本站且未后移，后继不能早于前驱完工；若前驱后移则后继也必须后移
                    model.Add(start_vars[tkey] >= end_vars[pkey]).OnlyEnforceIf([stay_vars[pkey], stay_vars[tkey]])
                    if tkey in active_keys and not isinstance(post_vars[tkey], int):
                        model.AddImplication(post_vars[pkey], post_vars[tkey])

        # 4. 工人互斥与站位多槽位容量约束
        for w, ivs in worker_intervals.items():
            if len(ivs) > 1:
                model.AddNoOverlap(ivs)
        for s_id, ivs in station_intervals.items():
            if len(ivs) > 1:
                model.AddCumulative(ivs, [1] * len(ivs), int(proxy.max_slots_per_station))

        # 5. 本周期同步转站时刻 P_q 与线性化官方目标
        p_q = model.NewIntVar(max(now_i, p_prev_i), horizon_i, "P_q")
        for tkey, e_var in end_vars.items():
            model.Add(p_q >= e_var).OnlyEnforceIf(stay_vars[tkey])
        for tkey, fe_var in frozen_end_vars.items():
            model.Add(p_q >= fe_var)

        overdue_q = model.NewIntVar(0, horizon_i, "O_q")
        model.Add(overdue_q >= (p_q - p_prev_i) - h0_i)

        w_cfg = proxy.weights
        n_total = max(1, proxy.total_tasks)
        # 为保证整型精度，将归一化费用放大 OBJ_SCALE=1_000_000
        obj_terms: list[Any] = []
        w_h_coef = int(round(float(w_cfg.w_h) * 1_000_000 / h0_i))
        w_mk_coef = int(round(float(w_cfg.w_makespan) * 1_000_000 / h0_i))
        obj_terms.append(w_h_coef * overdue_q + w_mk_coef * p_q)

        w_t_coef = int(round(float(w_cfg.w_t) * 1_000_000 / (n_total * h0_i)))
        w_w_base = float(w_cfg.w_w) * 1_000_000 / n_total
        w_p_base = float(w_cfg.w_p) * 1_000_000

        for t in active_station_tasks:
            tkey = t.task_key
            target_b = int(round(float(t.in_station_offset) * scale))
            dev_var = model.NewIntVar(0, horizon_i, f"dev_{tkey}")
            model.Add(dev_var >= (start_vars[tkey] - p_prev_i) - target_b).OnlyEnforceIf(stay_vars[tkey])
            model.Add(dev_var >= target_b - (start_vars[tkey] - p_prev_i)).OnlyEnforceIf(stay_vars[tkey])
            obj_terms.append(w_t_coef * dev_var)

            base_set = set(t.base_team)
            for team, x_m, _ in mode_vars[tkey]:
                diff_r = 1.0 - len(set(team) & base_set) / max(1, int(t.demand))
                c_team = int(round(w_w_base * diff_r))
                if c_team > 0:
                    obj_terms.append(c_team * x_m)

            n_old = int(t.postpone_count)
            delta_g = (float(w_cfg.lambda_1) * (n_old + 1) + float(w_cfg.lambda_2) * max(0, n_old)) - (
                float(w_cfg.lambda_1) * n_old + float(w_cfg.lambda_2) * max(0, n_old - 1)
            )
            c_post = int(round(w_p_base * delta_g))
            if c_post > 0:
                obj_terms.append(c_post * post_vars[tkey])

        model.Minimize(sum(obj_terms))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(call_budget)
        solver.parameters.num_search_workers = int(self.num_search_workers)
        status = solver.Solve(model)
        status_name = solver.StatusName(status)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return hint_actions, status_name, False

        # 6. 将求解得到的计划翻译为原生 Work3 动作队列，并通过克隆环境验收是否真正优于热启动
        raw_plan: list[tuple[int, int, str, dict[str, Any]]] = []
        for t in active_station_tasks:
            tkey = t.task_key
            is_post = int(solver.Value(post_vars[tkey])) == 1
            if is_post:
                raw_plan.append((0, 0, tkey, {"task_key": tkey, "branch": ActionBranch.POSTPONE}))
            else:
                chosen_team: tuple[int, ...] | None = None
                for team, x_m, _ in mode_vars[tkey]:
                    if int(solver.Value(x_m)) == 1:
                        chosen_team = team
                        break
                if chosen_team is None:
                    return hint_actions, f"{status_name}_DECODE_ERR", False
                s_val_i = int(solver.Value(start_vars[tkey]))
                raw_plan.append(
                    (
                        1,
                        s_val_i,
                        tkey,
                        {
                            "task_key": tkey,
                            "branch": ActionBranch.STATION_EXECUTE,
                            "team": chosen_team,
                            "align": 0,
                        },
                    )
                )

        # 按先留站有序开工时刻、再后移的拓扑兼容顺序排列动作
        raw_plan.sort(key=lambda item: (item[0], item[1], item[2]))
        cpsat_actions = [item[3] for item in raw_plan]

        # 在同口径克隆环境试跑完整续排（剩余部分由 MWKR-LWR 接管）与 hint_j 严格对比真实目标 J
        sim_env = self._clone_for_eval(proxy)
        sim_proxy = VisibleOnlyEnvProxy(sim_env, static_cache=proxy.static_cache)
        valid_prefix: list[dict[str, Any]] = []
        pending = list(cpsat_actions)
        guard_steps = 0
        while not sim_env._check_terminated() and guard_steps < len(cpsat_actions) * 3 + 20:
            guard_steps += 1
            cands = sim_env.get_action_candidates_with_masks()
            cand_map = {t.task_key: mask for t, mask in cands}
            picked_idx: int | None = None
            for idx, act in enumerate(pending):
                tk = act.get("task_key")
                if tk in cand_map:
                    br = act["branch"]
                    if (br == ActionBranch.STATION_EXECUTE and cand_map[tk][0]) or (
                        br == ActionBranch.POSTPONE and cand_map[tk][1]
                    ):
                        picked_idx = idx
                        break
            if picked_idx is not None:
                act = pending.pop(picked_idx)
            elif not pending:
                break
            elif sim_proxy.advance_available():
                act = {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}
            else:
                break
            valid_prefix.append(act)
            _, _, terminated, truncated, _ = sim_env.step(act)
            if terminated or truncated:
                break

        # 用 MWKR-LWR 补齐后续周期直至终局以对比真实 J
        tail_rule = MWKRLWRRule(allow_postpone=True)
        tail_rule.reset_episode(sim_proxy, seed=43)
        while not sim_env._check_terminated():
            act, _ = tail_rule.select_action(sim_proxy)
            _, _, terminated, truncated, _ = sim_env.step(act)
            if terminated or truncated:
                break

        if not sim_env._check_terminated():
            return hint_actions, f"{status_name}_INCOMPLETE_FALLBACK", False

        sol_j = float(evaluate_trajectory_objective(sim_env, weights=sim_env.weights).j_total)
        improved = sol_j < hint_j - 1e-6
        if not improved:
            # 只有真正改进热启动目标才采用 CP-SAT 前缀，否则安全回退热启动序列
            return hint_actions, status_name, False
        return valid_prefix, status_name, True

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

        status_str = ""
        improved_flag: bool | None = None
        fallback = False

        if self._should_reoptimize(proxy):
            queue, status_str, improved_flag = self._solve_visible_window(proxy)
            self._planned_queue = list(queue)

        cand_map = {t.task_key: mask for t, mask in cands}
        for idx, act in enumerate(self._planned_queue):
            br = act.get("branch")
            if br == ActionBranch.ADVANCE_TO_NEXT_EVENT:
                if proxy.advance_available():
                    self._planned_queue.pop(idx)
                    return act, PolicyDecisionMeta(
                        decision_wall_sec=float(perf_counter() - t0),
                        solver_status=status_str,
                        improved_over_hint=improved_flag,
                    )
                continue
            tk = act.get("task_key")
            if tk in cand_map:
                if (br == ActionBranch.STATION_EXECUTE and cand_map[tk][0]) or (
                    br == ActionBranch.POSTPONE and cand_map[tk][1]
                ):
                    self._planned_queue.pop(idx)
                    return act, PolicyDecisionMeta(
                        decision_wall_sec=float(perf_counter() - t0),
                        solver_status=status_str,
                        improved_over_hint=improved_flag,
                    )

        # 若当前序列无立即可提交动作，但有已预约任务等待事件推进，则先推进事件
        if self._planned_queue and proxy.advance_available():
            return {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}, PolicyDecisionMeta(
                decision_wall_sec=float(perf_counter() - t0),
                solver_status=status_str,
                improved_over_hint=improved_flag,
            )

        # 安全兜底：回退 MWKR-LWR 并记入 fallback_count
        self._planned_queue.clear()
        fallback = True
        act, _ = self._fallback_rule.select_action(proxy)
        return act, PolicyDecisionMeta(
            decision_wall_sec=float(perf_counter() - t0),
            fallback_triggered=fallback,
            solver_status=status_str or "QUEUE_EMPTY_FALLBACK",
            improved_over_hint=improved_flag,
        )


class OfflineOracleCPSATPolicy(RollingHorizonCPSATPolicy):
    """在场窗口全知延迟下界 Oracle CP-SAT（600s/条件，显式标注 cpsat_offline_oracle 隔离排名）。

    该求解器在窗口约束建模阶段直接读取完整事件队列中的未来 DISTURBANCE 恢复时刻 R，
    并通过 _clone_for_eval 全知副本与同口径 MWKR-LWR 热启动进行比较。
    """

    def __init__(self) -> None:
        super().__init__(budget_tier="relaxed", name="Offline-Oracle-CPSAT(600s)")
        cfg = load_baselines_config("rules_and_cpsat").cpsat.offline_oracle
        self.category = "cpsat_offline_oracle"
        self.total_budget_sec = float(cfg.total_budget_sec)
        self.max_call_sec = float(cfg.max_call_sec)
        self.last_oracle_overrides: dict[str, float] = {}

    def _clone_for_eval(self, proxy: VisibleOnlyEnvProxy) -> Any:
        """离线 Oracle 模式允许返回包含未来扰动事件的全知深拷贝，确保 hint_j 与 sol_j 同口径比较。"""
        return copy.deepcopy(proxy._env)

    def _oracle_ready_time_overrides(self, proxy: VisibleOnlyEnvProxy) -> dict[str, float]:
        """扫描全知事件队列中所有有效未来 DISTURBANCE 事件，预先注入各受扰工序的恢复下界 R。"""
        eq = proxy._env.event_queue
        overrides: dict[str, float] = {}
        for ev in eq._heap:
            if not eq._is_event_valid(ev):
                continue
            if ev.event_type != EventType.DISTURBANCE:
                continue
            payload = ev.payload or {}
            rec_time = float(payload.get("recovery_time", 0.0))
            for raw_tk in payload.get("affected_task_keys", ()):
                tk = str(raw_tk)
                prev = overrides.get(tk, 0.0)
                if rec_time > prev:
                    overrides[tk] = rec_time
        self.last_oracle_overrides = dict(overrides)
        return overrides
