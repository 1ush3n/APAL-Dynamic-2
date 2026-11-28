"""工作三统一零泄露可行性保持解码器与三段式变长染色体编码。"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from apal.baselines_work3.protocol import PolicyDecisionMeta, load_baselines_config
from apal.baselines_work3.rules.classic_rules import enumerate_candidate_teams_bounded
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, MultiAircraftState, TaskStatus
from apal.utils.work3.objective_evaluator import evaluate_trajectory_objective


@dataclass
class Work3Chromosome:
    """三段式变长编码：严格随未决工序数 N_undec 与站位绑定工人数动态伸缩（零硬编码维度）。"""

    undecided_keys: tuple[str, ...]
    task_prio: np.ndarray          # shape: [N_undec], float64 in [0, 1]
    postpone_gene: np.ndarray      # shape: [N_undec], float64 in [0, 1]
    worker_bias: np.ndarray        # shape: [N_undec, max_local_workers], float64 in [-1, 1]
    align_gene: np.ndarray         # shape: [N_undec], int8 in {0, 1}

    def clone(self) -> "Work3Chromosome":
        return Work3Chromosome(
            undecided_keys=self.undecided_keys,
            task_prio=self.task_prio.copy(),
            postpone_gene=self.postpone_gene.copy(),
            worker_bias=self.worker_bias.copy(),
            align_gene=self.align_gene.copy(),
        )


def collect_undecided_keys(state: MultiAircraftState) -> tuple[str, ...]:
    """收集所有尚未处于 COMPLETED/RUNNING/RESERVED 状态的未决工序键（有序）。"""
    keys = [
        k for k, t in state.tasks.items()
        if t.status not in (TaskStatus.COMPLETED, TaskStatus.RUNNING, TaskStatus.RESERVED)
    ]
    keys.sort(key=lambda k: (state.tasks[k].aircraft_id, state.tasks[k].task_id))
    return tuple(keys)


def max_station_worker_width(state: MultiAircraftState) -> int:
    """动态计算全线站位绑定的最大工人数（不假定 16 上限）。"""
    return max((len(ws) for ws in state.station_worker_bindings.values()), default=1)


def make_random_chromosome(
    proxy: VisibleOnlyEnvProxy,
    rng: np.random.Generator,
    *,
    undecided_keys: tuple[str, ...] | None = None,
) -> Work3Chromosome:
    state = proxy.state_readonly
    keys = collect_undecided_keys(state) if undecided_keys is None else undecided_keys
    n_u = len(keys)
    max_w = max_station_worker_width(state)
    return Work3Chromosome(
        undecided_keys=keys,
        task_prio=rng.random(n_u),
        postpone_gene=rng.uniform(0.0, 0.5, size=n_u),
        worker_bias=rng.uniform(-0.5, 0.5, size=(n_u, max_w)),
        align_gene=np.zeros(n_u, dtype=np.int8),
    )


def make_seeded_chromosome(
    proxy: VisibleOnlyEnvProxy,
    kind: str,
    rng: np.random.Generator,
    *,
    undecided_keys: tuple[str, ...] | None = None,
) -> Work3Chromosome:
    """利用静态 DAG 关键度/工期/基准偏移构造高质量热启动染色体（逆序优先级编码）。"""
    state = proxy.state_readonly
    keys = collect_undecided_keys(state) if undecided_keys is None else undecided_keys
    n_u = len(keys)
    max_w = max_station_worker_width(state)
    if n_u == 0:
        return make_random_chromosome(proxy, rng, undecided_keys=keys)

    cp_tails = np.asarray(
        [proxy.static_cache.remaining_cp_work.get(k, 0.0) for k in keys], dtype=float
    )
    durs = np.asarray(
        [float(state.tasks[k].standard_duration or state.tasks[k].duration) for k in keys],
        dtype=float,
    )
    offsets = np.asarray(
        [float(state.tasks[k].in_station_offset) for k in keys], dtype=float
    )

    def _norm(arr: np.ndarray) -> np.ndarray:
        lo, hi = float(arr.min()), float(arr.max())
        return np.zeros_like(arr) if hi - lo < 1e-12 else (arr - lo) / (hi - lo)

    if kind == "mwkr":
        prio = _norm(cp_tails)
    elif kind == "spt":
        prio = 1.0 - _norm(durs)
    elif kind == "edd":
        prio = 1.0 - _norm(offsets + durs)
    elif kind == "lpt":
        prio = _norm(durs)
    else:
        prio = rng.random(n_u)

    worker_bias = rng.normal(0.0, 0.05, size=(n_u, max_w))
    station_pos_maps = {
        int(s_id): {int(w): idx for idx, w in enumerate(ws)}
        for s_id, ws in state.station_worker_bindings.items()
    }
    for i, k in enumerate(keys):
        t = state.tasks[k]
        pmap = station_pos_maps.get(int(t.current_station), {})
        for w in t.base_team:
            if int(w) in pmap:
                worker_bias[i, pmap[int(w)]] += 0.6

    postpone_gene = rng.uniform(0.0, 0.2, size=n_u)
    align_gene = np.zeros(n_u, dtype=np.int8)
    return Work3Chromosome(
        undecided_keys=keys,
        task_prio=np.clip(prio, 0.0, 1.0),
        postpone_gene=postpone_gene,
        worker_bias=np.clip(worker_bias, -1.0, 1.0),
        align_gene=align_gene,
    )


class Work3FeasibilityPreservingDecoder:
    """工作三纯 Python 零泄露可行性保持解码器（跳过 GNN/PyTorch 构造）。"""

    def __init__(self, max_steps_guard: int = 10000) -> None:
        self.max_steps_guard = int(max_steps_guard)

    def decode(
        self,
        proxy: VisibleOnlyEnvProxy,
        chrom: Work3Chromosome,
    ) -> tuple[float, list[dict[str, Any]]]:
        """在剥离未来扰动的克隆环境上闭环解码并计算真实 WORK3_OFFICIAL_WEIGHTS 目标 J。"""
        sim_env = proxy.clone_visible_only()
        key_to_idx = {k: i for i, k in enumerate(chrom.undecided_keys)}
        station_pos_maps = {
            int(s_id): {int(w): idx for idx, w in enumerate(ws)}
            for s_id, ws in sim_env.state.station_worker_bindings.items()
        }
        actions: list[dict[str, Any]] = []
        steps = 0

        while not sim_env._check_terminated() and steps < self.max_steps_guard:
            steps += 1
            cands = sim_env.get_action_candidates_with_masks()
            if not cands:
                act: dict[str, Any] = {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}
            else:
                best_task, (can_res, can_post) = max(
                    cands,
                    key=lambda item: (
                        float(chrom.task_prio[key_to_idx[item[0].task_key]])
                        if item[0].task_key in key_to_idx
                        else 0.0,
                        item[0].task_key,
                    ),
                )
                idx = key_to_idx.get(best_task.task_key, -1)
                want_post = idx >= 0 and float(chrom.postpone_gene[idx]) > 0.85
                if can_post and (not can_res or want_post):
                    act = {"task_key": best_task.task_key, "branch": ActionBranch.POSTPONE}
                else:
                    elig = sim_env.valid_team_completion_workers(best_task, ())
                    assert len(elig) >= int(best_task.demand), f"工序 {best_task.task_key} 候选工人不足"
                    pmap = station_pos_maps.get(int(best_task.current_station), {})
                    if idx >= 0:
                        bias_row = chrom.worker_bias[idx]
                        elig_sorted = sorted(
                            elig,
                            key=lambda w: (
                                float(bias_row[pmap[int(w)]]) if int(w) in pmap else 0.0,
                                float(sim_env.worker_efficiencies.get(int(w), 1.0)),
                                -int(w),
                            ),
                            reverse=True,
                        )
                        align = int(chrom.align_gene[idx])
                    else:
                        elig_sorted = sorted(
                            elig,
                            key=lambda w: (float(sim_env.worker_efficiencies.get(int(w), 1.0)), -int(w)),
                            reverse=True,
                        )
                        align = 0
                    team = tuple(int(w) for w in elig_sorted[: int(best_task.demand)])
                    act = {
                        "task_key": best_task.task_key,
                        "branch": ActionBranch.STATION_EXECUTE,
                        "team": team,
                        "align": align,
                    }

            _, _, terminated, truncated, _ = sim_env.step(act)
            actions.append(act)
            if terminated or truncated:
                break

        if not sim_env._check_terminated():
            return float("inf"), actions
        j_val = float(
            evaluate_trajectory_objective(sim_env, weights=sim_env.weights).j_total
        )
        return j_val, actions


class RollingMetaheuristicBase:
    """滚动零泄露元启发式策略基类（支持 50s 等时档 / 300s 宽松档与安全回退）。"""

    name: str = "MetaBase"
    category = "metaheuristic"
    deterministic_rule = False

    def __init__(self, *, budget_tier: str = "iso_time", name: str | None = None) -> None:
        cfg = load_baselines_config("metaheuristics")
        self.cfg = cfg
        self.budget_tier = str(budget_tier)
        if budget_tier == "iso_time":
            self.total_budget_sec = float(cfg.budgets.iso_time_sec)
        elif budget_tier == "relaxed":
            self.total_budget_sec = float(cfg.budgets.relaxed_sec)
        else:
            raise ValueError(f"未知元启发式预算档: {budget_tier!r}")
        self.safety_buffer_sec = float(cfg.budgets.safety_buffer_sec)
        self.replan_on_disturbance = bool(cfg.budgets.replan_on_disturbance)
        self.replan_on_transfer = bool(cfg.budgets.replan_on_transfer)
        if name is not None:
            self.name = name
        else:
            self.name = f"{self.name}({budget_tier})"

        self.decoder = Work3FeasibilityPreservingDecoder()
        self.rng = np.random.default_rng(43)
        self._ep_start_wall: float = 0.0
        self._initialized: bool = False
        self._last_cycle: int = -1
        self._last_cum_hits: int = -1
        self._action_queue: list[dict[str, Any]] = []

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        del proxy
        self.rng = np.random.default_rng(int(seed) + 777)
        if time_budget_sec is not None:
            self.total_budget_sec = float(time_budget_sec)
        self._ep_start_wall = perf_counter()
        self._initialized = False
        self._last_cycle = -1
        self._last_cum_hits = -1
        self._action_queue.clear()

    def _call_deadline(self, proxy: VisibleOnlyEnvProxy) -> float:
        elapsed = perf_counter() - self._ep_start_wall
        eff_buf = min(self.safety_buffer_sec, 0.1 * self.total_budget_sec)
        remain = max(0.0, self.total_budget_sec - eff_buf - elapsed)
        if remain <= 0.0:
            return perf_counter()
        rem_cycles = max(1, (proxy.num_aircraft + proxy.num_stations - 1) - proxy.current_cycle + 1)
        return perf_counter() + max(0.05, remain / rem_cycles)

    def _should_replan(self, proxy: VisibleOnlyEnvProxy) -> bool:
        state = proxy.state_readonly
        cur_c = int(state.current_cycle)
        cur_h = int(state.cumulative_material_delays_hit)
        if not self._initialized:
            self._initialized = True
            self._last_cycle = cur_c
            self._last_cum_hits = cur_h
            return True
        hit_new = cur_h > self._last_cum_hits
        cyc_new = cur_c > self._last_cycle
        self._last_cycle = cur_c
        self._last_cum_hits = cur_h
        return (self.replan_on_disturbance and hit_new) or (
            self.replan_on_transfer and cyc_new
        ) or (not self._action_queue)

    def _search(self, proxy: VisibleOnlyEnvProxy, deadline: float) -> list[dict[str, Any]]:
        raise NotImplementedError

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

        need_replan = self._should_replan(proxy)
        if need_replan:
            deadline = self._call_deadline(proxy)
            if not self._action_queue or deadline > perf_counter():
                self._action_queue = list(self._search(proxy, deadline))

        cand_map = {t.task_key: mask for t, mask in cands}
        for idx, act in enumerate(self._action_queue):
            br = act.get("branch")
            if br == ActionBranch.ADVANCE_TO_NEXT_EVENT:
                if proxy.advance_available():
                    self._action_queue.pop(idx)
                    return act, PolicyDecisionMeta(decision_wall_sec=float(perf_counter() - t0))
                continue
            tk = act.get("task_key")
            if tk in cand_map:
                if (br == ActionBranch.STATION_EXECUTE and cand_map[tk][0]) or (
                    br == ActionBranch.POSTPONE and cand_map[tk][1]
                ):
                    self._action_queue.pop(idx)
                    return act, PolicyDecisionMeta(decision_wall_sec=float(perf_counter() - t0))

        # 序列无法匹配当前合法掩码或预算已耗尽时，解码一次 MWKR 热启动并保留后续完整动作队列
        fallback_chrom = make_seeded_chromosome(proxy, "mwkr", self.rng)
        _, fallback_actions = self.decoder.decode(proxy, fallback_chrom)
        self._action_queue = list(fallback_actions)
        for idx, act in enumerate(self._action_queue):
            br = act.get("branch")
            if br == ActionBranch.ADVANCE_TO_NEXT_EVENT and proxy.advance_available():
                self._action_queue.pop(idx)
                return act, PolicyDecisionMeta(
                    decision_wall_sec=float(perf_counter() - t0), fallback_triggered=True
                )
            tk = act.get("task_key")
            if tk in cand_map and (
                (br == ActionBranch.STATION_EXECUTE and cand_map[tk][0])
                or (br == ActionBranch.POSTPONE and cand_map[tk][1])
            ):
                self._action_queue.pop(idx)
                return act, PolicyDecisionMeta(
                    decision_wall_sec=float(perf_counter() - t0), fallback_triggered=True
                )

        # 绝对兜底：取首个合法候选留站（按需求选前 m 个工人）或后移
        task0, (can_res, can_post) = cands[0]
        if can_res:
            elig = proxy.valid_team_workers(task0.task_key, ())
            return {
                "task_key": task0.task_key,
                "branch": ActionBranch.STATION_EXECUTE,
                "team": tuple(elig[: int(task0.demand)]),
                "align": 0,
            }, PolicyDecisionMeta(decision_wall_sec=float(perf_counter() - t0), fallback_triggered=True)
        return {"task_key": task0.task_key, "branch": ActionBranch.POSTPONE}, PolicyDecisionMeta(
            decision_wall_sec=float(perf_counter() - t0), fallback_triggered=True
        )
