"""C43-Lookahead 非预知 1-step Top-K 前瞻对照策略。

核心规则：
1. 所有前瞻仿真严格在 proxy.clone_visible_only() 沙盒上展开，严禁接触任何未触发未来事件；
2. 仅在前置主策略存在明显不确定性（如高概率延迟或可替班组切换空间）时触发 K 路有限前瞻；
3. 超时自动触发 fallback，回退至冻结 C43 原始确定性动作并精确累加 fallback_count。
"""
from __future__ import annotations

from itertools import combinations
from time import perf_counter
from typing import Any

import torch

from apal.baselines_work3.protocol import (
    PolicyCategory,
    PolicyDecisionMeta,
    load_baselines_config,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch


def _action_signature(act: dict[str, Any]) -> tuple[Any, ...]:
    branch = int(act["branch"])
    tkey = str(act.get("task_key", ""))
    team = tuple(int(w) for w in act.get("team", ()))
    align = int(act.get("align", 0))
    return (branch, tkey, team, align)


class C43LookaheadPolicy:
    """冻结 C43 骨干配合可见沙盒 Top-K 有限前瞻策略。"""

    category: PolicyCategory = "frozen_c43_adapter"
    deterministic_rule: bool = False

    def __init__(
        self,
        *,
        actor: Any,
        tier: str = "iso_time",
        top_k: int | None = None,
        rollout_horizon_steps: int | None = None,
        budget_sec_override: float | None = None,
    ) -> None:
        cfg = load_baselines_config("drl_two_stage").stage5.lookahead
        self.actor = actor
        self.actor.eval()
        self.tier = str(tier)
        if top_k is not None:
            self.top_k = int(top_k)
        elif self.tier == "relaxed":
            self.top_k = int(cfg.relaxed_k)
        else:
            self.top_k = int(cfg.iso_time_k)
        self.rollout_horizon = int(
            cfg.rollout_horizon_steps if rollout_horizon_steps is None else rollout_horizon_steps
        )
        default_budget = (
            float(cfg.relaxed_budget_sec) if self.tier == "relaxed" else float(cfg.iso_time_budget_sec)
        )
        self.default_budget_sec = float(
            default_budget if budget_sec_override is None else budget_sec_override
        )
        self.name = f"C43-Lookahead-{self.tier}"

        self._ep_t0: float = 0.0
        self._ep_budget_sec: float = self.default_budget_sec

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        del proxy, seed
        self.actor.eval()
        self._ep_t0 = perf_counter()
        self._ep_budget_sec = float(
            self.default_budget_sec if time_budget_sec is None else time_budget_sec
        )

    def _c43_greedy_action(self, proxy: VisibleOnlyEnvProxy) -> dict[str, Any]:
        device = next(self.actor.parameters()).device
        snap = proxy.build_model_snapshot(self.actor, allow_postpone=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            action, _, _, _ = self.actor.select_snapshot(snap, deterministic=True)
        assert action is not None and device is not None
        return action

    def _build_diverse_candidates(
        self,
        proxy: VisibleOnlyEnvProxy,
        greedy_act: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """构造至多 Top-K 路物理合法候选动作（以 C43 贪心解为首要保底分支）。"""
        candidates: list[dict[str, Any]] = [greedy_act]
        seen = {_action_signature(greedy_act)}

        raw_cands = proxy.get_candidates_with_masks()
        # 若贪心动作是执行且同工序存在可替代合法班组，加入有限组合分支
        if int(greedy_act["branch"]) == int(ActionBranch.STATION_EXECUTE):
            tkey = str(greedy_act["task_key"])
            for tstate, (can_exec, can_post) in raw_cands:
                if tstate.task_key == tkey and can_exec:
                    elig = proxy.valid_team_workers(tkey, prefix=(), station_id=tstate.current_station)
                    pool = elig[: min(len(elig), int(tstate.demand) + 3)]
                    for comb in combinations(pool, int(tstate.demand)):
                        cand = {
                            "task_key": tkey,
                            "branch": ActionBranch.STATION_EXECUTE,
                            "team": tuple(sorted(int(w) for w in comb)),
                            "align": 0,
                        }
                        sig = _action_signature(cand)
                        if sig not in seen:
                            seen.add(sig)
                            candidates.append(cand)
                            if len(candidates) >= self.top_k:
                                return candidates
                    if can_post:
                        cand_post = {"task_key": tkey, "branch": ActionBranch.POSTPONE}
                        if _action_signature(cand_post) not in seen:
                            seen.add(_action_signature(cand_post))
                            candidates.append(cand_post)
                    break

        # 补充其他候选可执行任务或推进时间线动作
        for tstate, (can_exec, can_post) in raw_cands:
            if len(candidates) >= self.top_k:
                break
            if can_exec:
                team = self._greedy_team(proxy, tstate.task_key, tstate.demand, tstate.current_station)
                if team is not None:
                    cand = {
                        "task_key": tstate.task_key,
                        "branch": ActionBranch.STATION_EXECUTE,
                        "team": team,
                        "align": 0,
                    }
                    sig = _action_signature(cand)
                    if sig not in seen:
                        seen.add(sig)
                        candidates.append(cand)
            if len(candidates) < self.top_k and can_post:
                cand_post = {"task_key": tstate.task_key, "branch": ActionBranch.POSTPONE}
                sig = _action_signature(cand_post)
                if sig not in seen:
                    seen.add(sig)
                    candidates.append(cand_post)

        if len(candidates) < self.top_k and proxy.advance_available():
            cand_adv = {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}
            if _action_signature(cand_adv) not in seen:
                candidates.append(cand_adv)

        return candidates[: self.top_k]

    @staticmethod
    def _greedy_team(
        proxy: VisibleOnlyEnvProxy,
        task_key: str,
        demand: int,
        station_id: int,
    ) -> tuple[int, ...] | None:
        prefix: tuple[int, ...] = ()
        for _ in range(int(demand)):
            avail = proxy.valid_team_workers(task_key, prefix=prefix, station_id=station_id)
            if not avail:
                return None
            prefix = tuple(sorted((*prefix, int(avail[0]))))
        return prefix if len(prefix) == int(demand) else None

    def _rollout_candidate_cost(
        self,
        proxy: VisibleOnlyEnvProxy,
        first_action: dict[str, Any],
    ) -> float:
        """在完全去除未来干扰事件的可见沙盒副本上展开有限步 C43 前瞻评估。"""
        sim_env = proxy.clone_visible_only()
        sim_proxy = VisibleOnlyEnvProxy(sim_env, static_cache=proxy.static_cache)
        base_cost = float(sim_env.cumulative_cost)

        _, _, terminated, truncated, _ = sim_env.step(first_action)
        steps = 0
        while not (terminated or truncated) and steps < self.rollout_horizon:
            act = self._c43_greedy_action(sim_proxy)
            _, _, terminated, truncated, _ = sim_env.step(act)
            steps += 1
        return float(sim_env.cumulative_cost) - base_cost

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        t0 = perf_counter()
        greedy_act = self._c43_greedy_action(proxy)

        elapsed_ep = perf_counter() - self._ep_t0
        if elapsed_ep >= self._ep_budget_sec:
            return greedy_act, PolicyDecisionMeta(
                decision_wall_sec=float(perf_counter() - t0),
                fallback_triggered=True,
                solver_status="BUDGET_FALLBACK",
            )

        candidates = self._build_diverse_candidates(proxy, greedy_act)
        if len(candidates) <= 1:
            return greedy_act, PolicyDecisionMeta(
                decision_wall_sec=float(perf_counter() - t0),
                solver_status="SINGLE_CANDIDATE",
            )

        best_act = greedy_act
        best_cost = float("inf")
        evaluated = 0
        for cand in candidates:
            if (perf_counter() - self._ep_t0) >= self._ep_budget_sec:
                break
            c = self._rollout_candidate_cost(proxy, cand)
            evaluated += 1
            if c < best_cost - 1e-9:
                best_cost = c
                best_act = cand

        return best_act, PolicyDecisionMeta(
            decision_wall_sec=float(perf_counter() - t0),
            fallback_triggered=(evaluated == 0),
            solver_status="LOOKAHEAD_OK" if evaluated > 0 else "BUDGET_FALLBACK",
        )
