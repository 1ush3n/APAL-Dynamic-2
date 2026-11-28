"""C43-Lookahead 非预知 1-step Top-K 前瞻对照策略（P0-3 修复版）。

核心规则：
1. 所有前瞻仿真严格在 proxy.clone_visible_only() 沙盒上展开，严禁接触任何未触发未来事件；
2. 不确定性触发门控（读取 drl_two_stage.yaml）：仅当合法候选班组 Top-2 概率差 < team_uncertainty_gap，
   或 POSTPONE/ADVANCE 概率处于 [postpone_prob_low, postpone_prob_high] 犹豫区间（或贪心动作直接提议 POSTPONE）
   时才触发 K 路有限前瞻；其余高确定性步骤直接返回 HIGH_CONFIDENCE_SKIP，不浪费预算；
3. 所有候选班组统一复用 enumerate_candidate_teams_bounded 构造，100% 通过工作三原生合法掩码校验。
"""
from __future__ import annotations

import math
from time import perf_counter
from typing import Any

import torch

from apal.baselines_work3.protocol import (
    PolicyCategory,
    PolicyDecisionMeta,
    load_baselines_config,
)
from apal.baselines_work3.rules.classic_rules import enumerate_candidate_teams_bounded
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch


def _action_signature(act: dict[str, Any]) -> tuple[Any, ...]:
    branch = int(act["branch"])
    tkey = str(act.get("task_key", ""))
    team = tuple(int(w) for w in act.get("team", ()))
    align = int(act.get("align", 0))
    return (branch, tkey, team, align)


class C43LookaheadPolicy:
    """冻结 C43 骨干配合不确定性门控的可见沙盒 Top-K 有限前瞻策略。"""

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
        self.team_uncertainty_gap = float(cfg.team_uncertainty_gap)
        self.postpone_prob_low = float(cfg.postpone_prob_low)
        self.postpone_prob_high = float(cfg.postpone_prob_high)
        self.name = f"C43-Lookahead-{self.tier}"

        self._ep_t0: float = 0.0
        self._ep_budget_sec: float = self.default_budget_sec
        self.last_status: str = ""
        self.high_confidence_skips: int = 0
        self.lookahead_triggers: int = 0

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
        self.last_status = ""
        self.high_confidence_skips = 0
        self.lookahead_triggers = 0

    def _c43_greedy_with_record(
        self, proxy: VisibleOnlyEnvProxy
    ) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        snap = proxy.build_model_snapshot(self.actor, allow_postpone=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            action, _, _, rec = self.actor.select_snapshot(snap, deterministic=True)
        assert action is not None and rec is not None
        return snap, action, rec

    def _c43_greedy_action(self, proxy: VisibleOnlyEnvProxy) -> dict[str, Any]:
        _, action, _ = self._c43_greedy_with_record(proxy)
        return action

    def _assess_uncertainty(
        self,
        proxy: VisibleOnlyEnvProxy,
        snap: Any,
        greedy_act: dict[str, Any],
        sample_rec: dict[str, Any],
    ) -> tuple[bool, list[tuple[int, ...]]]:
        """判断当前决策点是否触发不确定性前瞻，并顺带返回已枚举的合法班组列表。"""
        branch_id = int(greedy_act["branch"])
        if branch_id == int(ActionBranch.ADVANCE_TO_NEXT_EVENT):
            p_adv = float(sample_rec.get("prob_advance", 0.0))
            uncertain = bool(
                sample_rec.get("advance_available", False)
                and self.postpone_prob_low <= p_adv <= self.postpone_prob_high
            )
            return uncertain, []

        if branch_id == int(ActionBranch.POSTPONE):
            return True, []

        # STATION_EXECUTE 分支：评估 POSTPONE 犹豫度与 Top-2 合法班组后验概率差
        tkey = str(greedy_act["task_key"])
        raw_cands = proxy.get_candidates_with_masks()
        target_state = None
        can_post = False
        for ts, (_, cp) in raw_cands:
            if ts.task_key == tkey:
                target_state = ts
                can_post = bool(cp)
                break

        legal_teams: list[tuple[int, ...]] = []
        if target_state is not None:
            legal_teams = enumerate_candidate_teams_bounded(
                proxy,
                target_state,
                proxy.state_readonly,
                limit=max(self.top_k + 2, 6),
            )
            greedy_team = tuple(sorted(int(w) for w in greedy_act.get("team", ())))
            if greedy_team and greedy_team not in legal_teams:
                legal_teams = [greedy_team, *legal_teams]

        postpone_uncertain = False
        if can_post:
            device = next(self.actor.parameters()).device
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
                _, _, _, comps = self.actor.evaluate_action_log_probs(
                    torch.zeros((1, 32), device=device),
                    torch.zeros((1, 2), device=device),
                    [sample_rec],
                    return_components=True,
                )
            if comps and "branch" in comps[0]:
                prob_stay = math.exp(float(comps[0]["branch"].item()))
                prob_post = max(0.0, min(1.0, 1.0 - prob_stay))
                postpone_uncertain = self.postpone_prob_low <= prob_post <= self.postpone_prob_high

        team_uncertain = False
        if len(legal_teams) >= 2:
            team_lps: list[float] = []
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
                for team in legal_teams:
                    _, lp, _, _ = self.actor.select_snapshot(
                        snap,
                        deterministic=True,
                        teacher_action={
                            "task_key": tkey,
                            "branch": ActionBranch.STATION_EXECUTE,
                            "team": team,
                            "align": 0,
                        },
                    )
                    team_lps.append(float(lp))
            probs = torch.softmax(torch.tensor(team_lps, dtype=torch.float64), dim=0)
            probs_sorted, _ = torch.sort(probs, descending=True)
            team_gap = float((probs_sorted[0] - probs_sorted[1]).item())
            team_uncertain = team_gap < self.team_uncertainty_gap

        return bool(postpone_uncertain or team_uncertain), legal_teams

    def _build_diverse_candidates(
        self,
        proxy: VisibleOnlyEnvProxy,
        greedy_act: dict[str, Any],
        pre_legal_teams: list[tuple[int, ...]] | None = None,
    ) -> list[dict[str, Any]]:
        """构造至多 Top-K 路物理合法候选动作（统一经 enumerate_candidate_teams_bounded 校验）。"""
        candidates: list[dict[str, Any]] = [greedy_act]
        seen = {_action_signature(greedy_act)}

        raw_cands = proxy.get_candidates_with_masks()
        if int(greedy_act["branch"]) == int(ActionBranch.STATION_EXECUTE):
            tkey = str(greedy_act["task_key"])
            for tstate, (can_exec, can_post) in raw_cands:
                if tstate.task_key == tkey and can_exec:
                    teams = (
                        list(pre_legal_teams)
                        if pre_legal_teams
                        else enumerate_candidate_teams_bounded(
                            proxy,
                            tstate,
                            proxy.state_readonly,
                            limit=max(self.top_k + 2, 6),
                        )
                    )
                    for team in teams:
                        cand = {
                            "task_key": tkey,
                            "branch": ActionBranch.STATION_EXECUTE,
                            "team": tuple(sorted(int(w) for w in team)),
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

        for tstate, (can_exec, can_post) in raw_cands:
            if len(candidates) >= self.top_k:
                break
            if can_exec:
                teams = enumerate_candidate_teams_bounded(
                    proxy,
                    tstate,
                    proxy.state_readonly,
                    limit=2,
                )
                if teams:
                    cand = {
                        "task_key": tstate.task_key,
                        "branch": ActionBranch.STATION_EXECUTE,
                        "team": teams[0],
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
        snap, greedy_act, sample_rec = self._c43_greedy_with_record(proxy)
        uncertain, pre_legal_teams = self._assess_uncertainty(proxy, snap, greedy_act, sample_rec)

        if not uncertain:
            self.last_status = "HIGH_CONFIDENCE_SKIP"
            self.high_confidence_skips += 1
            return greedy_act, PolicyDecisionMeta(
                decision_wall_sec=float(perf_counter() - t0),
                solver_status="HIGH_CONFIDENCE_SKIP",
            )

        elapsed_ep = perf_counter() - self._ep_t0
        if elapsed_ep >= self._ep_budget_sec:
            self.last_status = "BUDGET_FALLBACK"
            return greedy_act, PolicyDecisionMeta(
                decision_wall_sec=float(perf_counter() - t0),
                fallback_triggered=True,
                solver_status="BUDGET_FALLBACK",
            )

        candidates = self._build_diverse_candidates(proxy, greedy_act, pre_legal_teams=pre_legal_teams)
        if len(candidates) <= 1:
            self.last_status = "SINGLE_CANDIDATE"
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

        status = "LOOKAHEAD_OK" if evaluated > 0 else "BUDGET_FALLBACK"
        self.last_status = status
        if evaluated > 0:
            self.lookahead_triggers += 1
        return best_act, PolicyDecisionMeta(
            decision_wall_sec=float(perf_counter() - t0),
            fallback_triggered=(evaluated == 0),
            solver_status=status,
        )
