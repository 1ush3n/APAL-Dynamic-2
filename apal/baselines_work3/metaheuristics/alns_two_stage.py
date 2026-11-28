"""T2 强基线 Two-Stage ALNS（MWKR-LWR/NoReschedule 热启动 + 4 破坏 3 修复 + 自适应轮盘赌）。"""
from __future__ import annotations

import math
from time import perf_counter
from typing import Any

import numpy as np

from apal.baselines_work3.metaheuristics.decoder import (
    RollingMetaheuristicBase,
    Work3Chromosome,
    make_seeded_chromosome,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy


class TwoStageALNSPolicy(RollingMetaheuristicBase):
    """两阶段自适应大邻域搜索（Two-Stage ALNS，对标 Applied Sciences 2022 / LNS 2023）。"""

    name = "Two-Stage-ALNS"

    def __init__(self, *, budget_tier: str = "iso_time", name: str | None = None) -> None:
        super().__init__(budget_tier=budget_tier, name=name)
        a_cfg = self.cfg.alns
        self.d_min = float(a_cfg.destroy_min_ratio)
        self.d_max = float(a_cfg.destroy_max_ratio)
        self.seg_len = int(a_cfg.segment_length)
        self.rho = float(a_cfg.reaction_factor)
        self.s_best = float(a_cfg.score_best)
        self.s_imp = float(a_cfg.score_improve)
        self.s_acc = float(a_cfg.score_accept)
        self.t0_sa = float(a_cfg.sa_init_temp)
        self.cooling = float(a_cfg.sa_cooling)
        self.t_min = float(a_cfg.sa_min_temp)
        self.destroy_weights = np.ones(4, dtype=np.float64)
        self.repair_weights = np.ones(3, dtype=np.float64)
        self.weight_history: list[tuple[list[float], list[float]]] = []

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        super().reset_episode(proxy, seed=seed, time_budget_sec=time_budget_sec)
        self.destroy_weights = np.ones(4, dtype=np.float64)
        self.repair_weights = np.ones(3, dtype=np.float64)
        self.weight_history.clear()

    def _destroy(self, chrom: Work3Chromosome, op_idx: int, proxy: VisibleOnlyEnvProxy) -> tuple[Work3Chromosome, np.ndarray]:
        child = chrom.clone()
        n_u = len(child.undecided_keys)
        if n_u == 0:
            return child, np.empty(0, dtype=np.int64)
        ratio = float(self.rng.uniform(self.d_min, self.d_max))
        cnt = max(1, min(n_u, int(math.ceil(n_u * ratio))))

        state = proxy.state_readonly
        if op_idx == 0:
            # D1: 均匀随机破坏
            picked = self.rng.choice(n_u, size=cnt, replace=False)
        elif op_idx == 1:
            # D2: 关键路径与延迟工序定向破坏
            scores = np.asarray(
                [proxy.static_cache.remaining_cp_work.get(k, 1.0) + max(0.0, state.tasks[k].material_ready_time - state.current_time)
                 for k in child.undecided_keys],
                dtype=float,
            )
            p = (scores - scores.min()) + 1e-3
            picked = self.rng.choice(n_u, size=cnt, replace=False, p=p / p.sum())
        elif op_idx == 2:
            # D3: 瓶颈站位簇破坏（同站工序集中松弛）
            st = int(self.rng.integers(0, proxy.num_stations))
            same_st = [i for i, k in enumerate(child.undecided_keys) if state.tasks[k].current_station == st]
            if len(same_st) >= cnt:
                picked = self.rng.choice(same_st, size=cnt, replace=False)
            else:
                picked = self.rng.choice(n_u, size=cnt, replace=False)
        else:
            # D4: 多人协同与高后移风险工序破坏
            scores = np.asarray(
                [float(state.tasks[k].demand) + 2.0 * float(state.tasks[k].postpone_count) for k in child.undecided_keys],
                dtype=float,
            )
            p = scores + 1e-3
            picked = self.rng.choice(n_u, size=cnt, replace=False, p=p / p.sum())
        return child, np.asarray(picked, dtype=np.int64)

    def _repair(self, chrom: Work3Chromosome, picked: np.ndarray, op_idx: int, proxy: VisibleOnlyEnvProxy) -> Work3Chromosome:
        if picked.size == 0:
            return chrom
        state = proxy.state_readonly
        if op_idx == 0:
            # R1: 关键路径启发式重排修复
            cp = np.asarray(
                [proxy.static_cache.remaining_cp_work.get(chrom.undecided_keys[i], 0.0) for i in picked],
                dtype=float,
            )
            lo, hi = float(cp.min()), float(cp.max())
            norm_cp = np.zeros_like(cp) if hi - lo < 1e-12 else (cp - lo) / (hi - lo)
            chrom.task_prio[picked] = np.clip(norm_cp + self.rng.normal(0.0, 0.12, size=len(picked)), 0.0, 1.0)
        elif op_idx == 1:
            # R2: 班组重选与负荷均衡探索修复
            chrom.worker_bias[picked] = np.clip(
                chrom.worker_bias[picked] + self.rng.normal(0.0, 0.35, size=(len(picked), chrom.worker_bias.shape[1])),
                -1.0,
                1.0,
            )
        else:
            # R3: 基准稳定性回归修复（向基准团队与对齐回归）
            station_pos_maps = {
                int(s_id): {int(w): idx for idx, w in enumerate(ws)}
                for s_id, ws in state.station_worker_bindings.items()
            }
            for i in picked:
                t = state.tasks[chrom.undecided_keys[int(i)]]
                pmap = station_pos_maps.get(int(t.current_station), {})
                chrom.worker_bias[int(i)] *= 0.5
                for w in t.base_team:
                    if int(w) in pmap:
                        chrom.worker_bias[int(i), pmap[int(w)]] = 0.85
                chrom.align_gene[int(i)] = 1 if self.rng.random() < 0.5 else 0
                chrom.postpone_gene[int(i)] = 0.1
        return chrom

    def _roulette(self, weights: np.ndarray) -> int:
        probs = weights / float(weights.sum())
        return int(self.rng.choice(len(weights), p=probs))

    def _search(self, proxy: VisibleOnlyEnvProxy, deadline: float) -> list[dict[str, Any]]:
        # Stage 1：高质量规则热启动（MWKR-LWR vs EDD 择优）
        c_mwkr = make_seeded_chromosome(proxy, "mwkr", self.rng)
        c_edd = make_seeded_chromosome(proxy, "edd", self.rng)
        j_mwkr, a_mwkr = self.decoder.decode(proxy, c_mwkr)
        j_edd, a_edd = self.decoder.decode(proxy, c_edd)
        if j_edd < j_mwkr:
            cur, cur_j, best_actions = c_edd, j_edd, a_edd
        else:
            cur, cur_j, best_actions = c_mwkr, j_mwkr, a_mwkr
        best_j = cur_j

        d_scores = np.zeros(4, dtype=np.float64)
        d_uses = np.zeros(4, dtype=np.float64)
        r_scores = np.zeros(3, dtype=np.float64)
        r_uses = np.zeros(3, dtype=np.float64)
        temp = self.t0_sa
        it = 0

        while perf_counter() < deadline:
            it += 1
            d_idx = self._roulette(self.destroy_weights)
            r_idx = self._roulette(self.repair_weights)
            d_uses[d_idx] += 1.0
            r_uses[r_idx] += 1.0

            cand, picked = self._destroy(cur, d_idx, proxy)
            cand = self._repair(cand, picked, r_idx, proxy)
            cand_j, cand_acts = self.decoder.decode(proxy, cand)

            reward_pts = 0.0
            if cand_j < best_j - 1e-9:
                best_j = cand_j
                best_actions = cand_acts
                cur, cur_j = cand, cand_j
                reward_pts = self.s_best
            elif cand_j < cur_j - 1e-9:
                cur, cur_j = cand, cand_j
                reward_pts = self.s_imp
            elif math.isfinite(cand_j) and self.rng.random() < math.exp(-(cand_j - cur_j) / max(1e-9, temp)):
                cur, cur_j = cand, cand_j
                reward_pts = self.s_acc

            d_scores[d_idx] += reward_pts
            r_scores[r_idx] += reward_pts
            temp = max(self.t_min, temp * self.cooling)

            if it % self.seg_len == 0:
                for i in range(4):
                    if d_uses[i] > 0:
                        self.destroy_weights[i] = max(
                            0.1, (1.0 - self.rho) * self.destroy_weights[i] + self.rho * (d_scores[i] / d_uses[i])
                        )
                for j in range(3):
                    if r_uses[j] > 0:
                        self.repair_weights[j] = max(
                            0.1, (1.0 - self.rho) * self.repair_weights[j] + self.rho * (r_scores[j] / r_uses[j])
                        )
                self.weight_history.append((self.destroy_weights.tolist(), self.repair_weights.tolist()))
                d_scores.fill(0.0); d_uses.fill(0.0)
                r_scores.fill(0.0); r_uses.fill(0.0)
        return best_actions
