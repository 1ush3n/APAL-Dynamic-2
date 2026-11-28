"""校准旧 4 大元启发式基线：GA-Work3 / SA-Work3 / IG-Work3 / Beam-Work3。"""
from __future__ import annotations

import math
from time import perf_counter
from typing import Any

import numpy as np

from apal.baselines_work3.metaheuristics.decoder import (
    RollingMetaheuristicBase,
    Work3Chromosome,
    make_random_chromosome,
    make_seeded_chromosome,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy


def _mutate_chrom(
    chrom: Work3Chromosome,
    rng: np.random.Generator,
    *,
    rate: float = 0.10,
    sigma: float = 0.20,
) -> Work3Chromosome:
    child = chrom.clone()
    n_u = len(child.undecided_keys)
    if n_u == 0:
        return child
    t_mask = rng.random(n_u) < rate
    if not t_mask.any():
        t_mask[int(rng.integers(0, n_u))] = True
    child.task_prio[t_mask] = np.clip(
        child.task_prio[t_mask] + rng.normal(0.0, sigma, size=int(t_mask.sum())), 0.0, 1.0
    )
    w_mask = rng.random(child.worker_bias.shape) < (rate * 0.5)
    child.worker_bias[w_mask] = np.clip(
        child.worker_bias[w_mask] + rng.normal(0.0, sigma, size=int(w_mask.sum())), -1.0, 1.0
    )
    p_mask = rng.random(n_u) < (rate * 0.25)
    child.postpone_gene[p_mask] = rng.random(int(p_mask.sum()))
    a_mask = rng.random(n_u) < (rate * 0.3)
    child.align_gene[a_mask] = 1 - child.align_gene[a_mask]
    return child


class GAWork3Policy(RollingMetaheuristicBase):
    """遗传算法（GA-Work3）：锦标赛选择 + 均匀交叉 + 高斯变异 + 精英保留。"""

    name = "GA-Work3"

    def _crossover(self, p1: Work3Chromosome, p2: Work3Chromosome) -> tuple[Work3Chromosome, Work3Chromosome]:
        c1, c2 = p1.clone(), p2.clone()
        n_u = len(c1.undecided_keys)
        if n_u == 0:
            return c1, c2
        swap = self.rng.random(n_u) < 0.5
        c1.task_prio[swap], c2.task_prio[swap] = p2.task_prio[swap], p1.task_prio[swap]
        c1.postpone_gene[swap], c2.postpone_gene[swap] = p2.postpone_gene[swap], p1.postpone_gene[swap]
        c1.align_gene[swap], c2.align_gene[swap] = p2.align_gene[swap], p1.align_gene[swap]
        w_swap = self.rng.random(c1.worker_bias.shape) < 0.5
        c1.worker_bias[w_swap], c2.worker_bias[w_swap] = p2.worker_bias[w_swap], p1.worker_bias[w_swap]
        return c1, c2

    def _search(self, proxy: VisibleOnlyEnvProxy, deadline: float) -> list[dict[str, Any]]:
        ga_cfg = self.cfg.ga
        pop_size = int(ga_cfg.pop_size)
        seeds_kind = ("mwkr", "edd", "spt", "lpt")
        pop: list[Work3Chromosome] = [
            make_seeded_chromosome(proxy, k, self.rng) for k in seeds_kind
        ]
        keys = pop[0].undecided_keys
        while len(pop) < pop_size:
            pop.append(make_random_chromosome(proxy, self.rng, undecided_keys=keys))

        best_j = float("inf")
        best_actions: list[dict[str, Any]] = []
        elite_n = max(1, int(pop_size * float(ga_cfg.elite_ratio)))

        while True:
            scored: list[tuple[float, Work3Chromosome, list[dict[str, Any]]]] = []
            for idx_ind, ind in enumerate(pop):
                j_val, acts = self.decoder.decode(proxy, ind)
                scored.append((j_val, ind, acts))
                if not best_actions or j_val < best_j:
                    best_j = j_val
                    best_actions = acts
                if idx_ind >= 0 and perf_counter() >= deadline and best_actions:
                    break
            scored.sort(key=lambda x: x[0])
            if perf_counter() >= deadline or len(scored) < 3:
                break
            next_pop = [x[1].clone() for x in scored[:elite_n]]
            t_k = min(int(ga_cfg.tournament_k), len(scored))
            while len(next_pop) < pop_size:
                p1 = min((scored[int(i)] for i in self.rng.choice(len(scored), size=t_k, replace=False)), key=lambda x: x[0])[1]
                p2 = min((scored[int(i)] for i in self.rng.choice(len(scored), size=t_k, replace=False)), key=lambda x: x[0])[1]
                if self.rng.random() < float(ga_cfg.cx_prob):
                    c1, c2 = self._crossover(p1, p2)
                else:
                    c1, c2 = p1.clone(), p2.clone()
                next_pop.append(_mutate_chrom(c1, self.rng, rate=float(ga_cfg.mut_prob), sigma=float(ga_cfg.mut_sigma)))
                if len(next_pop) < pop_size:
                    next_pop.append(_mutate_chrom(c2, self.rng, rate=float(ga_cfg.mut_prob), sigma=float(ga_cfg.mut_sigma)))
            pop = next_pop
        return best_actions


class SAWork3Policy(RollingMetaheuristicBase):
    """模拟退火（SA-Work3）：4 类邻域扰动 + Metropolis 接受准则。"""

    name = "SA-Work3"

    def _search(self, proxy: VisibleOnlyEnvProxy, deadline: float) -> list[dict[str, Any]]:
        sa_cfg = self.cfg.sa
        cur = make_seeded_chromosome(proxy, "mwkr", self.rng)
        cur_j, best_actions = self.decoder.decode(proxy, cur)
        best_j = cur_j
        temp = float(sa_cfg.initial_temp)
        cooling = float(sa_cfg.cooling_rate)
        min_t = float(sa_cfg.min_temp)
        sigma = float(sa_cfg.noise_sigma)
        n_u = len(cur.undecided_keys)

        while perf_counter() < deadline and n_u > 0:
            cand = cur.clone()
            op = int(self.rng.integers(0, 4))
            if op == 0:
                idx = int(self.rng.integers(0, n_u))
                cand.task_prio[idx] = float(np.clip(cand.task_prio[idx] + self.rng.normal(0.0, sigma), 0.0, 1.0))
            elif op == 1 and n_u >= 2:
                a, b = self.rng.choice(n_u, size=2, replace=False)
                cand.task_prio[a], cand.task_prio[b] = cand.task_prio[b], cand.task_prio[a]
            elif op == 2:
                idx = int(self.rng.integers(0, n_u))
                cand.worker_bias[idx] = np.clip(
                    cand.worker_bias[idx] + self.rng.normal(0.0, sigma, size=cand.worker_bias.shape[1]), -1.0, 1.0
                )
            else:
                idx = int(self.rng.integers(0, n_u))
                cand.align_gene[idx] = 1 - cand.align_gene[idx]

            cand_j, cand_acts = self.decoder.decode(proxy, cand)
            delta = cand_j - cur_j
            if delta < 0.0 or (math.isfinite(cand_j) and self.rng.random() < math.exp(-delta / max(1e-9, temp))):
                cur, cur_j = cand, cand_j
            if cand_j < best_j:
                best_j = cand_j
                best_actions = cand_acts
            temp = max(min_t, temp * cooling)
        return best_actions


class IGWork3Policy(RollingMetaheuristicBase):
    """迭代贪心（IG-Work3）：关键路径加权破坏-重构局部搜索。"""

    name = "IG-Work3"

    def _search(self, proxy: VisibleOnlyEnvProxy, deadline: float) -> list[dict[str, Any]]:
        ig_cfg = self.cfg.ig
        cur = make_seeded_chromosome(proxy, "mwkr", self.rng)
        cur_j, best_actions = self.decoder.decode(proxy, cur)
        best_j = cur_j
        n_u = len(cur.undecided_keys)
        if n_u == 0:
            return best_actions

        cp = np.asarray(
            [proxy.static_cache.remaining_cp_work.get(k, 1.0) for k in cur.undecided_keys], dtype=float
        )
        prob = (cp - cp.min()) + 1e-3
        prob = prob / prob.sum()
        d_cnt = max(1, int(math.ceil(n_u * float(ig_cfg.destroy_ratio))))
        sigma = float(ig_cfg.noise_sigma)

        while perf_counter() < deadline:
            cand = cur.clone()
            picked = self.rng.choice(n_u, size=min(d_cnt, n_u), replace=False, p=prob)
            cand.task_prio[picked] = np.clip(
                cand.task_prio[picked] + self.rng.normal(0.0, sigma, size=len(picked)), 0.0, 1.0
            )
            cand.worker_bias[picked] = np.clip(
                cand.worker_bias[picked] + self.rng.normal(0.0, sigma, size=(len(picked), cand.worker_bias.shape[1])),
                -1.0, 1.0,
            )
            cand_j, cand_acts = self.decoder.decode(proxy, cand)
            if cand_j < cur_j:
                cur, cur_j = cand, cand_j
            if cand_j < best_j:
                best_j = cand_j
                best_actions = cand_acts
        return best_actions


class BeamWork3Policy(RollingMetaheuristicBase):
    """集束搜索（Beam-Work3）：启发式初始集束 + 逐层局部扩展剪枝。"""

    name = "Beam-Work3"

    def _search(self, proxy: VisibleOnlyEnvProxy, deadline: float) -> list[dict[str, Any]]:
        b_cfg = self.cfg.beam
        width = int(b_cfg.beam_width)
        branch_f = int(b_cfg.branch_factor)
        max_levels = int(b_cfg.max_levels)
        patience = int(b_cfg.patience)

        init_pool = [
            make_seeded_chromosome(proxy, k, self.rng) for k in ("mwkr", "edd", "spt", "lpt")
        ]
        beam: list[tuple[float, Work3Chromosome, list[dict[str, Any]]]] = []
        best_j = float("inf")
        best_actions: list[dict[str, Any]] = []
        for chrom in init_pool:
            j_val, acts = self.decoder.decode(proxy, chrom)
            beam.append((j_val, chrom, acts))
            if j_val < best_j:
                best_j = j_val
                best_actions = acts
            if perf_counter() >= deadline:
                return best_actions

        beam.sort(key=lambda x: x[0])
        beam = beam[:width]
        stale = 0

        for _ in range(max_levels):
            if perf_counter() >= deadline:
                break
            prev_best = best_j
            cands = list(beam)
            for _, parent, _ in beam:
                for b_idx in range(branch_f):
                    if perf_counter() >= deadline:
                        break
                    child = _mutate_chrom(parent, self.rng, rate=0.05 + 0.02 * b_idx, sigma=0.18)
                    j_val, acts = self.decoder.decode(proxy, child)
                    cands.append((j_val, child, acts))
                    if j_val < best_j:
                        best_j = j_val
                        best_actions = acts
            cands.sort(key=lambda x: x[0])
            beam = cands[:width]
            stale = stale + 1 if best_j >= prev_best - 1e-9 else 0
            if stale >= patience:
                break
        return best_actions
