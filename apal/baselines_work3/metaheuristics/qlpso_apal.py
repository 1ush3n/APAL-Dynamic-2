"""APAL 专属 QLPSO-APAL（逆序优先级编码 + 5 状态 6 动作 Q-Learning 自适应粒子群优化）。"""
from __future__ import annotations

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


class QLPSOAPALPolicy(RollingMetaheuristicBase):
    """对标 CMC 2025 的 QLPSO-APAL：Q-Learning 自适应调节惯性权重与社会/认知因子。"""

    name = "QLPSO-APAL"

    def __init__(self, *, budget_tier: str = "iso_time", name: str | None = None) -> None:
        super().__init__(budget_tier=budget_tier, name=name)
        q_cfg = self.cfg.qlpso
        self.swarm_size = int(q_cfg.swarm_size)
        self.max_vel = float(q_cfg.max_vel)
        self.q_alpha = float(q_cfg.q_alpha)
        self.q_gamma = float(q_cfg.q_gamma)
        self.eps_start = float(q_cfg.eps_start)
        self.eps_end = float(q_cfg.eps_end)
        self.eps_decay = float(q_cfg.eps_decay)
        self.action_table = [tuple(float(x) for x in row) for row in q_cfg.actions]
        assert len(self.action_table) == 6
        self.q_table = np.zeros((5, 6), dtype=np.float64)
        self.q_update_count: int = 0
        self.action_counts: list[int] = [0] * 6

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        super().reset_episode(proxy, seed=seed, time_budget_sec=time_budget_sec)
        self.q_table.fill(0.0)
        self.q_update_count = 0
        self.action_counts = [0] * 6

    def _compute_state_id(self, stag_iters: int, div_ratio: float) -> int:
        """基于停滞代次与种群多样性比例划分 5 离散状态 s in {0..4}。"""
        if stag_iters == 0:
            return 0 if div_ratio >= 0.5 else 1
        if stag_iters <= 2:
            return 2 if div_ratio >= 0.4 else 3
        return 4

    def _search(self, proxy: VisibleOnlyEnvProxy, deadline: float) -> list[dict[str, Any]]:
        particles: list[Work3Chromosome] = [
            make_seeded_chromosome(proxy, k, self.rng) for k in ("mwkr", "edd", "spt", "lpt")
        ]
        keys = particles[0].undecided_keys
        while len(particles) < self.swarm_size:
            particles.append(make_random_chromosome(proxy, self.rng, undecided_keys=keys))

        n_u = len(keys)
        if n_u == 0:
            _, acts = self.decoder.decode(proxy, particles[0])
            return acts

        max_w = particles[0].worker_bias.shape[1]
        vel_prio = [self.rng.uniform(-0.1, 0.1, size=n_u) for _ in range(self.swarm_size)]
        vel_bias = [self.rng.uniform(-0.1, 0.1, size=(n_u, max_w)) for _ in range(self.swarm_size)]

        pbest_chrom = [p.clone() for p in particles]
        pbest_j = [float("inf")] * self.swarm_size
        gbest_chrom = particles[0].clone()
        gbest_j = float("inf")
        gbest_actions: list[dict[str, Any]] = []

        # 初始种群评估
        init_mean = float("inf")
        valid_vals: list[float] = []
        for idx, p in enumerate(particles):
            j_val, acts = self.decoder.decode(proxy, p)
            pbest_j[idx] = j_val
            if not gbest_actions or j_val < gbest_j:
                gbest_j = j_val
                gbest_chrom = p.clone()
                gbest_actions = acts
            if np.isfinite(j_val):
                valid_vals.append(j_val)
            if perf_counter() >= deadline and gbest_actions:
                return gbest_actions
        if valid_vals:
            init_mean = float(np.mean(valid_vals))
        init_std = max(1e-6, float(np.std([p.task_prio for p in particles])))

        eps = self.eps_start
        stag_iters = 0
        prev_mean = init_mean
        cur_state = 0

        while perf_counter() < deadline:
            if self.rng.random() < eps:
                action_id = int(self.rng.integers(0, 6))
            else:
                action_id = int(np.argmax(self.q_table[cur_state]))
            self.action_counts[action_id] += 1
            w_inert, c1, c2 = self.action_table[action_id]

            prev_gbest = gbest_j
            cur_vals: list[float] = []
            for idx, p in enumerate(particles):
                if perf_counter() >= deadline:
                    break
                r1 = self.rng.random(n_u)
                r2 = self.rng.random(n_u)
                vel_prio[idx] = np.clip(
                    w_inert * vel_prio[idx]
                    + c1 * r1 * (pbest_chrom[idx].task_prio - p.task_prio)
                    + c2 * r2 * (gbest_chrom.task_prio - p.task_prio),
                    -self.max_vel,
                    self.max_vel,
                )
                p.task_prio = np.clip(p.task_prio + vel_prio[idx], 0.0, 1.0)

                rb1 = self.rng.random((n_u, max_w))
                rb2 = self.rng.random((n_u, max_w))
                vel_bias[idx] = np.clip(
                    w_inert * vel_bias[idx]
                    + c1 * rb1 * (pbest_chrom[idx].worker_bias - p.worker_bias)
                    + c2 * rb2 * (gbest_chrom.worker_bias - p.worker_bias),
                    -self.max_vel,
                    self.max_vel,
                )
                p.worker_bias = np.clip(p.worker_bias + vel_bias[idx], -1.0, 1.0)

                # 离散对齐与后移基因按认知/社会概率局部翻转跟随
                follow_g = self.rng.random(n_u) < 0.25
                p.align_gene[follow_g] = gbest_chrom.align_gene[follow_g]

                j_val, acts = self.decoder.decode(proxy, p)
                if np.isfinite(j_val):
                    cur_vals.append(j_val)
                if j_val < pbest_j[idx]:
                    pbest_j[idx] = j_val
                    pbest_chrom[idx] = p.clone()
                if j_val < gbest_j:
                    gbest_j = j_val
                    gbest_chrom = p.clone()
                    gbest_actions = acts

            cur_mean = float(np.mean(cur_vals)) if cur_vals else prev_mean
            if gbest_j < prev_gbest - 1e-9:
                reward = 1.0
                stag_iters = 0
            elif cur_mean < prev_mean - 1e-9:
                reward = 0.2
                stag_iters = max(0, stag_iters - 1)
            else:
                reward = -0.1
                stag_iters += 1
            prev_mean = cur_mean

            cur_std = float(np.std([p.task_prio for p in particles]))
            next_state = self._compute_state_id(stag_iters, cur_std / init_std)
            td_target = reward + self.q_gamma * float(np.max(self.q_table[next_state]))
            self.q_table[cur_state, action_id] += self.q_alpha * (
                td_target - self.q_table[cur_state, action_id]
            )
            self.q_update_count += 1
            cur_state = next_state
            eps = max(self.eps_end, eps * self.eps_decay)

        return gbest_actions
