"""NS-CP 双通道尺度不变触发器与在线 Primal-Dual 预算门控（纯 Python/NumPy，零额外网络参数）。"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from apal.ns_cp.meta import PhysicalTension

VALID_TRIGGER_MODES: tuple[str, ...] = ("dual", "neural_only", "phys_only", "random", "off")


@dataclass(frozen=True, slots=True)
class BudgetSLAConfig:
    """不可变在线求解预算 SLA 配置。"""

    name: str
    rho_target: float
    k_max: int
    solver_time_limit_sec: float
    cooldown_steps: int = 1
    eta: float = 0.25
    mu_init: float = 0.35
    mu_min: float = 0.0
    mu_max: float = 1.0
    w1: float = 0.40
    w2: float = 0.40
    w3: float = 0.20
    lambda_1: float = 0.50

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.rho_target) <= 1.0):
            raise ValueError(f"rho_target 必须在 [0, 1] 内: {self.rho_target}")
        if int(self.k_max) < 0:
            raise ValueError(f"k_max 必须非负: {self.k_max}")
        if not math.isfinite(float(self.solver_time_limit_sec)) or float(self.solver_time_limit_sec) <= 0.0:
            raise ValueError(f"solver_time_limit_sec 必须为正有限数: {self.solver_time_limit_sec}")
        if int(self.cooldown_steps) < 0:
            raise ValueError(f"cooldown_steps 必须非负: {self.cooldown_steps}")
        if not (0.0 <= float(self.lambda_1) <= 1.0):
            raise ValueError(f"lambda_1 必须在 [0, 1] 内: {self.lambda_1}")
        if float(self.mu_max) < float(self.mu_min):
            raise ValueError(f"mu_max ({self.mu_max}) 不得小于 mu_min ({self.mu_min})")


# 已锁定的两档 SLA 配置常量
SLA_REALTIME = BudgetSLAConfig(
    name="SLA_REALTIME",
    rho_target=0.04,
    k_max=12,
    solver_time_limit_sec=1.5,
    cooldown_steps=1,
)

SLA_QUALITY = BudgetSLAConfig(
    name="SLA_QUALITY",
    rho_target=0.09,
    k_max=20,
    solver_time_limit_sec=2.0,
    cooldown_steps=0,
)


class DualChannelBudgetGate:
    """双通道尺度不变触发器 + 在线 Primal-Dual 预算门控。

    通道 1（u_neural）：归一化熵 H(p)/log(|A_t|) 与 Top-2 间隔反转项 1-(p_(1)-p_(2)) 的加权和，严格有界 [0, 1]；
    通道 2（u_phys）：消费 NSCPInterface.compute_physical_tension 返回的 3 维无量纲物理量，严格有界 [0, 1]；
    门控决策：Z_t = w1*u_neural + w2*u_phys + w3*(u_neural*u_phys)，结合拉格朗日对偶价 mu_t、
              硬上限 k_max 与冷却步 cooldown_left 决定是否触发微尺度精确重排。
    """

    def __init__(
        self,
        sla: BudgetSLAConfig = SLA_REALTIME,
        *,
        mode: str = "dual",
        rho_target: float | None = None,
        k_max: int | None = None,
        solver_time_limit_sec: float | None = None,
        cooldown_steps: int | None = None,
        eta: float | None = None,
        mu_init: float | None = None,
        mu_min: float | None = None,
        mu_max: float | None = None,
        w1: float | None = None,
        w2: float | None = None,
        w3: float | None = None,
        lambda_1: float | None = None,
        seed: int = 43,
    ) -> None:
        if mode not in VALID_TRIGGER_MODES:
            raise ValueError(f"不支持的触发消融模式 {mode!r}，可选: {VALID_TRIGGER_MODES}")
        self.sla = sla
        self.mode = str(mode)
        self.rho_target = float(sla.rho_target if rho_target is None else rho_target)
        self.k_max = int(sla.k_max if k_max is None else k_max)
        self.solver_time_limit_sec = float(
            sla.solver_time_limit_sec if solver_time_limit_sec is None else solver_time_limit_sec
        )
        self.cooldown_steps = int(sla.cooldown_steps if cooldown_steps is None else cooldown_steps)
        self.eta = float(sla.eta if eta is None else eta)
        self.mu_init = float(sla.mu_init if mu_init is None else mu_init)
        self.mu_min = float(sla.mu_min if mu_min is None else mu_min)
        self.mu_max = float(sla.mu_max if mu_max is None else mu_max)
        self.w1 = float(sla.w1 if w1 is None else w1)
        self.w2 = float(sla.w2 if w2 is None else w2)
        self.w3 = float(sla.w3 if w3 is None else w3)
        self.lambda_1 = float(sla.lambda_1 if lambda_1 is None else lambda_1)
        self._seed = int(seed)

        self.mu: float = self.mu_init
        self.k_used: int = 0
        self.cooldown_left: int = 0
        self.steps_seen: int = 0
        self._rng = random.Random(self._seed)

    def reset(self, seed: int | None = None) -> None:
        """新局开始时重置对偶价格、预算计数与冷却计数器。"""
        self.mu = float(self.mu_init)
        self.k_used = 0
        self.cooldown_left = 0
        self.steps_seen = 0
        self._rng = random.Random(self._seed if seed is None else int(seed))

    def u_neural(
        self,
        logits_or_probs: Sequence[float] | np.ndarray | None,
        *,
        is_probs: bool = False,
    ) -> float:
        """尺度不变神经犹豫度通道：返回严格有界于 [0, 1] 的不确定性标量。"""
        if logits_or_probs is None:
            return 0.0
        arr = np.asarray(logits_or_probs, dtype=np.float64).reshape(-1)
        # 剔除被掩码屏蔽的非有限动作（如 -inf）
        valid = arr[np.isfinite(arr)]
        n_valid = int(valid.size)
        if n_valid < 2:
            return 0.0

        if is_probs:
            p = np.clip(valid, 0.0, np.inf)
            total = float(np.sum(p))
            if total <= 0.0 or not math.isfinite(total):
                return 0.0
            p = p / total
        else:
            shifted = valid - float(np.max(valid))
            exps = np.exp(np.clip(shifted, -500.0, 0.0))
            total = float(np.sum(exps))
            if total <= 0.0 or not math.isfinite(total):
                return 0.0
            p = exps / total

        # 1. 尺度不变归一化熵 H(p) / log(|A_t|) in [0, 1]
        pos = p[p > 0.0]
        entropy = float(-np.sum(pos * np.log(pos)))
        norm_entropy = entropy / math.log(float(n_valid))
        norm_entropy = min(1.0, max(0.0, norm_entropy))

        # 2. Top-2 间隔反转项 1 - (p_(1) - p_(2)) in [0, 1]
        top2 = np.partition(p, -2)[-2:]
        p_second, p_first = float(np.min(top2)), float(np.max(top2))
        margin_inv = min(1.0, max(0.0, 1.0 - (p_first - p_second)))

        val = self.lambda_1 * norm_entropy + (1.0 - self.lambda_1) * margin_inv
        return float(min(1.0, max(0.0, val)))

    def u_phys(
        self,
        tension: PhysicalTension,
        top1_can_reserve: bool,
    ) -> float:
        """NS-CP 物理张力通道：返回严格有界于 [0, 1] 的物理危机标量。"""
        if not bool(top1_can_reserve):
            return 1.0
        margin_risk = math.exp(-max(0.0, float(tension.violation_margin)))
        contention_risk = min(1.0, max(0.0, float(tension.resource_contention)))
        slack_risk = 1.0 - math.exp(-max(0.0, float(tension.slack_delta)))
        val = 0.50 * margin_risk + 0.30 * contention_risk + 0.20 * slack_risk
        return float(min(1.0, max(0.0, val)))

    def should_trigger(
        self,
        *,
        logits_or_probs: Sequence[float] | np.ndarray | None = None,
        is_probs: bool = False,
        tension: PhysicalTension | None = None,
        top1_can_reserve: bool = True,
    ) -> tuple[bool, dict[str, Any]]:
        """执行单步双通道协同门控并在线更新拉格朗日对偶价格 mu_t。"""
        self.steps_seen += 1
        has_neural = logits_or_probs is not None
        un = self.u_neural(logits_or_probs, is_probs=is_probs) if has_neural else 0.0
        up = (
            self.u_phys(tension, top1_can_reserve=top1_can_reserve)
            if tension is not None
            else (1.0 if not bool(top1_can_reserve) else 0.0)
        )

        mu_before = float(self.mu)
        can_fire_budget = (self.k_used < self.k_max) and (self.cooldown_left == 0)

        if self.mode == "off":
            z_t = 0.0
            triggered = False
        elif self.mode == "random":
            z_t = float(self._rng.random())
            triggered = can_fire_budget and (z_t < self.rho_target)
        else:
            if self.mode == "neural_only":
                z_t = float(un) if has_neural else 0.0
            elif self.mode == "phys_only":
                z_t = float(up)
            else:
                # dual 模式：若无神经分布（确定性规则基线），自动退化为仅物理张力通道
                if not has_neural:
                    z_t = float(up)
                else:
                    z_t = float(self.w1 * un + self.w2 * up + self.w3 * (un * up))
            triggered = can_fire_budget and (z_t > mu_before)

        # 在线 Primal-Dual 拉格朗日对偶更新
        g_t = 1.0 if triggered else 0.0
        if self.mode != "off":
            self.mu = float(min(self.mu_max, max(self.mu_min, self.mu + self.eta * (g_t - self.rho_target))))

        if triggered:
            self.k_used += 1
            self.cooldown_left = self.cooldown_steps
        elif self.cooldown_left > 0:
            self.cooldown_left -= 1

        assert self.k_used <= self.k_max, f"触发次数越界: k_used={self.k_used} > k_max={self.k_max}"
        info = {
            "u_neural": float(un),
            "u_phys": float(up),
            "z_score": float(z_t),
            "mu_before": mu_before,
            "mu_after": float(self.mu),
            "triggered": bool(triggered),
            "k_used": int(self.k_used),
            "cooldown_left": int(self.cooldown_left),
        }
        return bool(triggered), info
