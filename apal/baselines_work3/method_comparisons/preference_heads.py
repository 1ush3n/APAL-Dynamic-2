"""PO-COP-BT 与 Standard-DPO 偏好优化对照训练器（严格同构冻结 C43 + 原生 10,400 参数选人头）。

与工作三主方法 Multi-Only A1 控制变量完全对齐：
1. 仅开放 C43 原生 10,400 参数选人头 (worker_score_fc, worker_graph_score, query_worker_score)；
2. 使用与 A1 完全一致的 54 对反事实训练集（old_train 27 对 + mid_train 27 对），绝不碰 old_6 / mid_6；
3. 唯一实验变量为损失函数（PO-COP-BT 加权成对 Bradley-Terry vs Standard-DPO 隐式参考策略对数比），
   用于与 A1 全合法域最强对手边界损失 L_full 做干净的方法学消融对比。
"""
from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from apal.baselines_work3.integrity_guard import IntegrityGuard, sha256_file
from apal.baselines_work3.protocol import (
    get_repo_root,
    load_baselines_config,
    lock_all_seeds,
    resolve_repo_path,
)
from apal.models.work3.actor_critic import ActorCriticWork3

NATIVE_WORKER_HEAD_KEYS: tuple[str, ...] = (
    "worker_score_fc",
    "worker_graph_score",
    "query_worker_score",
)


def load_c43_frozen_actor(device: str | torch.device = "cpu") -> ActorCriticWork3:
    """加载并指纹校验冻结 C43 骨干网络。"""
    guard = IntegrityGuard()
    guard.collect_current_manifest()
    cfg = load_baselines_config("suites").protected_assets
    ckpt_path = resolve_repo_path(cfg.c43_checkpoint_relpath)
    assert sha256_file(ckpt_path) == str(cfg.c43_checkpoint_sha256), "C43 权重指纹异常"

    dev = torch.device(device)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = (
        payload.get("actor_critic_state")
        or payload.get("actor_critic_state_dict")
        or payload.get("state_dict")
        or payload
    )
    net = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
    )
    net.load_state_dict(state_dict, strict=True)
    net.to(dev)
    net.eval()
    return net


def get_native_worker_head_params(net: ActorCriticWork3) -> list[torch.nn.Parameter]:
    """抽取 10,400 参数原生选人头参数列表。"""
    params: list[torch.nn.Parameter] = []
    for k in NATIVE_WORKER_HEAD_KEYS:
        mod = getattr(net, k)
        params.extend(list(mod.parameters()))
    total = sum(p.numel() for p in params)
    assert total == 10400, f"期望原生选人头 10400 参数，实际 {total}"
    return params


def freeze_all_except_native_worker_head(net: ActorCriticWork3) -> list[torch.nn.Parameter]:
    """冻结 C43 全部骨干权重，仅解锁 10,400 参数原生选人头。"""
    for p in net.parameters():
        p.requires_grad_(False)
    head_params = get_native_worker_head_params(net)
    for p in head_params:
        p.requires_grad_(True)
    return head_params


def _load_counterfactual_bundles() -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any, Any, Any]:
    """只读复用意图验证过的 fulldomain_common 训练集与 set_lp 打分工具。"""
    root = get_repo_root()
    joint_dir = root / "runs" / "work3_joint_crew" / "joint_crew_20261127_01"
    full_dir = root / "runs" / "work3_multicrew_fulldomain" / "fulldomain_20261127_01"
    for d in (str(joint_dir), str(full_dir)):
        if d not in sys.path:
            sys.path.insert(0, d)

    import fulldomain_common as fc  # noqa: E402

    old_train = fc.load_old_multi_pairs()
    mid_train = fc.load_mid_train_pairs()
    return old_train, mid_train, fc.set_lp, fc.obs_to_device, fc


def _compute_reference_logps(
    ref_net: ActorCriticWork3,
    pairs: Sequence[dict[str, Any]],
    set_lp_fn: Any,
    obs_to_device_fn: Any,
    device: torch.device,
) -> list[dict[str, dict[tuple[int, ...], float]]]:
    """预计算冻结 C43 参考策略在所有合法班组上的固定对数概率。"""
    refs: list[dict[str, dict[tuple[int, ...], float]]] = []
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
        for pair in pairs:
            side_map: dict[str, dict[tuple[int, ...], float]] = {}
            for sk, st in pair["states"].items():
                obs_dev = obs_to_device_fn(st["observation"], device)
                lp_map: dict[tuple[int, ...], float] = {}
                for raw_t in st["team_costs"]:
                    team = tuple(sorted(int(w) for w in raw_t))
                    lp_map[team] = float(set_lp_fn(ref_net, obs_dev, team).detach().item())
                side_map[sk] = lp_map
            refs.append(side_map)
    return refs


def _po_cop_bt_side_loss(
    net: ActorCriticWork3,
    st: dict[str, Any],
    set_lp_fn: Any,
    obs_to_device_fn: Any,
    device: torch.device,
    *,
    beta: float = 1.0,
    gap_tol: float = 1e-6,
) -> torch.Tensor:
    """PO-COP-BT（成本差加权 Bradley-Terry 全成对边界损失）。"""
    team_costs = {tuple(sorted(int(w) for w in k)): float(v) for k, v in st["team_costs"].items()}
    best_j = min(team_costs.values())
    t_star = tuple(sorted(int(w) for w in st["best_team"]))
    t_sub = sorted(t for t, j in team_costs.items() if j > best_j + gap_tol)
    if not t_sub:
        return torch.zeros((), device=device, dtype=torch.float32)

    obs_dev = obs_to_device_fn(st["observation"], device)
    lp_star = set_lp_fn(net, obs_dev, t_star)
    sub_lps = torch.stack([set_lp_fn(net, obs_dev, t) for t in t_sub])  # [K_sub]
    gaps = torch.tensor([team_costs[t] - best_j for t in t_sub], device=device, dtype=torch.float32)
    weights = gaps / gaps.mean().clamp_min(1e-6)
    bt_losses = F.softplus(-float(beta) * (lp_star - sub_lps))
    loss = (weights * bt_losses).mean()
    assert loss.ndim == 0 and torch.isfinite(loss)
    return loss


def _standard_dpo_side_loss(
    net: ActorCriticWork3,
    st: dict[str, Any],
    ref_lps: dict[tuple[int, ...], float],
    set_lp_fn: Any,
    obs_to_device_fn: Any,
    device: torch.device,
    *,
    beta: float = 0.5,
    gap_tol: float = 1e-6,
) -> torch.Tensor:
    """Standard-DPO 隐式参考策略对数比损失（以冻结 C43 为 pi_ref）。"""
    team_costs = {tuple(sorted(int(w) for w in k)): float(v) for k, v in st["team_costs"].items()}
    best_j = min(team_costs.values())
    t_star = tuple(sorted(int(w) for w in st["best_team"]))
    t_sub = sorted(t for t, j in team_costs.items() if j > best_j + gap_tol)
    if not t_sub:
        return torch.zeros((), device=device, dtype=torch.float32)

    obs_dev = obs_to_device_fn(st["observation"], device)
    lp_star = set_lp_fn(net, obs_dev, t_star)
    log_ratio_w = lp_star - float(ref_lps[t_star])

    sub_lps = torch.stack([set_lp_fn(net, obs_dev, t) for t in t_sub])
    ref_sub = torch.tensor([ref_lps[t] for t in t_sub], device=device, dtype=torch.float32)
    log_ratios_l = sub_lps - ref_sub
    losses = -F.logsigmoid(float(beta) * (log_ratio_w - log_ratios_l))
    loss = losses.mean()
    assert loss.ndim == 0 and torch.isfinite(loss)
    return loss


def _train_preference_head(
    *,
    method_name: str,
    seed: int,
    lr: float,
    steps: int,
    beta: float,
    output_dir: Path,
) -> dict[str, Any]:
    cfg = load_baselines_config("drl_two_stage").stage5.preference_opt
    lock_all_seeds(int(seed), deterministic_torch=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    old_train, mid_train, set_lp_fn, obs_to_device_fn, _ = _load_counterfactual_bundles()
    all_pairs = list(old_train) + list(mid_train)
    assert len(all_pairs) == 54

    net = load_c43_frozen_actor(device=device)
    ref_net = load_c43_frozen_actor(device=device)
    trainable = freeze_all_except_native_worker_head(net)
    opt = torch.optim.AdamW(trainable, lr=float(lr), eps=1e-5, weight_decay=float(cfg.weight_decay))

    ref_cache = (
        _compute_reference_logps(ref_net, all_pairs, set_lp_fn, obs_to_device_fn, device)
        if method_name == "standard_dpo"
        else None
    )

    rng = random.Random(int(seed))
    losses: list[float] = []
    net.train()
    for step_idx in range(int(steps)):
        pair_pos = rng.randrange(len(all_pairs))
        pair = all_pairs[pair_pos]
        skeys = tuple(pair["states"].keys())
        assert len(skeys) == 2

        side_losses: list[torch.Tensor] = []
        for sk in skeys:
            st = pair["states"][sk]
            if method_name == "po_cop_bt":
                sl = _po_cop_bt_side_loss(
                    net, st, set_lp_fn, obs_to_device_fn, device, beta=float(beta)
                )
            elif method_name == "standard_dpo":
                assert ref_cache is not None
                sl = _standard_dpo_side_loss(
                    net,
                    st,
                    ref_cache[pair_pos][sk],
                    set_lp_fn,
                    obs_to_device_fn,
                    device,
                    beta=float(beta),
                )
            else:
                raise ValueError(f"未知偏好训练方法: {method_name}")
            side_losses.append(sl)

        loss = 0.5 * (side_losses[0] + side_losses[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=0.5)
        opt.step()
        losses.append(float(loss.detach().item()))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{method_name}_s{seed}_lr{lr}.pt"
    torch.save(
        {
            "method": method_name,
            "seed": int(seed),
            "lr": float(lr),
            "steps": int(steps),
            "actor_critic_state_dict": net.state_dict(),
        },
        ckpt_path,
    )
    net.eval()
    return {
        "method": method_name,
        "seed": int(seed),
        "lr": float(lr),
        "steps": int(steps),
        "initial_loss": float(losses[0]) if losses else 0.0,
        "final_loss": float(np.mean(losses[-min(20, len(losses)) :])) if losses else 0.0,
        "checkpoint": str(ckpt_path),
        "model": net,
    }


def train_po_cop_bt_head(
    *,
    output_dir: Path,
    seed: int = 43,
    lr: float = 3.0e-3,
    steps: int = 500,
    beta: float = 1.0,
) -> dict[str, Any]:
    """训练 PO-COP-BT 同构选人头。"""
    return _train_preference_head(
        method_name="po_cop_bt",
        seed=seed,
        lr=lr,
        steps=steps,
        beta=beta,
        output_dir=output_dir,
    )


def train_dpo_head(
    *,
    output_dir: Path,
    seed: int = 43,
    lr: float = 3.0e-3,
    steps: int = 500,
    beta: float = 0.5,
) -> dict[str, Any]:
    """训练 Standard-DPO 同构选人头。"""
    return _train_preference_head(
        method_name="standard_dpo",
        seed=seed,
        lr=lr,
        steps=steps,
        beta=beta,
        output_dir=output_dir,
    )


def evaluate_native_worker_head_on_counterfactuals(
    net: ActorCriticWork3,
) -> dict[str, Any]:
    """评估冻结 C43/偏好微调选人头在 54 对训练面与封存 old_6 / mid_6 上的严格精确率（只读评估）。"""
    device = next(net.parameters()).device
    old_train, mid_train, set_lp_fn, obs_to_device_fn, _ = _load_counterfactual_bundles()

    def _root_ok(st: dict[str, Any]) -> bool:
        obs_dev = obs_to_device_fn(st["observation"], device)
        best_team = tuple(sorted(int(w) for w in st["best_team"]))
        scores = {
            tuple(sorted(int(w) for w in t)): float(set_lp_fn(net, obs_dev, tuple(t)).item())
            for t in st["team_costs"]
        }
        pred_team = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return pred_team == best_team

    def _pair_acc(pairs: Sequence[dict[str, Any]]) -> tuple[int, int]:
        wins = 0
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            for p in pairs:
                if all(_root_ok(st) for st in p["states"].values()):
                    wins += 1
        return wins, len(pairs)

    o_w, o_n = _pair_acc(old_train)
    m_w, m_n = _pair_acc(mid_train)

    result: dict[str, Any] = {
        "old_train_pair_acc": f"{o_w}/{o_n}",
        "mid_train_pair_acc": f"{m_w}/{m_n}",
        "old_train_wins": o_w,
        "mid_train_wins": m_w,
    }

    cache_path = resolve_repo_path(
        "runs/work3_multicrew_oppcost/oppcost_20261127_01/oppcost_dataset_cache.pt"
    )
    if cache_path.is_file():
        bundle = torch.load(cache_path, map_location="cpu", weights_only=False)
        old_6 = bundle.get("old_6", [])
        mid_6 = bundle.get("mid_6", [])

        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            old6_root_wins = 0
            old6_by_mother: dict[str, list[bool]] = {}
            for st in old_6:
                ok = _root_ok(st)
                old6_root_wins += int(ok)
                old6_by_mother.setdefault(str(st.get("mother", "")), []).append(ok)
            old6_pair_wins = sum(1 for vals in old6_by_mother.values() if vals and all(vals))

            mid6_early = [st for st in mid_6 if str(st.get("stage", "")) == "early"]
            mid6_shared = [
                st for st in mid_6 if str(st.get("stage", "")) == "mid" and not bool(st.get("best_is_third", False))
            ]
            mid6_third = [
                st for st in mid_6 if str(st.get("stage", "")) == "mid" and bool(st.get("best_is_third", False))
            ]
            e_w = sum(int(_root_ok(st)) for st in mid6_early)
            s_w = sum(int(_root_ok(st)) for st in mid6_shared)
            t_w = sum(int(_root_ok(st)) for st in mid6_third)
            tot_w = e_w + s_w + t_w

        result.update(
            {
                "old6_root_acc": f"{old6_root_wins}/{len(old_6)}",
                "old6_pair_acc": f"{old6_pair_wins}/{len(old6_by_mother)}",
                "mid6_early_acc": f"{e_w}/{len(mid6_early)}",
                "mid6_shared_acc": f"{s_w}/{len(mid6_shared)}",
                "mid6_third_acc": f"{t_w}/{len(mid6_third)}",
                "mid6_total_acc": f"{tot_w}/{len(mid_6)}",
            }
        )
    return result
