"""P0 轻量诊断脚本：3 编码器 can_reserve 线性探针 + 策略头因果读取灵敏度诊断（Decodable ≠ Causally Used）。

用法：
  正式运行（main_industrial 4 局）：
    D:/Conda/envs/rag_env/python.exe -B -X utf8 scripts/work3/run_p0_probe_and_causal_diag.py
  烟雾验证（仅 680/nominal 前 15 步，约 10 秒）：
    D:/Conda/envs/rag_env/python.exe -B -X utf8 scripts/work3/run_p0_probe_and_causal_diag.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from apal.baselines_work3.harness import build_work3_env, load_suite_specs
from apal.baselines_work3.integrity_guard import IntegrityGuard, sha256_file
from apal.baselines_work3.method_comparisons.preference_heads import load_c43_frozen_actor
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS, lock_all_seeds
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch
from apal.envs.work3.decision_snapshot import DecisionSnapshot
from apal.models.work3.actor_critic import ActorCriticWork3

DEFAULT_ARM_T1_CKPT: Path = (
    ROOT
    / "runs"
    / "work3_baselines"
    / "_breakthrough"
    / "task_head_20261129_01"
    / "checkpoints"
    / "arm_t1_s43.pt"
)
DEFAULT_OUT_DIR: Path = ROOT / "runs" / "work3_baselines" / "p0_probe_and_causal_diag_20261130"


def load_arm_t1_actor(ckpt_path: Path, device: torch.device) -> ActorCriticWork3:
    assert ckpt_path.is_file(), f"缺少 Arm-T1 检查点: {ckpt_path}"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload.get("actor_critic_state_dict") or payload.get("state_dict") or payload
    net = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
    )
    net.load_state_dict(sd, strict=True)
    net.to(device)
    net.eval()
    return net


def build_random_actor(seed: int, device: torch.device) -> ActorCriticWork3:
    torch.manual_seed(int(seed))
    net = ActorCriticWork3(
        condition_queries=True,
        query_feature_injection=True,
        query_injection_scope="worker",
    )
    net.to(device)
    net.eval()
    return net


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """精确 Mann-Whitney U 秩统计 ROC-AUC（处理并列秩，零第三方依赖）。"""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def fit_l2_logistic_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    l2_reg: float = 1.0,
) -> dict[str, Any]:
    """L2 正则逻辑回归线性探针（SciPy L-BFGS-B 确定性全局凸优化）。"""
    mu = x_train.mean(axis=0, keepdims=True)
    sigma = x_train.std(axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)

    z_tr = (x_train - mu) / sigma
    z_te = (x_test - mu) / sigma
    n_tr, d = z_tr.shape
    y_tr = y_train.astype(np.float64)
    y_te = y_test.astype(np.float64)

    # 类别均衡样本权重，防止 can_reserve=True 占比偏高掩盖少数类判别力
    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    sample_w = np.where(y_tr == 1, 0.5 * n_tr / n_pos, 0.5 * n_tr / n_neg)

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        logits = z_tr @ w + b
        # 数值稳定 softplus: log(1 + exp(logits)) - y * logits
        loss_vec = np.logaddexp(0.0, logits) - y_tr * logits
        loss = float(np.mean(sample_w * loss_vec) + 0.5 * (l2_reg / max(1, n_tr)) * np.dot(w, w))
        probs = expit(logits)
        diff = sample_w * (probs - y_tr) / float(n_tr)
        grad_w = z_tr.T @ diff + (l2_reg / max(1, n_tr)) * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    init = np.zeros(d + 1, dtype=np.float64)
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-10})
    w_z = res.x[:d]
    b_z = float(res.x[d])

    logits_te = z_te @ w_z + b_z
    probs_te = expit(logits_te)
    preds_te = (probs_te >= 0.5).astype(np.int64)

    acc = float(np.mean(preds_te == y_te))
    pos_mask = y_te == 1
    neg_mask = y_te == 0
    tpr = float(np.mean(preds_te[pos_mask] == 1)) if np.any(pos_mask) else float("nan")
    tnr = float(np.mean(preds_te[neg_mask] == 0)) if np.any(neg_mask) else float("nan")
    bal_acc = float(0.5 * (tpr + tnr)) if (math.isfinite(tpr) and math.isfinite(tnr)) else acc
    auc = compute_roc_auc(y_te, logits_te)

    # 将标准化空间探针权重精确映射回原隐表征空间并单位化：u = (w_z / sigma) / ||w_z / sigma||
    w_orig = w_z / sigma.reshape(-1)
    norm = float(np.linalg.norm(w_orig))
    unit_dir = (w_orig / max(1e-12, norm)).astype(np.float32)

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "roc_auc": auc,
        "tpr_can_reserve_true": tpr,
        "tnr_can_reserve_false": tnr,
        "n_train": int(n_tr),
        "n_test": int(len(y_te)),
        "test_pos": int(np.sum(pos_mask)),
        "test_neg": int(np.sum(neg_mask)),
        "converged": bool(res.success),
        "unit_direction": unit_dir,
    }


def collect_fixed_snapshots(
    ref_actor: ActorCriticWork3,
    *,
    conditions: list[str],
    max_steps_per_cond: int | None,
) -> list[dict[str, Any]]:
    """沿固定确定性参考轨迹采集固定决策快照与 can_reserve 标签（并预先物化单步参考工人特征）。"""
    specs = load_suite_specs("main_industrial")
    records: list[dict[str, Any]] = []
    for cond in conditions:
        spec = specs[cond]
        env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS)
        proxy = VisibleOnlyEnvProxy(env)
        steps = 0
        while not env._check_terminated():
            if max_steps_per_cond is not None and steps >= max_steps_per_cond:
                break
            snap = proxy.build_model_snapshot(ref_actor, allow_postpone=True, lazy_worker_only=True)
            with torch.inference_mode():
                act, _, _, _ = ref_actor.select_snapshot(snap, deterministic=True)
            assert act is not None
            if snap.candidate_task_keys:
                # 提前固化用于 worker_logits 梯度诊断的单道代表工序的 query_worker_features（零未来泄露）
                rep_idx = (
                    snap.candidate_task_keys.index(act["task_key"])
                    if act.get("branch") == ActionBranch.STATION_EXECUTE
                    else 0
                )
                ctx = snap.team_contexts[rep_idx]
                st_wids = tuple(w.worker_id for w in ctx.workers)
                rep_worker_cond = snap.query_tables[rep_idx].worker_features(
                    st_wids, (), snap.current_time, snap.h0, ref_actor.max_station_workers
                )
                labels = [1 if bool(m[0]) else 0 for m in snap.branch_masks]
                records.append(
                    {
                        "condition": cond,
                        "step_idx": steps,
                        "snapshot": snap,
                        "labels": labels,
                        "has_false_trap": any(y == 0 for y in labels),
                        "rep_task_idx": rep_idx,
                        "rep_worker_cond": rep_worker_cond.detach().cpu().clone(),
                    }
                )
            _, _, terminated, truncated, _ = env.step(act)
            steps += 1
            if terminated or truncated:
                break
        print(
            f"[Collect] {cond}: steps={steps}, snapshots={sum(r['condition']==cond for r in records)}",
            flush=True,
        )
    return records


def split_snapshots_stratified(
    records: list[dict[str, Any]],
    *,
    test_ratio: float = 0.30,
    seed: int = 43,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按快照级分层切分 train/test（杜绝同一步候选泄露，并保证 train/test 均含 can_reserve=False）。"""
    rng = random.Random(int(seed))
    with_trap = [r for r in records if r["has_false_trap"]]
    without_trap = [r for r in records if not r["has_false_trap"]]
    rng.shuffle(with_trap)
    rng.shuffle(without_trap)

    def _split_one(grp: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if len(grp) <= 1:
            return grp, []
        n_te = max(1, min(len(grp) - 1, int(round(len(grp) * test_ratio))))
        return grp[n_te:], grp[:n_te]

    tr1, te1 = _split_one(with_trap)
    tr2, te2 = _split_one(without_trap)
    train_recs = tr1 + tr2
    test_recs = te1 + te2
    if not test_recs and len(train_recs) >= 2:
        test_recs = [train_recs.pop()]
    return train_recs, test_recs


def _encode_snapshot_representations(
    actor: ActorCriticWork3,
    snap: DecisionSnapshot,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """返回 (e_fused, cand_embed [N,H], raw_task_nodes_cand [N,H], worker_nodes)。"""
    _, e_fused, task_nodes, worker_nodes, hier_dict = actor._encode_state_components(
        snap.state_features.to(device),
        snap.time_features.to(device),
        snap.graph_snapshot,
    )
    cand_feats = snap.candidate_task_features.to(device)
    query_task_features = torch.stack(
        [table.best().features(snap.current_time, snap.h0) for table in snap.query_tables]
    )
    meta = {
        "candidate_task_node_indices": snap.candidate_task_node_indices,
        "candidate_aircraft_ids": getattr(snap, "candidate_aircraft_ids", ()),
        "candidate_station_ids": getattr(snap, "candidate_station_ids", ()),
    }
    cand_embed = actor._candidate_embeddings(cand_feats, task_nodes, hier_dict, meta, query_task_features)
    node_idx = torch.as_tensor(snap.candidate_task_node_indices, device=device)
    raw_task_nodes = task_nodes[node_idx] if task_nodes is not None else cand_embed
    return e_fused, cand_embed, raw_task_nodes, worker_nodes


def extract_feature_matrix(
    actor: ActorCriticWork3,
    recs: list[dict[str, Any]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """抽取全部候选工序的 (cand_embed [M,H], graph_task_nodes [M,H], labels [M])。"""
    cand_list: list[np.ndarray] = []
    node_list: list[np.ndarray] = []
    y_list: list[int] = []
    with torch.inference_mode():
        for rec in recs:
            _, cand_embed, raw_nodes, _ = _encode_snapshot_representations(actor, rec["snapshot"], device)
            cand_list.append(cand_embed.detach().cpu().numpy())
            node_list.append(raw_nodes.detach().cpu().numpy())
            y_list.extend(rec["labels"])
    return (
        np.concatenate(cand_list, axis=0).astype(np.float64),
        np.concatenate(node_list, axis=0).astype(np.float64),
        np.asarray(y_list, dtype=np.int64),
    )


def run_causal_readout_diagnostics(
    actor: ActorCriticWork3,
    test_recs: list[dict[str, Any]],
    unit_dir_np: np.ndarray,
    device: torch.device,
    *,
    eps: float = 0.25,
) -> dict[str, Any]:
    """因果读取灵敏度诊断：计算 task/branch/worker 头沿探针法向量的梯度投影与受控方向扰动响应。"""
    u = torch.tensor(unit_dir_np, dtype=torch.float32, device=device)
    u = u / u.norm().clamp_min(1e-12)

    task_proj_abs: list[float] = []
    task_proj_signed: list[float] = []
    task_cos_signed: list[float] = []
    task_cos_abs: list[float] = []
    worker_proj_abs: list[float] = []
    worker_cos_abs: list[float] = []
    branch_proj_signed: list[float] = []

    task_perturb_signed: list[float] = []
    task_perturb_abs: list[float] = []
    worker_perturb_abs: list[float] = []

    trap_total = 0
    trap_picked_base = 0
    trap_picked_after_neg_steer = 0

    for rec in test_recs:
        snap: DecisionSnapshot = rec["snapshot"]
        labels = rec["labels"]
        rep_idx: int = rec["rep_task_idx"]

        with torch.no_grad():
            e_fused_det, cand_embed_det, _, worker_nodes_det = _encode_snapshot_representations(actor, snap, device)

        # 1. task_logits 关于 cand_embed 的梯度投影到探针方向 u
        cand_var = cand_embed_det.detach().clone().requires_grad_(True)
        task_logits = actor._task_logits(e_fused_det, cand_var, None)
        grad_task = torch.autograd.grad(task_logits.sum(), cand_var, retain_graph=False)[0]  # [N, H]
        proj_t = (grad_task * u.unsqueeze(0)).sum(dim=-1)  # [N]
        g_norm_t = grad_task.norm(dim=-1).clamp_min(1e-12)
        cos_t = proj_t / g_norm_t
        task_proj_abs.extend(proj_t.abs().detach().cpu().tolist())
        task_proj_signed.extend(proj_t.detach().cpu().tolist())
        task_cos_signed.extend(cos_t.detach().cpu().tolist())
        task_cos_abs.extend(cos_t.abs().detach().cpu().tolist())

        # 2. branch_logits 差值 (stay - postpone) 与 worker_logits 关于 chosen_task_embed 的梯度投影
        chosen_var = cand_embed_det[rep_idx].detach().clone().requires_grad_(True)
        b_logits = actor.branch_head(torch.cat([e_fused_det, chosen_var], dim=-1))
        grad_b = torch.autograd.grad(b_logits[0] - b_logits[1], chosen_var, retain_graph=False)[0]
        branch_proj_signed.append(float(torch.dot(grad_b, u).item()))

        ctx = snap.team_contexts[rep_idx]
        num_st = len(ctx.workers)
        w_node_ids = snap.worker_node_indices[rep_idx]
        w_bias = (
            actor.worker_graph_score(worker_nodes_det[torch.as_tensor(w_node_ids, device=device)]).squeeze(-1)
            if (worker_nodes_det is not None and w_node_ids)
            else None
        )
        tracker = torch.zeros(actor.max_station_workers, dtype=torch.float32, device=device)
        w_mask = actor._worker_selection_mask(ctx, (), device)
        chosen_var_w = cand_embed_det[rep_idx].detach().clone().requires_grad_(True)
        w_logits = actor._worker_logits(
            e_fused_det, chosen_var_w, tracker, rec["rep_worker_cond"], w_bias, num_st
        )
        valid_w_logits = w_logits[w_mask]
        # 以合法工人最大与均值打分差/和度量选人头对工序探针方向的梯度灵敏度
        grad_w = torch.autograd.grad(valid_w_logits.mean(), chosen_var_w, retain_graph=False)[0]
        proj_w = float(torch.dot(grad_w, u).item())
        worker_proj_abs.append(abs(proj_w))
        worker_cos_abs.append(abs(proj_w) / max(1e-12, float(grad_w.norm().item())))

        # 3. 受控隐表征方向扰动（±eps * u）
        with torch.inference_mode():
            tl_plus = actor._task_logits(e_fused_det, cand_embed_det + eps * u.unsqueeze(0), None)
            tl_minus = actor._task_logits(e_fused_det, cand_embed_det - eps * u.unsqueeze(0), None)
            slope_t = (tl_plus - tl_minus) / (2.0 * eps)
            task_perturb_signed.extend(slope_t.detach().cpu().tolist())
            task_perturb_abs.extend(slope_t.abs().detach().cpu().tolist())

            wl_plus = actor._worker_logits(
                e_fused_det, cand_embed_det[rep_idx] + eps * u, tracker, rec["rep_worker_cond"], w_bias, num_st
            )[w_mask]
            wl_minus = actor._worker_logits(
                e_fused_det, cand_embed_det[rep_idx] - eps * u, tracker, rec["rep_worker_cond"], w_bias, num_st
            )[w_mask]
            worker_perturb_abs.append(float(((wl_plus - wl_minus).abs() / (2.0 * eps)).mean().item()))

            # 陷阱样本反事实干预：对 can_reserve=False 候选沿 -eps*u 强化不可留站信号，观察 argmax 误选率
            if any(y == 0 for y in labels) and any(y == 1 for y in labels):
                trap_total += 1
                base_pick = int(torch.argmax(task_logits.detach()).item())
                if labels[base_pick] == 0:
                    trap_picked_base += 1
                steered = cand_embed_det.clone()
                for idx_c, y_c in enumerate(labels):
                    if y_c == 0:
                        steered[idx_c] = steered[idx_c] - eps * u
                steered_pick = int(torch.argmax(actor._task_logits(e_fused_det, steered, None)).item())
                if labels[steered_pick] == 0:
                    trap_picked_after_neg_steer += 1

    return {
        "eps": float(eps),
        "task_grad_proj_abs_mean": float(np.mean(task_proj_abs)),
        "task_grad_proj_signed_mean": float(np.mean(task_proj_signed)),
        "task_grad_cos_signed_mean": float(np.mean(task_cos_signed)),
        "task_grad_cos_abs_mean": float(np.mean(task_cos_abs)),
        "branch_grad_proj_signed_mean": float(np.mean(branch_proj_signed)),
        "worker_grad_proj_abs_mean": float(np.mean(worker_proj_abs)),
        "worker_grad_cos_abs_mean": float(np.mean(worker_cos_abs)),
        "task_perturb_slope_signed_mean": float(np.mean(task_perturb_signed)),
        "task_perturb_slope_abs_mean": float(np.mean(task_perturb_abs)),
        "worker_perturb_slope_abs_mean": float(np.mean(worker_perturb_abs)),
        "trap_snapshots_in_test": int(trap_total),
        "trap_misselect_rate_base": (
            float(trap_picked_base / trap_total) if trap_total > 0 else float("nan")
        ),
        "trap_misselect_rate_after_neg_steer": (
            float(trap_picked_after_neg_steer / trap_total) if trap_total > 0 else float("nan")
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P0 线性探针 + 因果读取灵敏度诊断")
    parser.add_argument("--arm-t1-ckpt", type=Path, default=DEFAULT_ARM_T1_CKPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--eps", type=float, default=0.25)
    parser.add_argument("--smoke", action="store_true", help="快速烟雾验证模式（仅 680/nominal 前 15 步）")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_all_seeds(int(args.seed), deterministic_torch=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    guard = IntegrityGuard()
    g_start = guard.verify()
    assert g_start["unchanged"] is True

    arm_t1 = load_arm_t1_actor(args.arm_t1_ckpt, device)
    frozen_c43 = load_c43_frozen_actor(device)
    random_enc = build_random_actor(args.seed, device)

    conditions = ["680/nominal"] if args.smoke else list(load_suite_specs("main_industrial").keys())
    max_steps = 15 if args.smoke else None

    records = collect_fixed_snapshots(arm_t1, conditions=conditions, max_steps_per_cond=max_steps)
    train_recs, test_recs = split_snapshots_stratified(records, test_ratio=0.30, seed=args.seed)

    models: list[tuple[str, ActorCriticWork3]] = [
        ("Random-Init", random_enc),
        ("Frozen-C43", frozen_c43),
        ("Arm-T1", arm_t1),
    ]

    model_reports: dict[str, Any] = {}
    for name, actor in models:
        x_tr_cand, x_tr_node, y_tr = extract_feature_matrix(actor, train_recs, device)
        x_te_cand, x_te_node, y_te = extract_feature_matrix(actor, test_recs, device)

        probe_cand = fit_l2_logistic_probe(x_tr_cand, y_tr, x_te_cand, y_te)
        probe_node = fit_l2_logistic_probe(x_tr_node, y_tr, x_te_node, y_te)
        causal = run_causal_readout_diagnostics(
            actor, test_recs, probe_cand["unit_direction"], device, eps=float(args.eps)
        )
        probe_cand_clean = {k: v for k, v in probe_cand.items() if k != "unit_direction"}
        probe_node_clean = {k: v for k, v in probe_node.items() if k != "unit_direction"}
        model_reports[name] = {
            "probe_cand_embed": probe_cand_clean,
            "probe_graph_task_nodes": probe_node_clean,
            "causal_readout": causal,
        }
        print(
            f"[{name}] cand_probe acc={probe_cand_clean['accuracy']:.4f} auc={probe_cand_clean['roc_auc']:.4f} | "
            f"task_grad_signed={causal['task_grad_proj_signed_mean']:+.4f} "
            f"task_grad_abs={causal['task_grad_proj_abs_mean']:.4f} "
            f"cos_signed={causal['task_grad_cos_signed_mean']:+.4f} "
            f"trap_misselect={causal['trap_misselect_rate_base']}",
            flush=True,
        )

    g_end = guard.verify()
    assert g_end["unchanged"] is True

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "device": str(device),
        "conditions": conditions,
        "arm_t1_ckpt": str(args.arm_t1_ckpt),
        "arm_t1_sha256": sha256_file(args.arm_t1_ckpt),
        "num_snapshots_total": len(records),
        "num_snapshots_train": len(train_recs),
        "num_snapshots_test": len(test_recs),
        "integrity_end": g_end,
        "models": model_reports,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# P0 线性探针与因果读取灵敏度诊断报告（`Decodable ≠ Causally Used`）",
        "",
        f"- **生成时间**: `{summary['generated_at']}`（`smoke={args.smoke}`, `seed={args.seed}`, `device={device}`）",
        f"- **评测条件**: `{', '.join(conditions)}`（快照切分：`train={len(train_recs)}` / `test={len(test_recs)}` 严格按步隔离）",
        f"- **IntegrityGuard**: `unchanged={g_end['unchanged']}`, `actor_sha={g_end['actor_critic_sha256'][:12]}...`, `c43_sha={g_end['c43_checkpoint_sha256'][:12]}...`",
        "",
        "## 一、3 编码器 `can_reserve` 线性探针对比（完全相同数据切分）",
        "",
        "| 编码器 | `cand_embed` Acc | `cand_embed` Bal-Acc | `cand_embed` AUC | `task_nodes` Acc | `task_nodes` AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("Random-Init", "Frozen-C43", "Arm-T1"):
        pc = model_reports[name]["probe_cand_embed"]
        pn = model_reports[name]["probe_graph_task_nodes"]
        md.append(
            f"| `{name}` | {pc['accuracy']*100:.2f}% | {pc['balanced_accuracy']*100:.2f}% | "
            f"{pc['roc_auc']:.4f} | {pn['accuracy']*100:.2f}% | {pn['roc_auc']:.4f} |"
        )

    md.extend(
        [
            "",
            f"## 二、策略头因果读取灵敏度（沿探针单位法向量 `u` 的梯度投影与 `±{args.eps}` 受控扰动）",
            "",
            "| 模型 | `task_logits` 有符号梯度投影 | `task_logits` 绝对梯度投影 | `cos(g_task, u)` | `worker_logits` 绝对梯度投影 | `task` 扰动斜率 (有符号/绝对) | 测试集陷阱误选率 (原→负向干预) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in ("Random-Init", "Frozen-C43", "Arm-T1"):
        c = model_reports[name]["causal_readout"]
        md.append(
            f"| `{name}` | {c['task_grad_proj_signed_mean']:+.4f} | {c['task_grad_proj_abs_mean']:.4f} | "
            f"{c['task_grad_cos_signed_mean']:+.4f} | {c['worker_grad_proj_abs_mean']:.4f} | "
            f"{c['task_perturb_slope_signed_mean']:+.4f} / {c['task_perturb_slope_abs_mean']:.4f} | "
            f"{c['trap_misselect_rate_base']:.3f} → {c['trap_misselect_rate_after_neg_steer']:.3f} |"
        )

    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"DONE -> {out_dir / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
