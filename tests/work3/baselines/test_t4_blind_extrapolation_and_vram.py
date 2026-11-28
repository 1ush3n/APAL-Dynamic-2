"""T4 终极盲测外推（2338/3182/283_k10/max_w=24）与 RTX 4060 显存警戒线测试。"""
from __future__ import annotations

from typing import Any

import torch
from torch_geometric.data import HeteroData

from apal.baselines_work3.drl import (
    WORK3_NODE_DIMS,
    DanielAPALModel,
    GraphDDQNModel,
    HGNNDRLModel,
    L2DAPALModel,
    Work3GraphCache,
)
from apal.baselines_work3.drl.common_heads import extract_macro_candidates
from apal.baselines_work3.harness import build_work3_env
from apal.baselines_work3.method_comparisons import HADDRLModel
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy


def _make_synthetic_hetero_graph(
    *,
    num_tasks: int,
    num_workers: int,
    num_stations: int = 5,
    device: torch.device,
) -> HeteroData:
    """构建任意规模合成 APAL 异构图，验证 283_k10 (2830 工序) 与 max_w=24 站位零越界。"""
    data = HeteroData()
    data["task"].x = torch.randn(num_tasks, WORK3_NODE_DIMS["task"], device=device)
    data["worker"].x = torch.randn(num_workers, WORK3_NODE_DIMS["worker"], device=device)
    data["station"].x = torch.randn(num_stations, WORK3_NODE_DIMS["station"], device=device)
    data["skill"].x = torch.randn(5, WORK3_NODE_DIMS["skill"], device=device)

    # 链式稀疏先序边（O(N_t) 稀疏边，绝无稠密 [N_t, N_t] 分配）
    src_t = torch.arange(0, max(0, num_tasks - 1), device=device, dtype=torch.long)
    dst_t = src_t + 1
    data["task", "precedes", "task"].edge_index = torch.stack([src_t, dst_t], dim=0)

    t_all = torch.arange(num_tasks, device=device, dtype=torch.long)
    s_all = t_all % num_stations
    data["task", "assigned_to", "station"].edge_index = torch.stack([t_all, s_all], dim=0)
    data["station", "has_task", "task"].edge_index = torch.stack([s_all, t_all], dim=0)

    w_all = t_all % num_workers
    data["task", "done_by", "worker"].edge_index = torch.stack([t_all, w_all], dim=0)
    w_ids = torch.arange(num_workers, device=device, dtype=torch.long)
    sk_w = w_ids % 5
    data["worker", "has_skill", "skill"].edge_index = torch.stack([w_ids, sk_w], dim=0)
    data["skill", "provided_by", "worker"].edge_index = torch.stack([sk_w, w_ids], dim=0)
    sk_t = t_all % 5
    data["task", "requires", "skill"].edge_index = torch.stack([t_all, sk_t], dim=0)
    data["skill", "required_by", "task"].edge_index = torch.stack([sk_t, t_all], dim=0)
    return data


def test_t4_blind_extrapolation_2338_3182_and_maxw24_vram(
    blind_specs: dict[str, dict[str, Any]],
) -> None:
    """验证盲测 2338/3182 环境构建、283_k10 (2830 工序) 峰值显存 < 2000 MB 与 max_w=24 站位无 16 人截断。"""
    assert set(blind_specs.keys()) >= {
        "2338/nominal",
        "2338/public_release",
        "3182/nominal",
        "3182/public_release",
    }

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        L2DAPALModel(hidden_dim=64, num_layers=2).to(dev),
        HGNNDRLModel(hidden_dim=64, num_layers=2, num_heads=4).to(dev),
        DanielAPALModel(hidden_dim=64, num_layers=2, num_heads=4).to(dev),
        GraphDDQNModel(hidden_dim=64, num_layers=2, num_heads=2).to(dev),
        HADDRLModel(hidden_dim=64, num_layers=2, num_heads=4).to(dev),
    ]

    # 1. 在真实 2338 与 3182 工艺数据上验证全模型零样本单步前向
    cache = Work3GraphCache()
    for cond in ("2338/public_release", "3182/public_release"):
        env = build_work3_env(blind_specs[cond], weights=WORK3_OFFICIAL_WEIGHTS)
        proxy = VisibleOnlyEnvProxy(env)
        g_cpu, builder = cache.build_observation(proxy, include_role_facts=False)
        cands = extract_macro_candidates(proxy, builder)
        g_dev = g_cpu.to(dev)
        for m in models:
            with torch.inference_mode():
                h_t, h_w, h_s, g = m.encode(g_dev)
                logits = m.heads.score_macro_candidates(h_t, h_s, g, cands)
                assert logits.shape == (len(cands),) and torch.isfinite(logits).all()

    # 2. 在 283_k10 (N_t = 2830) 与单站 24 名合格工人 (max_w=24 > 16) 上跑前向 + 反传，核查显存 < 2000 MB
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    big_graph = _make_synthetic_hetero_graph(num_tasks=2830, num_workers=120, num_stations=5, device=dev)
    station_24_workers = list(range(24))  # 刻意超越原生 actor_critic 的 16 人上限

    for m in models:
        m.train()
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_t, h_w, h_s, g = m.encode(big_graph)
            w_logits = m.heads.score_worker_candidates(
                h_t,
                h_w,
                h_s,
                g,
                task_idx=0,
                station_idx=0,
                candidate_worker_indices=station_24_workers,
                selected_worker_indices=(),
            )
            val = m.heads.estimate_value(g)
            assert w_logits.shape == (24,)
            loss = (w_logits.mean() + val).float()
        loss.backward()
        m.zero_grad(set_to_none=True)

    if dev.type == "cuda":
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        assert peak_mb < 2000.0, f"283_k10 峰值显存超限: {peak_mb:.1f} MB >= 2000 MB"
