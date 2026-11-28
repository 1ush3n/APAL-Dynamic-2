"""L2D-APAL 稀疏 GIN 图强化学习基线模型（基于 Zhang et al., NeurIPS 2020 L2D）。

将原单机析取图 L2D 的 GIN 邻域消息传递扩展到 APAL-Dynamic-2 双资源同步脉动场景，
复用统一变长动作头，实现零固定维度限制的跨规模外推。
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from apal.baselines_work3.drl.common_heads import (
    WORK3_NODE_DIMS,
    Work3VariableLengthActionHeads,
)


class _SparseGINStep(nn.Module):
    """轻量稀疏 GIN 更新步（自节点特征 + 稀疏入边邻居求和 + MLP）。"""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        x_src: torch.Tensor,
        x_dst: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        include_self: bool = True,
    ) -> torch.Tensor:
        """在稀疏边上做 GIN 求和聚合，返回与 x_dst 同形状的增量特征。"""
        num_dst = int(x_dst.shape[0])
        agg = torch.zeros_like(x_dst)
        if edge_index.ndim == 2 and edge_index.shape[0] == 2 and edge_index.shape[1] > 0:
            src_idx = edge_index[0]
            dst_idx = edge_index[1]
            agg.index_add_(0, dst_idx, x_src.index_select(0, src_idx))
        if include_self:
            comb = (1.0 + self.eps) * x_dst + agg
        else:
            comb = x_dst + agg
        out = self.mlp(comb)
        assert out.shape == (num_dst, self.hidden_dim)
        return out


class L2DEncoder(nn.Module):
    """L2D 风格多层稀疏 GIN 编码器。"""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.task_in = nn.Sequential(nn.Linear(WORK3_NODE_DIMS["task"], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.worker_in = nn.Sequential(nn.Linear(WORK3_NODE_DIMS["worker"], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.station_in = nn.Sequential(nn.Linear(WORK3_NODE_DIMS["station"], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.prec_layers = nn.ModuleList([_SparseGINStep(hidden_dim) for _ in range(int(num_layers))])
        self.rev_prec_layers = nn.ModuleList([_SparseGINStep(hidden_dim) for _ in range(int(num_layers))])
        self.station_to_task = nn.ModuleList([_SparseGINStep(hidden_dim) for _ in range(int(num_layers))])
        self.task_to_station = nn.ModuleList([_SparseGINStep(hidden_dim) for _ in range(int(num_layers))])
        self.task_to_worker = nn.ModuleList([_SparseGINStep(hidden_dim) for _ in range(int(num_layers))])
        self.worker_to_task = nn.ModuleList([_SparseGINStep(hidden_dim) for _ in range(int(num_layers))])
        self.norm_t = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(int(num_layers))])
        self.norm_w = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(int(num_layers))])
        self.norm_s = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(int(num_layers))])
        self.global_proj = nn.Linear(3 * hidden_dim, hidden_dim)

    def forward(
        self, data: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码异构图 -> (h_task, h_worker, h_station, g)。"""
        h_t = self.task_in(data["task"].x)
        h_w = self.worker_in(data["worker"].x)
        h_s = self.station_in(data["station"].x)
        dev = h_t.device
        empty_edge = torch.empty((2, 0), device=dev, dtype=torch.long)

        prec_ei = data["task", "precedes", "task"].edge_index if ("task", "precedes", "task") in data.edge_types else empty_edge
        rev_prec_ei = torch.stack([prec_ei[1], prec_ei[0]], dim=0) if prec_ei.shape[1] > 0 else empty_edge
        s2t_ei = data["station", "has_task", "task"].edge_index if ("station", "has_task", "task") in data.edge_types else empty_edge
        t2s_ei = data["task", "assigned_to", "station"].edge_index if ("task", "assigned_to", "station") in data.edge_types else empty_edge
        t2w_ei = data["task", "done_by", "worker"].edge_index if ("task", "done_by", "worker") in data.edge_types else empty_edge
        w2t_ei = torch.stack([t2w_ei[1], t2w_ei[0]], dim=0) if t2w_ei.shape[1] > 0 else empty_edge

        for i in range(len(self.prec_layers)):
            t_msg = (
                self.prec_layers[i](h_t, h_t, prec_ei, include_self=True)
                + self.rev_prec_layers[i](h_t, h_t, rev_prec_ei, include_self=False)
                + self.station_to_task[i](h_s, h_t, s2t_ei, include_self=False)
                + self.worker_to_task[i](h_w, h_t, w2t_ei, include_self=False)
            )
            w_msg = self.task_to_worker[i](h_t, h_w, t2w_ei, include_self=True)
            s_msg = self.task_to_station[i](h_t, h_s, t2s_ei, include_self=True)
            h_t = self.norm_t[i](h_t + t_msg)
            h_w = self.norm_w[i](h_w + w_msg)
            h_s = self.norm_s[i](h_s + s_msg)

        g = self.global_proj(
            torch.cat(
                [h_t.mean(dim=0, keepdim=True), h_w.mean(dim=0, keepdim=True), h_s.mean(dim=0, keepdim=True)],
                dim=-1,
            )
        )
        assert g.shape == (1, self.hidden_dim)
        return h_t, h_w, h_s, g


class L2DAPALModel(nn.Module):
    """L2D-APAL 完整策略-价值模型。"""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.encoder = L2DEncoder(hidden_dim=hidden_dim, num_layers=num_layers)
        self.heads = Work3VariableLengthActionHeads(hidden_dim=hidden_dim)

    def encode(self, data: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回编码后的节点与全局表示。"""
        return self.encoder(data)
