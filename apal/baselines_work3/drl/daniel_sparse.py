"""稀疏双分支 DANIEL-APAL 模型（严格零 [N_t, N_t] 稠密矩阵分配）。

参考：Wang et al., "DANIEL: Dual Attention Network with Flexible Job-Shop Scheduling" (IEEE TNNLS 2023)
针对 APAL-Dynamic-2 双资源协同调度改造要点：
1. 工序先序图分支（Operation/Precedence Branch）：仅沿稀疏双向先序边 ("task", "precedes", "task") 做多头稀疏图注意力；
2. 双资源二分异构分支（Resource/Dual-Resource Branch）：沿稀疏 ("task"<->"worker")、("task"<->"station")、("worker"<->"skill")、("task"<->"skill") 边做多头稀疏注意力；
3. 全程使用 index_select + PyG sparse softmax + index_add_，严禁生成 [N_t, N_t] 稠密注意力张量，确保 2338/3182 与 283_k10 (2830 工序) 峰值显存远低于 2000 MB。
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from einops import rearrange
from torch_geometric.utils import softmax as pyg_softmax

from apal.baselines_work3.drl.common_heads import (
    WORK3_NODE_DIMS,
    Work3VariableLengthActionHeads,
)


class SparseEdgeMultiHeadAttn(nn.Module):
    """基于稀疏边索引 (src -> dst) 的多头注意力消息传递层（零稠密矩阵）。"""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0, f"hidden_dim={hidden_dim} 必须整除 num_heads={num_heads}"
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads

        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

    def forward(
        self,
        x_src: torch.Tensor,
        x_dst: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """在稀疏边上聚合消息，输入 [N_src, D], [N_dst, D], [2, E]，输出 [N_dst, D]。"""
        assert x_src.ndim == 2 and x_src.shape[1] == self.hidden_dim
        assert x_dst.ndim == 2 and x_dst.shape[1] == self.hidden_dim
        assert edge_index.ndim == 2 and edge_index.shape[0] == 2

        num_dst = int(x_dst.shape[0])
        if edge_index.shape[1] == 0:
            return torch.zeros_like(x_dst)

        src_idx = edge_index[0]  # [E]
        dst_idx = edge_index[1]  # [E]

        # [N_dst, D] -> [N_dst, H, d_h], [N_src, D] -> [N_src, H, d_h]
        q_all = rearrange(self.q_proj(x_dst), "n (h d) -> n h d", h=self.num_heads, d=self.head_dim)
        k_all = rearrange(self.k_proj(x_src), "n (h d) -> n h d", h=self.num_heads, d=self.head_dim)
        v_all = rearrange(self.v_proj(x_src), "n (h d) -> n h d", h=self.num_heads, d=self.head_dim)

        q_e = q_all.index_select(0, dst_idx)  # [E, H, d_h]
        k_e = k_all.index_select(0, src_idx)  # [E, H, d_h]
        v_e = v_all.index_select(0, src_idx)  # [E, H, d_h]

        scores_e = (q_e * k_e).sum(dim=-1) / math.sqrt(float(self.head_dim))  # [E, H]
        attn_e = pyg_softmax(scores_e, dst_idx, num_nodes=num_dst)  # [E, H]
        msg_e = v_e * attn_e.unsqueeze(-1)  # [E, H, d_h]

        agg = torch.zeros((num_dst, self.num_heads, self.head_dim), device=x_dst.device, dtype=msg_e.dtype)
        agg.index_add_(0, dst_idx, msg_e)
        out = self.out_proj(rearrange(agg, "n h d -> n (h d)"))  # [N_dst, D]
        assert out.shape == (num_dst, self.hidden_dim)
        return out


class _DanielDualBlock(nn.Module):
    """单层 DANIEL 稀疏双分支交互块（先序图分支 + 双资源异构分支）。"""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        # 先序分支（前驱->后继 与 后继->前驱 两条稀疏注意力）
        self.prec_fwd = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)
        self.prec_bwd = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)
        self.norm_task_op = nn.LayerNorm(hidden_dim)

        # 资源异构分支
        self.res_station_to_task = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)
        self.res_worker_to_task = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)
        self.res_task_to_station = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)
        self.res_task_to_worker = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)
        self.res_skill_to_worker = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)
        self.res_worker_to_skill = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)
        self.res_skill_to_task = SparseEdgeMultiHeadAttn(hidden_dim, num_heads)

        self.norm_task_res = nn.LayerNorm(hidden_dim)
        self.norm_worker = nn.LayerNorm(hidden_dim)
        self.norm_station = nn.LayerNorm(hidden_dim)
        self.norm_skill = nn.LayerNorm(hidden_dim)

        self.task_ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm_task_ffn = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_task: torch.Tensor,
        h_worker: torch.Tensor,
        h_station: torch.Tensor,
        h_skill: torch.Tensor,
        edge_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行一层双分支稀疏消息传递。"""
        dev = h_task.device
        empty_edge = torch.empty((2, 0), device=dev, dtype=torch.long)

        # 1. 工序先序 DAG 双向稀疏注意力
        prec_ei = edge_dict.get(("task", "precedes", "task"), empty_edge)
        rev_prec_ei = torch.stack([prec_ei[1], prec_ei[0]], dim=0) if prec_ei.shape[1] > 0 else empty_edge
        h_t_op = self.norm_task_op(
            h_task + self.prec_fwd(h_task, h_task, prec_ei) + self.prec_bwd(h_task, h_task, rev_prec_ei)
        )

        # 2. 双资源稀疏注意力（station / worker / skill）
        s2t_ei = edge_dict.get(("station", "has_task", "task"), empty_edge)
        t2s_ei = edge_dict.get(("task", "assigned_to", "station"), empty_edge)
        t2w_ei = edge_dict.get(("task", "done_by", "worker"), empty_edge)
        w2t_ei = torch.stack([t2w_ei[1], t2w_ei[0]], dim=0) if t2w_ei.shape[1] > 0 else empty_edge
        sk2w_ei = edge_dict.get(("skill", "provided_by", "worker"), empty_edge)
        w2sk_ei = edge_dict.get(("worker", "has_skill", "skill"), empty_edge)
        sk2t_ei = edge_dict.get(("skill", "required_by", "task"), empty_edge)

        h_t_next = self.norm_task_res(
            h_t_op
            + self.res_station_to_task(h_station, h_t_op, s2t_ei)
            + self.res_worker_to_task(h_worker, h_t_op, w2t_ei)
            + self.res_skill_to_task(h_skill, h_t_op, sk2t_ei)
        )
        h_t_next = self.norm_task_ffn(h_t_next + self.task_ffn(h_t_next))

        h_w_next = self.norm_worker(
            h_worker
            + self.res_task_to_worker(h_t_op, h_worker, t2w_ei)
            + self.res_skill_to_worker(h_skill, h_worker, sk2w_ei)
        )
        h_s_next = self.norm_station(h_station + self.res_task_to_station(h_t_op, h_station, t2s_ei))
        h_sk_next = self.norm_skill(h_skill + self.res_worker_to_skill(h_worker, h_skill, w2sk_ei))
        return h_t_next, h_w_next, h_s_next, h_sk_next


class SparseDanielEncoder(nn.Module):
    """多层稀疏 DANIEL 双分支图编码器（支持任意规模工序、工人与站位图）。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.task_in = nn.Sequential(nn.Linear(WORK3_NODE_DIMS["task"], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.worker_in = nn.Sequential(nn.Linear(WORK3_NODE_DIMS["worker"], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.station_in = nn.Sequential(nn.Linear(WORK3_NODE_DIMS["station"], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.skill_in = nn.Sequential(nn.Linear(WORK3_NODE_DIMS["skill"], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.blocks = nn.ModuleList([_DanielDualBlock(hidden_dim, num_heads) for _ in range(int(num_layers))])
        self.global_proj = nn.Linear(3 * hidden_dim, hidden_dim)

    def forward(
        self, data: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码异构图 data -> (h_task [N_t, D], h_worker [N_w, D], h_station [N_s, D], g [1, D])。"""
        h_task = self.task_in(data["task"].x)
        h_worker = self.worker_in(data["worker"].x)
        h_station = self.station_in(data["station"].x)
        if "skill" in data.node_types and data["skill"].x.shape[0] > 0:
            h_skill = self.skill_in(data["skill"].x)
        else:
            h_skill = torch.zeros((1, self.hidden_dim), device=h_task.device, dtype=h_task.dtype)

        edge_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        for et in data.edge_types:
            edge_dict[et] = data[et].edge_index

        for blk in self.blocks:
            h_task, h_worker, h_station, h_skill = blk(h_task, h_worker, h_station, h_skill, edge_dict)

        t_pool = h_task.mean(dim=0, keepdim=True)  # [1, D]
        w_pool = h_worker.mean(dim=0, keepdim=True)  # [1, D]
        s_pool = h_station.mean(dim=0, keepdim=True)  # [1, D]
        g = self.global_proj(torch.cat([t_pool, w_pool, s_pool], dim=-1))  # [1, D]
        assert g.shape == (1, self.hidden_dim)
        return h_task, h_worker, h_station, g


class DanielAPALModel(nn.Module):
    """DANIEL-APAL 完整策略-价值模型（稀疏双分支编码 + 变长双层动作头）。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = SparseDanielEncoder(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
        self.heads = Work3VariableLengthActionHeads(hidden_dim=hidden_dim)

    def encode(self, data: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回编码后的节点与全局表示。"""
        return self.encoder(data)
