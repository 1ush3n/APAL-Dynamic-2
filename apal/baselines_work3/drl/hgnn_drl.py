"""HGNN-DRL 异构图注意力网络基线模型（基于 Song et al., IEEE T-II 2022）。

使用 PyG HeteroConv + GATv2Conv 对 Task / Worker / Station / Skill 多关系异构边进行消息传递，
配合共享变长双层动作头，原生支持跨规模外推与变长技能工人集合。
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, HeteroConv

from apal.baselines_work3.drl.common_heads import (
    WORK3_NODE_DIMS,
    Work3VariableLengthActionHeads,
)


class HGNNEncoder(nn.Module):
    """多关系异构 GATv2 图编码器。"""

    EDGE_SPECS: tuple[tuple[str, str, str], ...] = (
        ("task", "precedes", "task"),
        ("task", "rev_precedes", "task"),
        ("task", "assigned_to", "station"),
        ("station", "has_task", "task"),
        ("task", "done_by", "worker"),
        ("worker", "does", "task"),
        ("task", "baseline_team", "worker"),
        ("task", "last_published_team", "worker"),
        ("worker", "has_skill", "skill"),
        ("skill", "provided_by", "worker"),
        ("task", "requires", "skill"),
        ("skill", "required_by", "task"),
    )

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = int(hidden_dim)
        out_per_head = self.hidden_dim // int(num_heads)

        self.in_proj = nn.ModuleDict(
            {
                ntype: nn.Sequential(nn.Linear(dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU())
                for ntype, dim in WORK3_NODE_DIMS.items()
            }
        )
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(int(num_layers)):
            conv_map: dict[tuple[str, str, str], nn.Module] = {}
            for et in self.EDGE_SPECS:
                conv_map[et] = GATv2Conv(
                    (self.hidden_dim, self.hidden_dim),
                    out_per_head,
                    heads=int(num_heads),
                    concat=True,
                    add_self_loops=False,
                    bias=True,
                )
            self.convs.append(HeteroConv(conv_map, aggr="sum"))
            self.norms.append(
                nn.ModuleDict({ntype: nn.LayerNorm(self.hidden_dim) for ntype in WORK3_NODE_DIMS})
            )
        self.global_proj = nn.Linear(3 * self.hidden_dim, self.hidden_dim)

    def forward(
        self, data: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码异构图 -> (h_task, h_worker, h_station, g)。"""
        x_dict: dict[str, torch.Tensor] = {}
        dev = data["task"].x.device
        dtype = data["task"].x.dtype
        for ntype in WORK3_NODE_DIMS:
            if ntype in data.node_types and data[ntype].x.shape[0] > 0:
                x_dict[ntype] = self.in_proj[ntype](data[ntype].x)
            else:
                x_dict[ntype] = torch.zeros((1, self.hidden_dim), device=dev, dtype=dtype)

        edge_index_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        for et in data.edge_types:
            ei = data[et].edge_index
            if ei.ndim == 2 and ei.shape[0] == 2 and ei.shape[1] > 0 and et in self.EDGE_SPECS:
                edge_index_dict[et] = ei

        if ("task", "precedes", "task") in edge_index_dict:
            ei_p = edge_index_dict[("task", "precedes", "task")]
            edge_index_dict[("task", "rev_precedes", "task")] = torch.stack([ei_p[1], ei_p[0]], dim=0)
        if ("task", "done_by", "worker") in edge_index_dict:
            ei_w = edge_index_dict[("task", "done_by", "worker")]
            edge_index_dict[("worker", "does", "task")] = torch.stack([ei_w[1], ei_w[0]], dim=0)

        for conv, norm_dict in zip(self.convs, self.norms):
            if edge_index_dict:
                active_conv = HeteroConv(
                    {et: conv.convs[et] for et in edge_index_dict if et in conv.convs},
                    aggr="sum",
                )
                out_dict = active_conv(x_dict, edge_index_dict)
            else:
                out_dict = {}
            next_x: dict[str, torch.Tensor] = {}
            for ntype, prev_x in x_dict.items():
                upd = out_dict.get(ntype)
                if upd is None:
                    next_x[ntype] = norm_dict[ntype](prev_x)
                else:
                    next_x[ntype] = norm_dict[ntype](prev_x + upd)
            x_dict = next_x

        h_t = x_dict["task"]
        h_w = x_dict["worker"]
        h_s = x_dict["station"]
        g = self.global_proj(
            torch.cat(
                [h_t.mean(dim=0, keepdim=True), h_w.mean(dim=0, keepdim=True), h_s.mean(dim=0, keepdim=True)],
                dim=-1,
            )
        )
        assert g.shape == (1, self.hidden_dim)
        return h_t, h_w, h_s, g


class HGNNDRLModel(nn.Module):
    """HGNN-DRL 完整策略-价值模型。"""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = HGNNEncoder(hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
        self.heads = Work3VariableLengthActionHeads(hidden_dim=hidden_dim)

    def encode(self, data: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回编码后的节点与全局表示。"""
        return self.encoder(data)
