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

        t_ptr = getattr(data["task"], "ptr", None)
        is_batched = t_ptr is not None and int(t_ptr.numel()) > 1
        partial_edge_node_masks: dict[tuple[str, str, str], torch.Tensor] = {}
        if is_batched and edge_index_dict:
            num_graphs = int(t_ptr.numel()) - 1
            for et, ei in edge_index_dict.items():
                dst_type = et[2]
                dst_batch = getattr(data[dst_type], "batch", None)
                if dst_batch is None:
                    continue
                has_edge = torch.zeros(num_graphs, dtype=torch.bool, device=dev)
                has_edge[dst_batch[ei[1]]] = True
                if not bool(has_edge.all().item()):
                    partial_edge_node_masks[et] = has_edge[dst_batch].unsqueeze(-1)

        for conv, norm_dict in zip(self.convs, self.norms):
            if edge_index_dict:
                if not partial_edge_node_masks:
                    active_conv = HeteroConv(
                        {et: conv.convs[et] for et in edge_index_dict if et in conv.convs},
                        aggr="sum",
                    )
                    out_dict = active_conv(x_dict, edge_index_dict)
                else:
                    # 对仅在部分子图出现的边类（如 done_by/does），屏蔽无该边子图的节点输出，
                    # 防止 GATv2Conv.bias 泄漏到空边子图，确保合批前向与反向梯度与逐图 100% 等价
                    out_dict = {}
                    for et, ei in edge_index_dict.items():
                        if et not in conv.convs:
                            continue
                        src_t, _, dst_t = et
                        edge_out = conv.convs[et]((x_dict[src_t], x_dict[dst_t]), ei)
                        node_mask = partial_edge_node_masks.get(et)
                        if node_mask is not None:
                            edge_out = edge_out * node_mask.to(edge_out.dtype)
                        prev_out = out_dict.get(dst_t)
                        out_dict[dst_t] = edge_out if prev_out is None else (prev_out + edge_out)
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
        if is_batched:
            # PyG Batch 合批模式：按各子图 ptr 逐图求均值，确保与逐图编码在 FP32 下逐位等价
            w_ptr = data["worker"].ptr
            s_ptr = data["station"].ptr
            num_graphs = int(t_ptr.numel()) - 1
            pooled = torch.stack(
                [
                    torch.cat(
                        [
                            h_t[int(t_ptr[i]) : int(t_ptr[i + 1])].mean(dim=0),
                            h_w[int(w_ptr[i]) : int(w_ptr[i + 1])].mean(dim=0),
                            h_s[int(s_ptr[i]) : int(s_ptr[i + 1])].mean(dim=0),
                        ],
                        dim=-1,
                    )
                    for i in range(num_graphs)
                ],
                dim=0,
            )  # [B, 3D]
            g = self.global_proj(pooled)  # [B, D]
            assert g.shape == (num_graphs, self.hidden_dim)
            return h_t, h_w, h_s, g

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
