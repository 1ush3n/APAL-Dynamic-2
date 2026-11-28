"""工作三外部图神经网络 DRL SOTA 基线模块（Stage 4）。

所有模型严格遵循：
1. 变长节点与变长合格工人注意力评分（严禁硬编码 max_w=16 或固定任务数），原生支持 2338/3182 零样本跨规模外推；
2. 仅通过 VisibleOnlyEnvProxy 观测已触发历史事件，零未来信息泄露；
3. 支持 PyTorch Lightning 训练、BF16 混合精度、micro_batch=16 × accum=4 与 Phase A -> Phase B 断点精确续训。
"""
from __future__ import annotations

from apal.baselines_work3.drl.common_heads import (
    WORK3_NODE_DIMS,
    ExactResumeCheckpointer,
    Work3GraphCache,
    Work3VariableLengthActionHeads,
)
from apal.baselines_work3.drl.daniel_sparse import (
    DanielAPALModel,
    SparseDanielEncoder,
    SparseEdgeMultiHeadAttn,
)
from apal.baselines_work3.drl.graph_ddqn import (
    CompactReplayBuffer,
    GraphDDQNAPALAgent,
    GraphDDQNModel,
)
from apal.baselines_work3.drl.hgnn_drl import HGNNDRLModel, HGNNEncoder
from apal.baselines_work3.drl.l2d_ppo import L2DAPALModel, L2DEncoder
from apal.baselines_work3.drl.lightning_ppo import (
    Work3BaselinePPOLightningModule,
    Work3DRLPolicyWrapper,
    Work3RolloutBuffer,
    build_drl_model,
    collect_ppo_rollout,
    train_ppo_two_stage,
)
from apal.baselines_work3.drl.training_scenarios import (
    build_drl_training_specs,
    collect_locked_eval_scenario_fingerprints,
    compute_scenario_sha256,
)

__all__ = [
    "WORK3_NODE_DIMS",
    "ExactResumeCheckpointer",
    "Work3GraphCache",
    "Work3VariableLengthActionHeads",
    "SparseEdgeMultiHeadAttn",
    "SparseDanielEncoder",
    "DanielAPALModel",
    "L2DEncoder",
    "L2DAPALModel",
    "HGNNEncoder",
    "HGNNDRLModel",
    "CompactReplayBuffer",
    "GraphDDQNModel",
    "GraphDDQNAPALAgent",
    "Work3RolloutBuffer",
    "Work3BaselinePPOLightningModule",
    "Work3DRLPolicyWrapper",
    "build_drl_model",
    "collect_ppo_rollout",
    "train_ppo_two_stage",
    "build_drl_training_specs",
    "collect_locked_eval_scenario_fingerprints",
    "compute_scenario_sha256",
]
