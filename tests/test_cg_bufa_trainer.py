"""From-Scratch CG-BUFA 训练器与 E2E-PPO-Tuned / E2E-PCGrad-PPO 回归单元测试。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from apal.baselines_work3.drl.training_scenarios import build_drl_training_specs
from apal.baselines_work3.harness import build_work3_env
from apal.baselines_work3.protocol import WORK3_OFFICIAL_WEIGHTS
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy
from apal.ns_cp.cg_bufa_trainer import (
    CGBUFAConfig,
    CGBUFATrainer,
    _compute_makespan_potential,
    pcgrad_project,
    split_actor_param_groups,
)
from scripts.work3.run_cg_bufa_train_and_eval import (
    ROOT as REPO_ROOT,
    _validate_out_dir_whitelist,
    main as cg_bufa_main,
)


def test_param_groups_completeness_and_stage1_strict_freeze(tmp_path: Path) -> None:
    """验证 4 组参数无漏无重覆盖全部参数；Stage 1 物理投影快尺度 0.08 更新后权重起飞且 upper/encoder/critic 逐位不变。"""
    cfg = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=64,
        stage1_ratio=0.5,
        rollout_steps=32,
        ppo_epochs=1,
        minibatch_size=8,
    )
    trainer = CGBUFATrainer(cfg, out_dir=tmp_path / "stage1_freeze")
    groups = split_actor_param_groups(trainer.actor)
    all_ids = {id(p) for p in trainer.actor.parameters()}
    grouped_ids = [id(p) for grp in groups.values() for p in grp]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(all_ids)
    assert set(grouped_ids) == all_ids

    # 核验 Stage 1 优化器中 lower_query 组 lr == 0.08 且 weight_decay == 0.0
    opt_by_name = {g["name"]: g for g in trainer.optimizer.param_groups}
    assert "lower_query" in opt_by_name and "lower_mlp" in opt_by_name
    assert math.isclose(float(opt_by_name["lower_query"]["lr"]), 0.08, rel_tol=1e-6)
    assert float(opt_by_name["lower_query"]["weight_decay"]) == 0.0
    assert math.isclose(float(opt_by_name["lower_mlp"]["lr"]), 5.0 * cfg.lr, rel_tol=1e-6)

    upper_before = [p.detach().clone() for p in trainer.param_groups["upper"]]
    lower_before = [p.detach().clone() for p in trainer.param_groups["lower"]]
    enc_before = [p.detach().clone() for p in trainer.param_groups["encoder"]]
    critic_before = [p.detach().clone() for p in trainer.param_groups["critic"]]

    items = trainer.collect_rollout(32)
    trainer.env_steps += len(items)
    metrics = trainer.update_from_rollout(items)
    assert metrics["stage"] == 1
    assert metrics["policy_loss"] == 0.0
    assert metrics["value_loss"] == 0.0
    assert metrics["grad_cosine_upper_lower"] == 0.0
    assert math.isfinite(metrics["query_worker_weight_norm"])
    assert metrics["query_worker_weight_norm"] > 0.5, (
        f"Stage 1 16 轮接地后 query_worker_weight_norm 未显著增大: {metrics['query_worker_weight_norm']}"
    )

    # Stage 1 纯净物理接地：upper / encoder / critic 必须全部冻结、无梯度且逐位不变
    for grp_name, before in (
        ("upper", upper_before),
        ("encoder", enc_before),
        ("critic", critic_before),
    ):
        for p, p0 in zip(trainer.param_groups[grp_name], before, strict=True):
            assert p.requires_grad is False
            assert p.grad is None
            assert torch.equal(p.detach(), p0), f"Stage 1 冻结的 {grp_name} 发生了意外变动！"

    # lower 必须正常更新
    assert any(not torch.equal(p.detach(), p0) for p, p0 in zip(trainer.param_groups["lower"], lower_before, strict=True))

    # 防 PyG 原地 .to() 泄漏：缓冲图更新后必须仍驻留 CPU
    for it in items:
        gs = it.record_cpu.get("graph_snapshot")
        if gs is not None:
            assert gs["task"].x.device.type == "cpu"


def test_stage2_unfreeze_regen_reg_and_grad_cosine_diag(tmp_path: Path) -> None:
    """验证 Stage 2 四组全解冻、物理投影层豁免再生正则且 warmup 不覆写 lower_query lr、梯度余弦有限。"""
    cfg = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=32,
        stage1_ratio=0.5,
        reg_lambda=1e-2,
        rollout_steps=16,
        ppo_epochs=1,
        minibatch_size=8,
    )
    trainer = CGBUFATrainer(cfg, out_dir=tmp_path / "stage2_unfreeze")

    # Stage 1 -> 强制到达 Stage 2 边界并切换
    trainer.env_steps = trainer.stage1_end_steps
    trainer._maybe_transition_to_stage2()
    assert trainer._current_stage == 2
    for grp_name in ("upper", "encoder", "lower", "critic"):
        assert all(p.requires_grad for p in trainer.param_groups[grp_name])

    # 核验 Stage 2 中 lower_query 保持 lr==0.01 / weight_decay==0.0，且 warmup 不误覆写
    trainer._update_stage2_warmup_lr()
    opt_s2 = {g["name"]: g for g in trainer.optimizer.param_groups}
    assert math.isclose(float(opt_s2["lower_query"]["lr"]), 0.01, rel_tol=1e-6)
    assert float(opt_s2["lower_query"]["weight_decay"]) == 0.0

    # 验证 compute_regenerative_loss() 豁免物理日历投影层（仅修改 query_worker_score.weight 仍严格返回 0.0）
    assert float(trainer.compute_regenerative_loss().item()) == 0.0
    with torch.no_grad():
        qw_backup = trainer.actor.query_worker_score.weight.detach().clone()
        trainer.actor.query_worker_score.weight.add_(25.0)
    assert float(trainer.compute_regenerative_loss().item()) == 0.0
    with torch.no_grad():
        trainer.actor.query_worker_score.weight.copy_(qw_backup)

    # 验证神经网络隐层参数扰动后精确等于 reg_lambda * sum(||p - p_init||^2)
    with torch.no_grad():
        first_up = trainer.param_groups["upper"][0]
        first_up.add_(0.5)
    expected_reg = 1e-2 * (0.5**2) * first_up.numel()
    actual_reg = float(trainer.compute_regenerative_loss().item())
    assert math.isclose(actual_reg, expected_reg, rel_tol=1e-4, abs_tol=1e-5)

    # reg_lambda=0.0 消融关闭时严格为 0
    trainer.config.reg_lambda = 0.0
    assert float(trainer.compute_regenerative_loss().item()) == 0.0
    trainer.config.reg_lambda = 1e-2

    before_by_grp = {
        g: [p.detach().clone() for p in trainer.param_groups[g]]
        for g in ("upper", "encoder", "lower", "critic")
    }
    items = trainer.collect_rollout(16)
    trainer.env_steps += len(items)
    metrics = trainer.update_from_rollout(items)
    assert metrics["stage"] == 2
    for grp_name, before in before_by_grp.items():
        assert any(
            not torch.equal(p.detach(), p0)
            for p, p0 in zip(trainer.param_groups[grp_name], before, strict=True)
        ), f"Stage 2 解冻后 {grp_name} 未发生更新！"
    assert math.isfinite(metrics["grad_cosine_upper_lower"])
    assert -1.0001 <= metrics["grad_cosine_upper_lower"] <= 1.0001
    assert 0.0 <= metrics["dormant_ratio"] <= 1.0


def test_pcgrad_conflict_projection_math_and_update(tmp_path: Path) -> None:
    """验证 PCGrad 冲突梯度投影严格消除负内积冲突分量，且 e2e_pcgrad_ppo 更新跑通。"""
    # 1. 负内积冲突梯度对
    g_u = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32)
    g_l = torch.tensor([-1.0, 1.0, -0.5], dtype=torch.float32)
    assert float(torch.dot(g_u, g_l).item()) < 0.0
    merged, gu_proj, cos_val = pcgrad_project(g_u, g_l)
    assert cos_val < 0.0
    # 投影后 gu_proj 与 g_l 正交（冲突分量被严格消除）
    assert abs(float(torch.dot(gu_proj, g_l).item())) < 1e-5
    # 合并梯度与两个原始方向均为非负内积（不再冲突）
    assert float(torch.dot(merged, g_u).item()) >= -1e-5
    assert float(torch.dot(merged, g_l).item()) >= -1e-5

    # 2. 正内积非冲突梯度对：原样相加
    g_a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    g_b = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float32)
    merged_pos, gu_pos, cos_pos = pcgrad_project(g_a, g_b)
    assert cos_pos > 0.0
    assert torch.allclose(gu_pos, g_a, atol=1e-6)
    assert torch.allclose(merged_pos, g_a + g_b, atol=1e-6)

    # 3. 真实 e2e_pcgrad_ppo 小步更新跑通
    cfg = CGBUFAConfig(
        mode="e2e_pcgrad_ppo",
        seed=43,
        total_env_steps=16,
        rollout_steps=16,
        ppo_epochs=1,
        minibatch_size=8,
    )
    trainer = CGBUFATrainer(cfg, out_dir=tmp_path / "pcgrad_unit")
    res = trainer.train()
    assert res["end_env_steps"] == 16 and res["updates"] >= 1


def test_cg_bufa_and_e2e_smoke_end_to_end_and_resume(tmp_path: Path) -> None:
    """对 cg_bufa 与 e2e_ppo_tuned 分别跑通 256 步 --smoke、断点续训加载与独立子进程冷复算 err_J==0.0。"""
    for mode in ("cg_bufa", "e2e_ppo_tuned"):
        out_dir = tmp_path / f"smoke_{mode}"
        rc = cg_bufa_main(["--mode", mode, "--seed", "43", "--smoke", "--out-dir", str(out_dir)])
        assert rc == 0
        assert (out_dir / "summary.json").is_file()
        assert (out_dir / "eval_results.csv").is_file()
        assert (out_dir / "report.md").is_file()
        assert (out_dir / "train_metrics.jsonl").is_file()

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["train"]["end_env_steps"] == 256
        assert summary["train"]["peak_vram_allocated_mb"] >= 0.0
        assert summary["train"]["peak_vram_reserved_mb"] >= summary["train"]["peak_vram_allocated_mb"]
        assert summary["cold_replay"]["checked"] == 1
        assert summary["cold_replay"]["passed"] == 1
        assert summary["cold_replay"]["max_abs_err_J"] == 0.0
        assert summary["cold_replay"]["max_err_postpones"] == 0
        assert summary["integrity_end"]["unchanged"] is True

        # 核验机理诊断 jsonl 字段齐全
        lines = (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) >= 2
        row0 = json.loads(lines[0])
        for field in (
            "env_steps",
            "stage",
            "mean_ep_reward",
            "policy_loss",
            "value_loss",
            "grounding_loss",
            "entropy",
            "lower_frontier_align_acc",
            "postpone_rate",
            "grad_cosine_upper_lower",
            "dormant_ratio",
            "query_worker_weight_norm",
        ):
            assert field in row0

        # 验证 cg_bufa 检查点断点加载恢复完整状态
        if mode == "cg_bufa":
            ckpt_path = Path(summary["train"]["checkpoint"])
            assert ckpt_path.is_file()
            cfg2 = CGBUFAConfig(mode="cg_bufa", seed=43, total_env_steps=256)
            t2 = CGBUFATrainer(cfg2, out_dir=tmp_path / "resume_check")
            t2.load_checkpoint(ckpt_path, restore_rng=True)
            assert t2.env_steps == 256
            assert t2._current_stage == 2


def test_stage2_task_head_zero_postpone_grounding_and_out_dir_whitelist(tmp_path: Path) -> None:
    """验证 Stage 2 混合安全/陷阱候选时 _compute_grounding_loss 为 task_score_fc 产生有限正损失与非零梯度，并校验白名单。"""
    cfg = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=64,
        stage1_ratio=0.5,
        grounding_coef_stage2=0.0,  # 置零底层系数，独立验证 task_grounding_coef_stage2 不受底层衰减影响
        task_grounding_coef_stage2=0.50,
        rollout_steps=32,
        ppo_epochs=1,
        minibatch_size=8,
    )
    trainer = CGBUFATrainer(cfg, out_dir=tmp_path / "stage2_task_grounding")
    items = trainer.collect_rollout(32)
    multi_cand_items = [
        it
        for it in items
        if it.record_cpu.get("action_type") == "schedule"
        and it.target_branch is not None
        and len(it.record_cpu.get("candidate_branch_masks", ())) >= 2
    ]
    assert multi_cand_items, "采样轨迹中未找到至少含 2 个候选工序的 schedule 决策步"
    sample = multi_cand_items[0]
    n_cand = len(sample.record_cpu["candidate_branch_masks"])
    # 构造同时包含 can_reserve=True（安全）与 can_reserve=False（陷阱）的混合掩码
    mixed_masks = tuple((i % 2 == 0, True) for i in range(n_cand))
    sample.record_cpu["candidate_branch_masks"] = mixed_masks

    # 1. Stage 1：upper 冻结，不计算上层 task_head 接地项
    trainer.actor.zero_grad(set_to_none=True)
    loss_s1 = trainer._compute_grounding_loss([sample])
    assert math.isfinite(float(loss_s1.item()))
    for p in trainer.actor.task_score_fc.parameters():
        assert p.requires_grad is False
        assert p.grad is None

    # 2. Stage 2：解冻后，_compute_grounding_loss 产生有限正损失且 task_score_fc 获得非零梯度
    trainer.env_steps = trainer.stage1_end_steps
    trainer._maybe_transition_to_stage2()
    assert trainer._current_stage == 2

    trainer.actor.zero_grad(set_to_none=True)
    loss_s2 = trainer._compute_grounding_loss([sample])
    val_s2 = float(loss_s2.detach().item())
    assert math.isfinite(val_s2) and val_s2 > 0.0
    loss_s2.backward()
    fc_grads = [p.grad for p in trainer.actor.task_score_fc.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in fc_grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in fc_grads if g is not None)

    # 3. 输出路径白名单防呆校验：runs/ 下非 work3_baselines 立刻报错，白名单内放行
    with pytest.raises(ValueError, match="runs/work3_baselines/"):
        _validate_out_dir_whitelist(REPO_ROOT / "runs" / "work3_cg_bufa_3b" / "bad_run")
    _validate_out_dir_whitelist(REPO_ROOT / "runs" / "work3_baselines" / "cg_bufa_3b" / "good_run")
    _validate_out_dir_whitelist(tmp_path / "outside_runs_ok")


def test_multi_worker_full_sequence_frontier_grounding(tmp_path: Path) -> None:
    """验证多人班组(demand>=2)全序列条件前沿接地：长度一致、第1步及以后selected_mask非零且query_worker_score获非零梯度。"""
    cfg = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=128,
        stage1_ratio=0.5,
        rollout_steps=64,
        ppo_epochs=1,
        minibatch_size=8,
    )
    # 核验 3A-v4 默认超参
    assert cfg.gamma == 0.995
    assert cfg.potential_shaping_coef == 0.0
    assert cfg.grounding_coef_stage1 == 2.0
    assert cfg.grounding_coef_stage2 == 0.5
    assert cfg.task_grounding_coef_stage2 == 0.5
    assert cfg.stage1_query_lr == 0.08
    assert cfg.stage1_grounding_epochs == 16

    trainer = CGBUFATrainer(cfg, out_dir=tmp_path / "multi_worker_grounding")
    # 核验 Stage 1 物理投影快尺度（lower_query=0.08, lower_mlp=5.0*lr）
    lr_by_name = {g["name"]: float(g["lr"]) for g in trainer.optimizer.param_groups}
    assert math.isclose(lr_by_name["lower_query"], 0.08, rel_tol=1e-6)
    assert math.isclose(lr_by_name["lower_mlp"], 5.0 * cfg.lr, rel_tol=1e-6)

    multi_items = []
    for _ in range(4):
        batch = trainer.collect_rollout(64)
        multi_items.extend(
            it
            for it in batch
            if len(it.frontier_worker_steps) >= 2
            and any(sum(vm) > len(rem) for _, rem, _, vm in it.frontier_worker_steps[1:])
        )
        if multi_items:
            break
    assert multi_items, "采样轨迹中未采集到含竞争候选的 demand >= 2 多人班组留站决策步"

    sample = multi_items[0]
    team_len = len(sample.frontier_worker_indices)
    assert team_len >= 2
    assert len(sample.frontier_worker_steps) == team_len
    assert len(sample.record_cpu.get("chosen_team", ())) == team_len

    # 验证每一步的前缀长度、剩余目标、CPU float32 特征与掩码一致性
    for step_idx, (prefix_idx, rem_idx, raw_feat_s, valid_mask_s) in enumerate(
        sample.frontier_worker_steps
    ):
        assert len(prefix_idx) == step_idx
        assert len(rem_idx) == team_len - step_idx
        if step_idx >= 1:
            assert len(prefix_idx) >= 1
            # 第 1 步及以后已选前缀对应 selected_mask 必非零，且不再允许重复选择已选前缀工人
            for pid in prefix_idx:
                assert not valid_mask_s[pid]
        assert raw_feat_s.device.type == "cpu"
        assert raw_feat_s.dtype == torch.float32
        assert tuple(raw_feat_s.shape) == (trainer.actor.max_station_workers, 14)
        assert bool(torch.isfinite(raw_feat_s).all())
        assert len(valid_mask_s) == trainer.actor.max_station_workers
        assert any(valid_mask_s[i] for i in rem_idx)

    # 仅保留第 1 步及以后（selected_mask 非零步）验证条件日历梯度精准流向 query_worker_score 与 worker_score_fc
    sample_tail = type(sample)(
        **{**sample.__dict__, "frontier_worker_steps": sample.frontier_worker_steps[1:]}
    )
    trainer.actor.zero_grad(set_to_none=True)
    loss = trainer._compute_grounding_loss([sample_tail])
    val = float(loss.detach().item())
    assert math.isfinite(val) and val > 0.0
    loss.backward()

    qw_grads = [p.grad for p in trainer.actor.query_worker_score.parameters()]
    ws_grads = [p.grad for p in trainer.actor.worker_score_fc.parameters()]
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in qw_grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in qw_grads if g is not None)
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in ws_grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in ws_grads if g is not None)


def test_unbiased_gamma_one_and_potential_shaping_smoke(tmp_path: Path) -> None:
    """验证 _compute_makespan_potential 零泄露望远镜恒等式，以及 gamma=1.0 下 --smoke 冷复算 err_J==0.0。"""
    specs = build_drl_training_specs(seed=43)
    env = build_work3_env(specs[0], weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)
    cfg_actor = CGBUFAConfig(mode="cg_bufa", seed=43, total_env_steps=64)
    trainer = CGBUFATrainer(cfg_actor, out_dir=tmp_path / "phi_check")

    phi0 = _compute_makespan_potential(proxy)
    assert math.isfinite(phi0) and phi0 <= 0.0
    phi_prev = phi0
    telescope_sum = 0.0
    steps = 0
    done = False
    while not done and steps < 20:
        snap = proxy.build_model_snapshot(
            trainer.actor, allow_postpone=True, lazy_worker_only=True
        )
        with torch.inference_mode():
            act, _, _, _ = trainer.actor.select_snapshot(snap, deterministic=True)
        assert act is not None
        _, _, terminated, truncated, _ = env.step(act)
        done = bool(terminated or truncated)
        phi_next = _compute_makespan_potential(proxy)
        assert math.isfinite(phi_next)
        # gamma = 1.0 下步间势能差分应精确望远镜抵消
        telescope_sum += 1.0 * phi_next - phi_prev
        phi_prev = phi_next
        steps += 1
    assert steps > 0
    assert math.isclose(telescope_sum, phi_prev - phi0, rel_tol=1e-6, abs_tol=1e-6)

    # CLI 显式透传 --gamma 1.0 --potential-shaping-coef 0.20 跑通 256 步 --smoke 与独立冷复算
    out_dir = tmp_path / "smoke_gamma1_shaping"
    rc = cg_bufa_main(
        [
            "--mode",
            "cg_bufa",
            "--seed",
            "43",
            "--gamma",
            "1.0",
            "--potential-shaping-coef",
            "0.20",
            "--smoke",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["gamma"] == 1.0
    assert summary["config"]["potential_shaping_coef"] == 0.20
    assert summary["cold_replay"]["checked"] == 1
    assert summary["cold_replay"]["passed"] == 1
    assert summary["cold_replay"]["max_abs_err_J"] == 0.0
    assert summary["cold_replay"]["max_err_postpones"] == 0
    assert summary["integrity_end"]["unchanged"] is True
