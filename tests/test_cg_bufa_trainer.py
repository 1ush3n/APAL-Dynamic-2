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


def test_fused_forward_and_micro_batch_grad_equivalence(tmp_path: Path) -> None:
    """验证融合单遍前向 + 非整除 micro_batch_size 梯度累积与无切分全批梯度误差 < 1e-5。"""
    cfg = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=64,
        stage1_ratio=0.5,
        reg_lambda=1e-3,
        rollout_steps=16,
        ppo_epochs=1,
        minibatch_size=16,
        micro_batch_size=5,  # 故意非整除 (5+5+5+1=16)
        use_bf16=False,
    )
    trainer = CGBUFATrainer(cfg, out_dir=tmp_path / "grad_equiv")
    # 切换至 Stage 2 全解冻，且给 upper 加轻微扰动使 reg_loss 亦非零
    trainer.env_steps = trainer.stage1_end_steps
    trainer._maybe_transition_to_stage2()
    with torch.no_grad():
        trainer.param_groups["upper"][0].add_(0.05)

    items = trainer.collect_rollout(16)
    # 在不破坏所选 task_idx 原有 (can_reserve, can_postpone) 的前提下构造混合安全/陷阱候选步
    for it in items:
        rec = it.record_cpu
        if rec.get("action_type") == "schedule" and len(rec.get("candidate_branch_masks", ())) >= 2:
            masks = list(rec["candidate_branch_masks"])
            t_idx = int(rec["task_idx"])
            other_idx = 0 if t_idx != 0 else 1
            masks[other_idx] = (not bool(masks[t_idx][0]), True)
            rec["candidate_branch_masks"] = tuple(masks)
            break

    trainer.actor.train()
    ent_coef = trainer._current_ent_coef()
    low_c = trainer._current_grounding_coef()
    tsk_c = float(trainer.config.task_grounding_coef_stage2)

    # 参考路径 A：无切分全批（原生 evaluate_action_log_probs + 独立 _compute_grounding_loss）
    trainer.actor.zero_grad(set_to_none=True)
    loss_tot_ref, _, _, val_ref, ent_ref = trainer._compute_batch_upper_lower_ppo_losses(items)
    grd_ref = trainer._compute_grounding_loss(items)
    reg_ref = trainer.compute_regenerative_loss()
    total_ref = loss_tot_ref + cfg.vf_coef * val_ref - ent_coef * ent_ref + grd_ref + reg_ref
    total_ref.backward()
    grads_ref = {
        name: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
        for name, p in trainer.actor.named_parameters()
    }

    # 优化路径 B：共享单遍融合前向 + micro_batch_size=5 梯度累积
    trainer.actor.zero_grad(set_to_none=True)
    tot_low, tot_task = trainer._count_grounding_terms(items, lower_coef=low_c, task_coef=tsk_c)
    total_fused_val = 0.0
    for ms in range(0, len(items), 5):
        mb = items[ms : ms + 5]
        lt, _, _, vl, em, gl = trainer._forward_fused_ppo_and_grounding(
            mb,
            lower_coef=low_c,
            task_coef=tsk_c,
            total_batch_size=len(items),
            total_lower_terms=tot_low,
            total_task_terms=tot_task,
            use_pcgrad_surr=False,
        )
        part = lt + cfg.vf_coef * vl - ent_coef * em + gl
        total_fused_val += float(part.detach().item())
        part.backward()
    reg_fused = trainer.compute_regenerative_loss()
    total_fused_val += float(reg_fused.detach().item())
    reg_fused.backward()

    assert abs(total_fused_val - float(total_ref.detach().item())) < 1e-5
    max_grad_diff = 0.0
    for name, p in trainer.actor.named_parameters():
        g_cur = p.grad.detach() if p.grad is not None else torch.zeros_like(p)
        diff = float((g_cur - grads_ref[name]).abs().max().item())
        if diff > max_grad_diff:
            max_grad_diff = diff
    assert max_grad_diff < 1e-5, f"融合前向+微批累积梯度误差超限: max_grad_diff={max_grad_diff}"


def test_periodic_atomic_latest_checkpoint_and_resume(tmp_path: Path) -> None:
    """验证 --save-every-steps 原子落盘 checkpoints/latest.pt、0 关闭、以及 --resume 无缝续训。"""
    # 1. save_every_steps=0 关闭时不生成 latest.pt
    cfg_off = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=32,
        stage1_ratio=0.5,
        stage1_grounding_epochs=1,
        rollout_steps=16,
        ppo_epochs=1,
        minibatch_size=8,
        micro_batch_size=4,
        save_every_steps=0,
    )
    t_off = CGBUFATrainer(cfg_off, out_dir=tmp_path / "ckpt_off")
    t_off.train()
    assert not (tmp_path / "ckpt_off" / "checkpoints" / "latest.pt").exists()

    # 2. save_every_steps=32 周期原子覆写 checkpoints/latest.pt，且无 .pt.tmp 残留
    cfg_on = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=64,
        stage1_ratio=0.5,
        stage1_grounding_epochs=1,
        rollout_steps=32,
        ppo_epochs=1,
        minibatch_size=16,
        micro_batch_size=8,
        save_every_steps=32,
    )
    out_on = tmp_path / "ckpt_on"
    t_on = CGBUFATrainer(cfg_on, out_dir=out_on)
    res1 = t_on.train()
    latest_path = out_on / "checkpoints" / "latest.pt"
    assert res1["end_env_steps"] == 64
    assert latest_path.is_file()
    assert not latest_path.with_suffix(".pt.tmp").exists()

    # 3. 从 latest.pt 无缝续训至 96 步
    cfg_resume = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=96,
        stage1_ratio=0.5,
        stage1_grounding_epochs=1,
        rollout_steps=32,
        ppo_epochs=1,
        minibatch_size=16,
        micro_batch_size=8,
        save_every_steps=32,
    )
    t_res = CGBUFATrainer(cfg_resume, out_dir=tmp_path / "ckpt_resumed")
    res2 = t_res.train(resume_from=latest_path)
    assert res2["start_env_steps"] == 64
    assert res2["end_env_steps"] == 96
    assert t_res._current_stage == 2
    assert (tmp_path / "ckpt_resumed" / "checkpoints" / "latest.pt").is_file()


def test_stage1_cap_cosine_lr_specs_shuffle_huber_and_cached_table(tmp_path: Path) -> None:
    """验证 stage1_max_steps 封顶、stage1_query_lr 余弦退火、specs 确定性交错打乱、Huber val_loss 与 cached_table 0.0 等价。"""
    # 1. stage1_max_steps=1536 封顶：4k->1024，32k(0.125)->1536
    t_4k = CGBUFATrainer(
        CGBUFAConfig(mode="cg_bufa", seed=43, total_env_steps=4096, stage1_ratio=0.25),
        out_dir=tmp_path / "cap_4k",
    )
    t_32k = CGBUFATrainer(
        CGBUFAConfig(mode="cg_bufa", seed=43, total_env_steps=32768, stage1_ratio=0.125),
        out_dir=tmp_path / "cap_32k",
    )
    assert t_4k.stage1_end_steps == 1024
    assert t_32k.stage1_end_steps == 1536

    # 2. Stage 1 lower_query 学习率平滑余弦退火（0.08 -> 0.005）
    lr0 = t_4k._update_stage1_query_lr(progress=0.0)
    lr_mid = t_4k._update_stage1_query_lr(progress=0.5)
    lr1 = t_4k._update_stage1_query_lr(progress=1.0)
    assert math.isclose(lr0, 0.08, rel_tol=1e-6)
    assert math.isclose(lr_mid, 0.0425, rel_tol=1e-6)
    assert math.isclose(lr1, 0.005, rel_tol=1e-6)
    opt_q = next(g for g in t_4k.optimizer.param_groups if g["name"] == "lower_query")
    assert math.isclose(float(opt_q["lr"]), 0.005, rel_tol=1e-6)

    # 3. specs 确定性交错打乱：同种子可复现，且 680/283 逐局交错
    assert t_4k._spec_order == t_32k._spec_order
    scales_first_6 = [str(t_4k.specs[i]["dataset_scale"]) for i in t_4k._spec_order[:6]]
    assert set(scales_first_6[:2]) == {"680", "283"}
    assert scales_first_6[0] != scales_first_6[1]

    # 4. Huber val_loss 抗离群尖峰
    items = t_4k.collect_rollout(4)
    for it in items:
        it.returns = 100.0
    _, _, _, val_huber, _ = t_4k._compute_batch_upper_lower_ppo_losses(items)
    # 裸 MSE 约 10000，Huber(beta=1.0) 约 ~100，严格压制平方爆炸
    assert float(val_huber.detach().item()) < 200.0

    # 5. cached_table 复用：数值 0.0 逐位等价且零额外 completions() 调用
    from apal.envs.work3.scheduling_queries import SchedulingQueries

    env = build_work3_env(t_4k.specs[0], weights=WORK3_OFFICIAL_WEIGHTS)
    proxy = VisibleOnlyEnvProxy(env)
    snap = proxy.build_model_snapshot(t_4k.actor, allow_postpone=True, lazy_worker_only=True)
    tk = snap.candidate_task_keys[0]
    lazy_tbl = snap.query_tables[0]
    lazy_tbl.materialize()

    orig_comp = SchedulingQueries.completions
    comp_count = 0

    def _counted_comp(self_q, *a, **kw):
        nonlocal comp_count
        comp_count += 1
        return orig_comp(self_q, *a, **kw)

    SchedulingQueries.completions = _counted_comp  # type: ignore[method-assign]
    try:
        proj_cached = t_4k.nscp.project_frontier(proxy, tk, lazy=True, cached_table=lazy_tbl)
        calls_with_cache = comp_count
        proj_fresh = t_4k.nscp.project_frontier(proxy, tk, lazy=True)
        calls_without_cache = comp_count - calls_with_cache
    finally:
        SchedulingQueries.completions = orig_comp  # type: ignore[method-assign]

    assert calls_with_cache == 0
    assert calls_without_cache == 1
    assert proj_cached.best_team == proj_fresh.best_team
    assert proj_cached.earliest_start == proj_fresh.earliest_start
    assert proj_cached.earliest_end == proj_fresh.earliest_end
    assert proj_cached.feasible_branch_mask == proj_fresh.feasible_branch_mask


def test_pcgrad_all_advance_microbatch_zero_grad_guard(tmp_path: Path) -> None:
    """验证全 advance 空梯度微批下 e2e_pcgrad_ppo 与非 PCGrad 诊断余弦均不抛 RuntimeError，且纯 CPU 无 inference 张量错误。"""
    for mode in ("e2e_pcgrad_ppo", "cg_bufa"):
        cfg = CGBUFAConfig(
            mode=mode,
            seed=43,
            total_env_steps=32,
            stage1_ratio=0.0,
            rollout_steps=8,
            ppo_epochs=1,
            minibatch_size=8,
            micro_batch_size=4,
            use_bf16=False,
        )
        # 显式测纯 CPU 路径，同时覆盖 collect_rollout 中 torch.no_grad() 的无卡兼容性
        trainer = CGBUFATrainer(cfg, out_dir=tmp_path / f"zero_grad_{mode}", device="cpu")
        items = trainer.collect_rollout(8)
        # 先确认真实采样样本在纯 CPU 上无 inference 标记可正常反传
        trainer.env_steps += len(items)
        metrics_real = trainer.update_from_rollout(items)
        assert math.isfinite(metrics_real["policy_loss"])

        # 再将全部样本改为 forced_advance（loss_up / loss_lo 的 requires_grad 严格为 False）
        adv_items = []
        for it in items:
            rec_adv = dict(it.record_cpu)
            rec_adv["action_type"] = "forced_advance"
            rec_adv["advance_available"] = False
            adv_items.append(type(it)(**{**it.__dict__, "record_cpu": rec_adv, "target_branch": None}))

        metrics_adv = trainer.update_from_rollout(adv_items)
        assert math.isfinite(metrics_adv["policy_loss"])
        assert math.isfinite(metrics_adv["value_loss"])
        assert math.isfinite(metrics_adv["grad_cosine_upper_lower"])
        for p in trainer.actor.parameters():
            assert bool(torch.isfinite(p).all())


def test_stage2_cosine_lr_decay_and_resume_continuity(tmp_path: Path) -> None:
    """验证 Stage 2 余弦退火单调下降、32k->65k 续训平滑衔接，以及零泄露训练内验证与 best.pt 持久化。"""
    # 1. Stage 2 余弦退火单调性与 min_ratio=1.0 退化等价性
    cfg_const = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=32768,
        stage1_ratio=0.125,
        stage2_min_lr_ratio=1.0,
    )
    t_const = CGBUFATrainer(cfg_const, out_dir=tmp_path / "s2_const", device="cpu")
    t_const.env_steps = t_const.stage1_end_steps
    t_const._maybe_transition_to_stage2()
    t_const.stage2_updates = 100
    t_const.env_steps = 32768
    t_const._update_stage2_warmup_lr()
    lrs_const = {g["name"]: float(g["lr"]) for g in t_const.optimizer.param_groups}
    assert math.isclose(lrs_const["upper"], cfg_const.lr, rel_tol=1e-6)
    assert math.isclose(lrs_const["lower_query"], 0.01, rel_tol=1e-6)

    cfg_cos = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=32768,
        stage1_ratio=0.125,
        stage2_min_lr_ratio=0.2,
    )
    t_cos = CGBUFATrainer(cfg_cos, out_dir=tmp_path / "s2_cos", device="cpu")
    s1 = t_cos.stage1_end_steps
    assert s1 == 1536
    t_cos.env_steps = s1
    t_cos._maybe_transition_to_stage2()
    t_cos.stage2_updates = 100  # 已过 warmup

    t_cos.env_steps = s1
    t_cos._update_stage2_warmup_lr()
    lr_start = {g["name"]: float(g["lr"]) for g in t_cos.optimizer.param_groups}

    t_cos.env_steps = (s1 + 32768) // 2
    t_cos._update_stage2_warmup_lr()
    lr_mid = {g["name"]: float(g["lr"]) for g in t_cos.optimizer.param_groups}

    t_cos.env_steps = 32768
    t_cos._update_stage2_warmup_lr()
    lr_end = {g["name"]: float(g["lr"]) for g in t_cos.optimizer.param_groups}

    assert math.isclose(lr_start["upper"], cfg_cos.lr, rel_tol=1e-6)
    assert math.isclose(lr_start["lower_query"], 0.01, rel_tol=1e-6)
    assert lr_start["upper"] > lr_mid["upper"] > lr_end["upper"]
    assert lr_start["lower_query"] > lr_mid["lower_query"] > lr_end["lower_query"]
    assert math.isclose(lr_end["upper"], 0.2 * cfg_cos.lr, rel_tol=1e-6)
    assert math.isclose(lr_end["lower_query"], 0.002, rel_tol=1e-6)

    # 2. 从 32,768 步续训至 65,536 步：p2 按 65,536 重新归一化平滑衔接
    ckpt_32k = t_cos.save_checkpoint(tag="latest")
    cfg_65k = CGBUFAConfig(
        mode="cg_bufa",
        seed=43,
        total_env_steps=65536,
        stage1_ratio=0.125,
        stage2_min_lr_ratio=0.2,
    )
    t_65k = CGBUFATrainer(cfg_65k, out_dir=tmp_path / "s2_65k", device="cpu")
    t_65k.load_checkpoint(ckpt_32k, restore_rng=True)
    assert t_65k.env_steps == 32768
    t_65k._update_stage2_warmup_lr()
    lr_resumed = {g["name"]: float(g["lr"]) for g in t_65k.optimizer.param_groups}
    expected_p2 = (32768 - s1) / (65536 - s1)
    expected_decay = 0.2 + 0.5 * 0.8 * (1.0 + math.cos(math.pi * expected_p2))
    assert math.isclose(lr_resumed["upper"], cfg_65k.lr * expected_decay, rel_tol=1e-5)
    assert math.isclose(lr_resumed["lower_query"], 0.01 * expected_decay, rel_tol=1e-5)

    # 3. 零泄露训练内验证集仅取自训练池不同规模工况，且 best.pt 与 best_val_j 正确持久化
    val_specs = t_cos._select_train_val_specs()
    assert len(val_specs) == 2
    assert {str(s["dataset_scale"]) for s in val_specs} == {"680", "283"}
    assert all("train_" in str(s["condition"]) for s in val_specs)

    vres = t_cos.run_train_validation(max_decisions=1500)
    assert math.isfinite(vres["val_j"]) and vres["val_j"] > 0.0
    t_cos.best_val_j = float(vres["val_j"])
    best_pt = t_cos.save_checkpoint(tag="best")
    t_cos.best_checkpoint_path = str(best_pt)
    latest_with_best = t_cos.save_checkpoint(tag="latest")
    assert best_pt.is_file() and best_pt.name == "cg_bufa_s43_best.pt"

    t_reload = CGBUFATrainer(cfg_cos, out_dir=tmp_path / "s2_reload", device="cpu")
    t_reload.load_checkpoint(latest_with_best, restore_rng=False)
    assert math.isclose(t_reload.best_val_j, float(vres["val_j"]), rel_tol=1e-6)
    assert t_reload.best_checkpoint_path == str(best_pt)
