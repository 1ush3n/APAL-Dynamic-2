"""Stage 4 执行脚本：外部图神经网络 DRL SOTA 两阶段训练与统一闭环评测。"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from apal.baselines_work3.drl import (
    GraphDDQNAPALAgent,
    Work3DRLPolicyWrapper,
    train_ppo_two_stage,
)
from apal.baselines_work3.drl.graph_ddqn import train_graph_ddqn_two_stage
from apal.baselines_work3.harness import Work3FairEvalHarness, load_suite_specs
from apal.baselines_work3.integrity_guard import IntegrityGuard
from apal.baselines_work3.protocol import (
    configure_rtx4060_runtime,
    load_baselines_config,
    lock_all_seeds,
)

PPO_ALGOS: tuple[str, ...] = ("l2d_ppo", "hgnn_drl", "daniel_apal")
ALL_ALGOS: tuple[str, ...] = (*PPO_ALGOS, "graph_ddqn")


def _parse_seeds(seed: int, seeds_arg: str | None) -> list[int]:
    if not seeds_arg:
        return [int(seed)]
    vals = [int(part.strip()) for part in str(seeds_arg).split(",") if part.strip()]
    assert vals, "--seeds 参数不能为空"
    return vals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="工作三 Stage 4 外部 DRL SOTA 两阶段训练与评测")
    parser.add_argument("--algo", default="all", choices=[*ALL_ALGOS, "all"])
    parser.add_argument("--phase", default="phase_a", choices=["phase_a", "phase_b", "full"])
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--seeds", default=None, help="逗号分隔种子列表，如 43,44,45,46,47（优先于 --seed）")
    parser.add_argument("--resume", default=None, help="Phase B 续训检查点路径")
    parser.add_argument("--suite", default="main_industrial", choices=["main_industrial", "blind_extrapolation"])
    parser.add_argument("--output-dir", default="runs/work3_baselines/stage4_drl")
    parser.add_argument("--verify-only", action="store_true", help="超轻量闭环冒烟与冷复算校验")
    args = parser.parse_args(argv)

    cfg = load_baselines_config("drl_two_stage")
    configure_rtx4060_runtime(vram_fraction=float(cfg.hardware.per_process_vram_fraction))
    seed_list = _parse_seeds(int(args.seed), args.seeds)

    guard = IntegrityGuard()
    guard.verify()

    out_dir = ROOT / Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = list(ALL_ALGOS) if args.algo == "all" else [str(args.algo)]
    cond_names = list(load_suite_specs(args.suite).keys())
    if args.verify_only:
        cond_names = cond_names[:1]

    harness = Work3FairEvalHarness(output_dir=out_dir / "eval", suite_name=args.suite)
    summaries: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    step_override = 16 if args.verify_only else None
    rollout_override = 8 if args.verify_only else None
    mb_override = 4 if args.verify_only else None

    for cur_seed in seed_list:
        lock_all_seeds(cur_seed, deterministic_torch=True)
        for algo in selected:
            algo_dir = out_dir / algo
            if args.phase == "full":
                phases_to_run = ["phase_a", "phase_b"]
            else:
                phases_to_run = [str(args.phase)]

            cur_resume = Path(args.resume) if (args.resume and args.phase == "phase_b") else None
            final_res: dict[str, Any] | None = None
            for ph in phases_to_run:
                if algo in PPO_ALGOS:
                    res = train_ppo_two_stage(
                        algo=algo,
                        output_dir=algo_dir,
                        seed=cur_seed,
                        phase=ph,
                        resume_from=cur_resume,
                        max_env_steps_override=step_override,
                        rollout_steps_override=rollout_override,
                        micro_batch_size_override=mb_override,
                    )
                else:
                    res = train_graph_ddqn_two_stage(
                        output_dir=algo_dir,
                        seed=cur_seed,
                        phase=ph,
                        resume_from=cur_resume,
                        max_env_steps_override=step_override,
                    )
                summaries.append({k: v for k, v in res.items() if k not in ("model", "agent")})
                cur_resume = Path(res["checkpoint"])
                final_res = res

            assert final_res is not None
            if algo in PPO_ALGOS:
                policy: Any = Work3DRLPolicyWrapper(
                    name=f"{algo}_{args.phase}",
                    model=final_res["model"],
                    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                    deterministic=True,
                )
            else:
                agent: GraphDDQNAPALAgent = final_res["agent"]
                policy = agent.as_policy(name=f"{algo}_{args.phase}")

            for cond_name in cond_names:
                row, trace_doc = harness.evaluate_episode(
                    policy,
                    condition=cond_name,
                    seed=cur_seed,
                    budget_tier=str(args.phase),
                    save_trace=True,
                )
                eval_rows.append(row)
                if args.verify_only and trace_doc is not None:
                    replay_res = harness.cold_replay_trace(trace_doc)
                    assert float(replay_res["err_J"]) <= 1e-6, f"冷复算失败: {algo} / {cond_name}"

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stem = (
        f"stage4_{args.suite}_{args.phase}_s{seed_list[0]}"
        if len(seed_list) == 1
        else f"stage4_{args.suite}_{args.phase}_seeds{len(seed_list)}"
    )
    harness.write_results_csv(out_dir / f"{stem}.csv", eval_rows)
    (out_dir / f"{stem}_train_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    guard.verify()
    print(json.dumps({"status": "OK", "seeds": seed_list, "train_summaries": summaries, "eval_rows": len(eval_rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
