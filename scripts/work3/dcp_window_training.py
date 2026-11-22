"""启动同初始化的窗口臂与两种残差训练对照。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import torch

from apal.evaluation.query import evaluate_query_trajectory
from apal.models.work3.actor_critic import ActorCriticWork3
from apal.models.work3.ppo_trainer import PPOTrainerWork3
from apal.training.work3 import train
from apal.training.work3.lightning import Work3LightningModule
from apal.training.work3.runtime_config import seed_work3_runtime

from reproduce_dcp_advance_window_followup import OUT, SCRATCH, context

ARMS = (("A", 43, 2048), ("A", 44, 2048), ("B1", 43, 2048), ("B2", 43, 8192))
DIRECTORY = SCRATCH / "training" / "dcp_followup_verified"


def train_arm(arm: str, seed: int, budget: int) -> None:
    replay, v, _, _ = context()
    directory = DIRECTORY / f"{arm}_{seed}"
    if arm != "A":
        replay["install_residual"]()
    if arm == "B1":
        original = Work3LightningModule.configure_optimizers

        def configure(module: Work3LightningModule) -> torch.optim.Optimizer:
            optimizer = original(module)
            if len(optimizer.param_groups) != 1:
                return optimizer
            parameters = {id(p) for name, p in module.actor_critic.named_parameters()
                          if name.startswith(("graph_encoder.dcp_route1.", "graph_encoder.route_alpha."))}
            original_group = optimizer.param_groups[0]
            residual = [p for p in original_group["params"] if id(p) in parameters]
            assert residual
            original_group["params"] = [p for p in original_group["params"] if id(p) not in parameters]
            optimizer.add_param_group({"params": residual})

            def warm(opt: torch.optim.Optimizer, _args: tuple, _kwargs: dict) -> None:
                updates = module.optimization_steps + 1
                opt.param_groups[1]["lr"] = opt.param_groups[0]["lr"] * .1 * min(1., updates / 64)

            optimizer.register_step_pre_hook(warm)
            return optimizer

        Work3LightningModule.configure_optimizers = configure
    if arm == "B2":
        original_step = Work3LightningModule.training_step

        def save_point(module: Work3LightningModule, batch: object, batch_index: int) -> torch.Tensor:
            result = original_step(module, batch, batch_index)
            if module.environment_steps in (2048, 4096):
                path = directory / "checkpoints" / f"step_{module.environment_steps}.pt"
                PPOTrainerWork3(module.actor_critic, device="cuda", create_optimizer=False).save_checkpoint(str(path))
            return result

        Work3LightningModule.training_step = save_point
    plan = replay["read"](replay["PRIOR"] / "plan.json")
    for source in plan["inputs"].values():
        assert replay["sha"](Path(source["path"])) == source["sha256"]
    common = ["train", "--config", "conf/work3/train_query.yaml", "--device", "cuda", "--num-envs", "2",
              "--steps", "64", "--batch-size", "8", "--epochs", "1", "--mode", "pilot",
              "--successful-batch-target", "100000", "--max-wall-seconds", "3600",
              "--seed", str(seed), "--max-decisions", str(budget)]
    settings = {
        "runtime.state_fusion": "legacy" if arm == "A" else "dcp_route1",
        "runtime.window_gate_mode": "shared_summary" if arm == "A" else "none",
        "runtime.query_injection_scope": "worker", "runtime.amp_dtype": "fp32",
        "paths.query_program": "conf/work3/condition_program.json",
        "paths.initial_checkpoint": str(v["C43"]),
        "paths.episode_manifest": plan["inputs"]["episodes"]["path"],
        "artifacts.experiment_name": DIRECTORY.name, "artifacts.runs_root": str(DIRECTORY.parent),
        "artifacts.run_id": directory.name,
    }
    sys.argv = common + [token for key, value in settings.items() for token in ("--set", f"{key}={value}")]
    train.main()
    receipt = replay["read"](directory / "artifacts" / "reports" / "pilot_method_query.run.json")
    assert receipt["total_decisions"] == budget and receipt["lightning_optimization_steps"] == budget // 8
    assert receipt["sampling_replay_max_abs_error"] <= 1e-6
    replay["write"](directory / "receipt.json", {key: receipt[key] for key in (
        "total_decisions", "lightning_optimization_steps", "elapsed_seconds",
        "event_plan_fingerprint", "sampling_replay_sample_count", "sampling_replay_max_abs_error")})


def evaluate() -> None:
    replay, v, h, cases = context()
    old = replay["read"](replay["RUN"] / "evaluation.json")
    output = OUT / "e2_paired_8runs_summary.csv"
    saved = SCRATCH / "e2_evaluation.json"
    completed = replay["read"](saved) if saved.is_file() else {}
    replay["install_residual"]()
    rows = []
    for arm, seed, budget in ARMS:
        directory = DIRECTORY / f"{arm}_{seed}"
        if not (directory / "receipt.json").is_file():
            continue
        receipt = replay["read"](directory / "receipt.json")
        if arm in ("A", "B1"):
            points = (budget,)
        else:
            points = (2048, 4096, budget)
        for step in points:
            filename = "pilot_method_query_weights.pt" if step == budget else f"step_{step}.pt"
            checkpoint = directory / "checkpoints" / filename
            if arm == "A":
                model = ActorCriticWork3(condition_queries=True, query_injection_scope="worker",
                                         query_program_path=v["PROGRAM"], window_gate_mode="shared_summary").cuda().eval()
                PPOTrainerWork3(model, device="cuda", create_optimizer=False).load_checkpoint(str(checkpoint))
                assert bool(model.window_task.weight.ne(0).any()) and bool(model.window_advance.weight.ne(0).any())
            else:
                model = v["actor"]("dcp_route1", checkpoint)
            for name, case in cases.items():
                key = f"{arm}/{seed}/{step}/{name}"
                if key not in completed:
                    seed_work3_runtime(seed, deterministic=True)
                    env = h["replay_fork"](case)
                    report = evaluate_query_trajectory(env, model, max_decisions=1100, max_wall_seconds=180, reset=False)
                    completed[key] = {
                        "success": report["success"], "ledger": report["cost_ledger_matches"],
                        "feasible": report["independent_feasible"], "reason": report["termination_reason"],
                        "J": report["objective"]["j_total"], "exit": report["makespan"] if report["success"] else None,
                        "postpones": sum(t.postpone_count for t in env.state.tasks.values()),
                        "transfers": env.state.transfer_history, "costs": report["objective"]["cost_components_weighted"],
                        "eval_seconds": report["elapsed_seconds"], "checkpoint_sha256": replay["sha"](checkpoint),
                    }
                    replay["write"](saved, completed)
                    print(key, completed[key]["success"], completed[key]["J"], flush=True)
                base, residual = (old[f"{seed}/2048/{name}/{method}"] for method in ("legacy", "residual"))
                new = completed[key]
                rows.append({"arm": arm, "seed": seed, "steps": step, "scene": name,
                             "legacy_J": base["J"], "residual_2048_J": residual["J"],
                             "J": new["J"] if new["success"] else None,
                             "delta_J_vs_legacy": new["J"] - base["J"] if new["success"] else None,
                             "legacy_exit": base["exit"], "exit": new["exit"], "postpones": new["postpones"],
                             "legacy_transfers": json.dumps(base["transfers"]), "transfers": json.dumps(new["transfers"]),
                             "legacy_costs": json.dumps(base["cost_components"]), "costs": json.dumps(new["costs"]),
                             "success": new["success"], "feasible": new["feasible"], "ledger": new["ledger"],
                             "reason": new["reason"], "eval_seconds": new["eval_seconds"],
                             "checkpoint_sha256": new["checkpoint_sha256"], **receipt})
            with output.open("w", newline="", encoding="utf-8") as stream:
                table = csv.DictWriter(stream, fieldnames=list(rows[0]))
                table.writeheader()
                table.writerows(rows)


def run(phase: str) -> None:
    if phase == "e2-eval":
        evaluate()
        return
    log = (OUT / "e2_unit_tests.log").read_text(encoding="utf-8").splitlines()
    assert len(log) >= 4 and all("PASS" in line for line in log[:4])
    for arm, seed, budget in ARMS:
        if (DIRECTORY / f"{arm}_{seed}" / "receipt.json").is_file():
            continue
        with (SCRATCH / f"e2_{arm}_{seed}.log").open("a", encoding="utf-8") as stream:
            subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", str(Path(__file__).resolve()),
                            arm, str(seed), str(budget)], check=True, stdout=stream, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    train_arm(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
