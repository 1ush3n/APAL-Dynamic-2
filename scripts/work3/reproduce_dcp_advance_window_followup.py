"""复现派工／推进实验，结果写入独立目录。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys
from time import perf_counter
from typing import Any
from unittest.mock import patch

import torch

from apal.envs.work3.core_types import ActionBranch, TaskStatus
from apal.training.work3.runtime_config import seed_work3_runtime

REVIEW = Path("docs/work3/dcp_advance_window")
OUT = REVIEW / "followup_exp"
SCRATCH = Path("runs/work3_dcp_followup/followup_20261122_01")
ADVANCE = {"branch": int(ActionBranch.ADVANCE_TO_NEXT_EVENT)}


def forced_task(actor: Any, snap: Any, key: str, *, stay: bool = False) -> dict:
    index = snap.candidate_task_keys.index(key)
    masks = snap.branch_masks
    if stay:
        assert masks[index][0]
        masks = (*masks[:index], (True, False), *masks[index + 1:])

    def choose(_module: torch.nn.Module, _args: tuple, logits: torch.Tensor) -> torch.Tensor:
        # 输入 [N, 1]，保留目标行的分数，其余行只在本次选择中排除。
        result = torch.full_like(logits, -float("inf"))
        result[index] = logits[index]
        return result

    handle = actor.task_score_fc.register_forward_hook(choose)
    try:
        action = actor.select_snapshot(replace(snap, advance_available=False, branch_masks=masks), deterministic=True)[0]
    finally:
        handle.remove()
    assert action["task_key"] == key
    return action


def committed_bounds(env: Any) -> dict[int, float]:
    now = env.state.current_time
    result = dict.fromkeys(range(env.state.num_stations), now)
    for task in env.state.tasks.values():
        if task.status in (TaskStatus.RUNNING, TaskStatus.RESERVED):
            start = task.actual_start if task.status == TaskStatus.RUNNING else task.scheduled_start
            assert start is not None and task.execution_duration is not None
            result[task.current_station] = max(result[task.current_station], start + task.execution_duration)
    return result


def context() -> tuple[dict, dict, dict, dict]:
    replay = runpy.run_path(str(REVIEW / "replay.py"))
    v = runpy.run_path(str(replay["PRIOR"] / "validate.py"))
    h = runpy.run_path(str(v["OLD"] / "artifacts" / "experiment.py"))
    cases = {case["key"]: case for case in replay["read"](v["OLD"] / "configs" / "cases.json")["cases"]
             if case["split"] == "val" and case["key"] in v["CASES"]}
    return replay, v, h, cases


def checkpoint(replay: dict, arm: str, seed: int = 43, step: int = 2048) -> Path:
    item = replay["read"](replay["arm_dir"](arm, seed) / "completion.json")["checkpoints"][str(step)]
    path = Path(item["checkpoint"])
    assert replay["sha"](path) == item["sha256"]
    return path


def check_baseline(replay: dict) -> dict:
    target = SCRATCH / "baseline_replay"
    published = replay["read"](REVIEW / "result.json")
    if not (target / "result.json").is_file():
        replay["main"].__globals__["OUT"] = target
        replay["main"]()
    local = replay["read"](target / "result.json")
    for arm, row in local["branches"].items():
        for field in ("actions", "transfers", "exit", "postpones", "J", "cost_components", "feasible", "ledger"):
            assert row[field] == published["branches"][arm][field], (arm, field)
    assert "comparison" in local and local["root"]["prefix_root"] == published["root"]["prefix_root"]
    return local


def run_e0() -> None:
    replay, v, h, cases = context()
    baseline = check_baseline(replay)
    case = cases["VAL_01"]
    target = "0_27"
    legacy_path = checkpoint(replay, "legacy")
    residual_path = checkpoint(replay, "residual")
    replay["install_residual"]()
    actors = {"legacy": v["actor"]("legacy", legacy_path), "residual": v["actor"]("dcp_route1", residual_path)}

    def restore(prefix: list[dict]) -> Any:
        seed_work3_runtime(43, deterministic=True)
        result = h["replay_fork"](case)
        for action in prefix:
            result.step(action)
        return result

    prefix = list(baseline["root"]["prefix_actions"])
    env = restore(prefix)
    residual = actors["residual"]
    for row in baseline["branches"]["C"]["actions"]:
        assert env.state.current_time == row["time"]
        if env.state.current_cycle == 3:
            snap = v["select_snapshot"](residual, env)
            if target in snap.candidate_task_keys:
                ix = snap.candidate_task_keys.index(target)
                condition = snap.query_tables[ix].best((0, 66), 0)
                if snap.branch_masks[ix][0] and condition.start == snap.current_time:
                    break
        prefix.append(row["action"])
        env.step(row["action"])
    else:
        raise RuntimeError("第三周期未找到原班组可立即开工的快照")
    first = residual.select_snapshot(snap, deterministic=True)[0]
    assert replay["normalize"](first) == row["action"]
    bounds = committed_bounds(env)
    state_hash = h["digest"](h["facts"](env))
    rng_hash = h["rng_hash"](h["rng"]())
    output = {"case": "VAL_01", "seed": 43, "prefix": prefix, "time": snap.current_time,
              "state_sha256": state_hash, "rng_sha256": rng_hash, "station_bounds": bounds,
              "window": asdict(condition), "slack_h": max(bounds.values()) - condition.end,
              "historical_legacy_T3": baseline["original_fusion_reference"]["transfers"][2],
              "checkpoint_hashes": {"legacy": replay["sha"](legacy_path), "residual": replay["sha"](residual_path)},
              "baseline_reproduced": True, "continuations": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "e0_val01_027_attribution.json"
    for continuation, actor in actors.items():
        arms = {}
        output["continuations"][continuation] = arms
        for arm in "ABC":
            env = restore(prefix)
            assert h["digest"](h["facts"](env)) == state_hash and h["rng_hash"](h["rng"]()) == rng_hash
            snap = v["select_snapshot"](actor, env)
            if arm == "A":
                action = first
            elif arm == "B":
                action = {"task_key": target, "branch": 0, "team": [0, 66], "align": 0}
            else:
                action = forced_task(actor, snap, target, stay=True)
            actor.select_snapshot(snap, teacher_action=action)
            assert h["digest"](h["facts"](env)) == state_hash
            result = replay["trace_from_root"](h, env, actor, action, 1100)
            assert result["success"] and result["feasible"] and result["ledger"]
            if continuation == "residual" and arm == "A":
                assert result["J"] == baseline["branches"]["C"]["J"]
                assert result["transfers"] == baseline["branches"]["C"]["transfers"]
            arms[arm] = result | {"first_action": replay["normalize"](action)}
            replay["write"](path, output)
            print(continuation, arm, action, result["transfers"][2], result["exit"], result["J"], flush=True)


def run_e2_tests() -> None:
    from apal.envs.work3.query_program import ConditionProgram
    from apal.models.work3.actor_critic import ActorCriticWork3
    from apal.training.work3.train import load_query_initial_weights

    replay, v, h, cases = context()
    baseline = check_baseline(replay)
    seed_work3_runtime(43, deterministic=True)
    base = v["actor"]("legacy", v["C43"])
    mixed = ActorCriticWork3(condition_queries=True, query_injection_scope="worker",
                             query_program_path=v["PROGRAM"], window_gate_mode="shared_summary").cuda().eval()
    load_query_initial_weights(mixed, v["C43"])
    env = h["replay_fork"](cases["VAL_01"])
    for action in baseline["root"]["prefix_actions"]:
        env.step(action)
    physical = h["digest"](h["facts"](env))
    a, b = (v["select_snapshot"](actor, env) for actor in (base, mixed))
    i = b.candidate_task_keys.index("0_26")
    summary = b.window_summary
    assert abs(float(summary.tasks[i, 0]) * b.h0 - 0.361) < 1e-3
    assert summary.tasks[i, 2] == summary.gate[0] == 1
    forced = replay["FORCED"]
    max_logit_error = max_replay_error = 0.
    for action in (ADVANCE, forced):
        values = []
        for actor, snap in ((base, a), (mixed, b)):
            captured = []
            layers = (actor.branch_head, actor.task_score_fc, actor.worker_score_fc, actor.align_head)
            handles = [layer.register_forward_hook(lambda _m, _a, value: captured.append(value.detach().cpu()))
                       for layer in layers]
            try:
                _, lp, critic, record = actor.select_snapshot(snap, teacher_action=action)
            finally:
                for handle in handles:
                    handle.remove()
            values.append((lp, critic, captured))
            if actor is mixed:
                with patch.object(ConditionProgram, "execute_candidates", side_effect=AssertionError("实时查询")):
                    _, lp_replayed, _ = mixed.evaluate_action_log_probs(
                        snap.state_features[None], snap.time_features[None], [record])
                max_replay_error = max(max_replay_error, abs(float(lp_replayed.item()) - lp))
        assert all(abs(x-y) <= 1e-6 for x, y in zip(values[0][:2], values[1][:2], strict=True)), values[:2]
        max_logit_error = max(max_logit_error, *(float((x-y).abs().max())
                              for x, y in zip(values[0][2], values[1][2], strict=True)))
    assert max_logit_error <= 1e-6 and max_replay_error <= 1e-6
    assert h["digest"](h["facts"](env)) == physical
    timings = ([], [])
    for repetition in range(48):
        for index in ((0, 1) if repetition % 2 == 0 else (1, 0)):
            model = (base, mixed)[index]
            torch.cuda.synchronize()
            start = perf_counter()
            model.select_snapshot(v["select_snapshot"](model, env), deterministic=True)
            torch.cuda.synchronize()
            if repetition >= 8:
                timings[index].append(1000 * (perf_counter() - start))
    delta = median(timings[1]) / median(timings[0]) - 1
    lines = [
        f"T1 PASS 零初始化动作头最大绝对差 {max_logit_error:.9g}",
        f"T2 PASS 禁用实时查询后的概率重放最大绝对差 {max_replay_error:.9g}",
        f"T3 {'PASS' if delta <= .05 else 'FAIL'} 40 对交错 CUDA FP32 测时，含快照与查询，"
        f"原融合 p50 {median(timings[0]):.5f} ms，窗口 p50 {median(timings[1]):.5f} ms，"
        f"增量 {delta:.4%}",
        f"T4 PASS 0_26 余量 {float(summary.tasks[i, 0]) * b.h0:.9f} h，工序与门控失窗标志均为 1",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e2_unit_tests.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    if delta > .05:
        raise RuntimeError("窗口摘要超过耗时闸口")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("all", "e0", "e1", "e2-tests", "e2-train", "e2-eval",
                                          "e3-scan", "e3-extend", "e3-replay", "e3-replay-extension",
                                          "e3-audit", "e3-predict", "e3-explain", "e3-teams"))
    args = parser.parse_args()
    if args.phase == "all":
        failures = []
        for phase in ("e0", "e1", "e2-tests", "e2-train", "e2-eval", "e3-extend", "e3-replay",
                      "e3-predict", "e3-teams", "e3-explain"):
            if ((phase == "e1" and "e0" in failures)
                    or (phase == "e2-train" and "e2-tests" in failures)
                    or (phase == "e3-predict" and any(p in failures for p in ("e2-tests", "e2-train", "e3-replay")))):
                continue
            code = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), phase], check=False).returncode
            if code:
                failures.append(phase)
        if failures:
            raise SystemExit("未通过的阶段 " + "、".join(failures))
        return
    torch.set_num_threads(1)
    if args.phase == "e1":
        from dcp_window_probe import run

        run()
        return
    if args.phase in ("e2-train", "e2-eval"):
        from dcp_window_training import run

        run(args.phase)
        return
    if args.phase.startswith("e3-"):
        from dcp_window_open_cases import run

        run(args.phase)
        return
    with torch.inference_mode():
        {"e0": run_e0, "e2-tests": run_e2_tests}[args.phase]()


if __name__ == "__main__":
    main()
