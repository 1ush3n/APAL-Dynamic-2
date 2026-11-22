"""从 VAL_01 的同一决策快照回放一次推进与两种派工。"""

from __future__ import annotations

from dataclasses import asdict, replace
import math
from pathlib import Path
import runpy
import sys
from typing import Any
from unittest.mock import patch

import torch

from apal.envs.work3.core_types import ActionBranch
from apal.evaluation.query import evaluate_query_trajectory
from apal.training.work3.runtime_config import seed_work3_runtime

OUT = Path.cwd() / Path("runs/work3_dcp_residual/dcp_residual_20261122_01/advance_window")
RUN = OUT.parent
AUDIT = RUN / "ledger_and_dispatch"
sys.path.insert(0, str(RUN))
from train_pair import PRIOR, arm_dir, install_residual, read, sha, train, write

SEED = 43
CASE = "VAL_01"
TIME = 23.092809845918104
TOLERANCE = 1e-5
FORCED = {"task_key": "0_26", "branch": 0, "team": [10, 22], "align": 0}


def normalize(action: dict) -> dict:
    return action | ({"team": sorted(action["team"])} if "team" in action else {})


def trace_from_root(h: dict, env: Any, actor: Any, first: dict, root_budget: int) -> dict:
    actions: list[dict] = []
    original_step = env.step
    initial_cost = env.cumulative_cost
    reward_offset = len(env.step_rewards)

    def step(action: dict) -> tuple:
        row = {"action": normalize(action), "time": env.state.current_time,
               "cycle": env.state.current_cycle}
        outcome = original_step(action)
        info = outcome[-1]
        row.update(next_time=env.state.current_time, scheduled_start=info.get("scheduled_start"),
                   cost=info["step_cost"], advance_cause=info["advance_cause"])
        actions.append(row)
        return outcome

    with patch.object(env, "step", step):
        _, _, done, truncated, _ = env.step(first)
        assert not done and not truncated
        metrics = evaluate_query_trajectory(env, actor, max_decisions=root_budget - 1,
                                             max_wall_seconds=180, reset=False, amp_dtype="fp32")
    h["assert_ledger"](env)
    delta_cost = env.cumulative_cost - initial_cost
    assert math.isclose(delta_cost, -sum(env.step_rewards[reward_offset:]), rel_tol=1e-8, abs_tol=1e-8)
    if not metrics["success"]:
        return {"success": False, "reason": metrics["termination_reason"], "actions": actions,
                "feasible": metrics["independent_feasible"], "ledger": metrics["cost_ledger_matches"],
                "transfers": list(env.state.transfer_history), "wall_seconds": metrics["elapsed_seconds"]}
    obj = metrics["objective"]
    tasks = {key: {
        "aircraft": task.aircraft_id, "station": task.actual_start_station,
        "start": task.actual_start, "end": task.actual_end, "cycle_start": task.cycle_start_time,
        "team": sorted(task.assigned_team), "alignment": task.alignment, "postpones": task.postpone_count,
    } for key, task in env.state.tasks.items()}
    cycles = {str(q): record.to_dict() for q, record in env.state.cycle_execution_records.items()}
    return {"success": True, "reason": metrics["termination_reason"],
            "feasible": metrics["independent_feasible"], "ledger": metrics["cost_ledger_matches"],
            "completed_tasks": metrics["completed_tasks"], "total_tasks": metrics["total_tasks"],
            "J": obj["j_total"], "cost_components": obj["cost_components_weighted"],
            "revision_components": obj["revision_weighted_components"],
            "postpones": sum(row["postpones"] for row in tasks.values()),
            "exit": metrics["makespan"], "transfers": list(env.state.transfer_history),
            "decisions": 1 + metrics["decisions"], "cycles": cycles,
            "actions": actions, "tasks": tasks, "wall_seconds": metrics["elapsed_seconds"]}


def cycle_detail(row: dict, index: int) -> dict:
    cycle = row["cycles"][str(index)]
    prefix = cycle["cycle_start_time"]
    readiness = cycle["station_first_cleared_times"]
    maximum = max(readiness.values())
    controllers = []
    for station, value in readiness.items():
        s = int(station)
        if abs(value - maximum) > TOLERANCE:
            continue
        ac = cycle["aircraft_at_stations"][s]
        tasks = [{**task, "task": key} for key, task in row["tasks"].items()
                 if task["aircraft"] == ac and task["station"] == s
                 and task["cycle_start"] == prefix and abs(task["end"] - value) <= TOLERANCE]
        controllers.append({"station": s, "ready": value, "last_tasks": tasks})
    return {"cycle_start": prefix, "ready": readiness, "controllers": controllers,
            "time": cycle["transfer_time"]}


def compare(a: dict, arm: dict, original: dict, cycle: int) -> dict:
    if not arm["success"]:
        return {"success": False, "reason": arm["reason"]}
    deltas = [b - x for x, b in zip(a["transfers"], arm["transfers"], strict=True)]
    historical_deltas = [b - x for x, b in zip(original["transfers"], arm["transfers"], strict=True)]
    initial = deltas[cycle - 1]
    erodes = next((i + 1 for i in range(cycle, len(deltas)) if deltas[i] > initial + TOLERANCE), None)
    first_later = next((i + 1 for i in range(cycle, len(deltas))
                        if historical_deltas[i] > max(0, historical_deltas[cycle - 1]) + TOLERANCE), None)
    keys = ("J", "postpones", "exit")
    return {key: arm[key] - a[key] for key in keys} | {
        "cost_components": {key: arm["cost_components"][key] - value
                            for key, value in a["cost_components"].items()},
        "transfers": deltas, "transfers_vs_original_fusion": historical_deltas,
        "first_later_eroded_gain": erodes,
        "first_later_growth_vs_original_fusion": first_later,
        "root_cycle": cycle_detail(arm, cycle),
        "growth_cycle_detail": {str(i): {
            "advance": cycle_detail(a, i), "intervention": cycle_detail(arm, i),
        } for i in {v for v in (erodes, first_later) if v is not None}},
        "exit_vs_original_fusion": arm["exit"] - original["exit"],
    }


def probe_third_cycle(h: dict, v: dict, audit: dict, actor: Any, case: dict,
                      root: dict, branch: dict) -> list[dict]:
    seed_work3_runtime(SEED, deterministic=True)
    env = h["replay_fork"](case)
    for action in root["prefix_actions"]:
        env.step(action)
    assert h["digest"](h["facts"](env)) == root["prefix_root"]["state_sha256"]
    observations: list[dict] = []
    for row in branch["actions"]:
        assert env.state.current_time == row["time"] and env.state.current_cycle == row["cycle"]
        if row["cycle"] == 3 and (not observations or row["advance_cause"] == "explicit"):
            snapshot = v["select_snapshot"](actor, env)
            i = snapshot.candidate_task_keys.index("0_27")
            action, _, _, record = actor.select_snapshot(snapshot, deterministic=True)
            assert normalize(action) == row["action"]
            window = snapshot.query_tables[i].best((0, 66), 0)
            assert window.start == env.state.current_time and window.end is not None
            observations.append({"time": row["time"], "action": row["action"],
                                 "advance_probability": record["prob_advance"],
                                 "task": audit["task_info"](env, "0_27"), "window": asdict(window)})
            if row["advance_cause"] == "explicit":
                break
        env.step(row["action"])
        assert math.isclose(env.state.current_time, row["next_time"], abs_tol=1e-9)
    assert len(observations) == 2
    return observations


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    v = runpy.run_path(str(PRIOR / "validate.py"))
    h = runpy.run_path(str(v["OLD"] / "artifacts" / "experiment.py"))
    audit = runpy.run_path(str(AUDIT / "audit.py"))
    archived = read(AUDIT / "val01_traces.json")["residual"]
    old_results = read(RUN / "evaluation.json")
    original = old_results["43/2048/VAL_01/legacy"]
    case = next(row for row in read(v["OLD"] / "configs" / "cases.json")["cases"]
                if row["key"] == CASE and row["split"] == "val")
    witness = next(row for row in read(AUDIT / "val01_opportunities.json")["residual"]
                   if abs(row["time"] - TIME) <= 1e-9 and row["action"]["branch"] == ActionBranch.ADVANCE_TO_NEXT_EVENT)
    index = witness["decision"]
    original_row = archived["actions"][index]
    assert original_row["time"] == TIME and original_row["cycle"] == 2
    point = read(arm_dir("residual", SEED) / "completion.json")["checkpoints"]["2048"]
    checkpoint = Path(point["checkpoint"])
    assert sha(checkpoint) == point["sha256"] == old_results["43/2048/VAL_01/residual"]["checkpoint_sha256"]
    install_residual()
    actor = v["actor"]("dcp_route1", checkpoint)
    actor_hash = train._module_fingerprint({"actor_critic": actor})
    assert actor_hash == point["actor_fingerprint"]

    metadata: dict[str, Any] = {"checkpoint": point, "source_sha": read(RUN / "plan.json")["source_sha"],
                               "parent_fork": case["fork_sha256"], "prefix_actions": [r["action"] for r in archived["actions"][:index]],
                               "prefix_root": None, "root_seconds_budget": 180, "case": CASE, "seed": SEED,
                               "decision_zero_based": index, "root_time": TIME}
    branches: dict = {}
    with torch.inference_mode():
        for arm in ("A", "B", "C"):
            seed_work3_runtime(SEED, deterministic=True)
            env = h["replay_fork"](case)
            for row in archived["actions"][:index]:
                assert audit["physical"](env, h["digest"]) == row["before"]
                env.step(row["action"])
            assert audit["physical"](env, h["digest"]) == original_row["before"]
            assert env.state.current_time == TIME
            root = {"state_sha256": h["digest"](h["facts"](env)), "rng_sha256": h["rng_hash"](h["rng"]()),
                    "clock": env.state.current_time, "cycle": env.state.current_cycle}
            if metadata["prefix_root"] is None:
                metadata["prefix_root"] = root
            assert root == metadata["prefix_root"]
            snap = v["select_snapshot"](actor, env)
            greedy, _, _, rec = actor.select_snapshot(snap, deterministic=True)
            assert snap.advance_available and normalize(greedy) == normalize(original_row["action"])
            held = env.state.tasks["1_3"]
            bound = held.scheduled_start + held.execution_duration
            assert bound == witness["other_station_committed_1_3_end"]
            potential = snap.query_tables[snap.candidate_task_keys.index("0_26")].best((10, 22), 0)
            assert potential.start == TIME and potential.end < bound
            if arm == "A":
                first = greedy
            elif arm == "B":
                first, _, _, _ = actor.select_snapshot(replace(snap, advance_available=False), deterministic=True)
                assert first["branch"] != ActionBranch.ADVANCE_TO_NEXT_EVENT
            else:
                first, _, _, _ = actor.select_snapshot(snap, teacher_action=FORCED)
                assert normalize(first) == FORCED
            assert h["digest"](h["facts"](env)) == root["state_sha256"]
            result = trace_from_root(h, env, actor, first, 1100 - index)
            if arm == "A":
                assert result["success"] and result["J"] == archived["J"] and result["exit"] == archived["exit"]
                assert result["transfers"] == archived["transfer_times"]
                assert [row["action"] for row in result["actions"]] == [
                    normalize(row["action"]) for row in archived["actions"][index:]
                ]
            assert train._module_fingerprint({"actor_critic": actor}) == actor_hash
            result["first_action"] = normalize(first)
            branches[arm] = result
            metadata.update(other_station_committed_end=bound, advance_probability=rec["prob_advance"],
                            target_window=asdict(potential))
            write(OUT / "result.json", {"root": metadata, "branches": branches})
            print(arm, result["first_action"], result["reason"], result.get("J"), result.get("exit"), flush=True)
        observations = probe_third_cycle(h, v, audit, actor, case, metadata, branches["C"])
    compare_rows = {arm: compare(branches["A"], row, original, 2) for arm, row in branches.items()}
    write(OUT / "result.json", {"root": metadata, "branches": branches, "comparison": compare_rows,
                                "third_cycle_c_probe": observations,
                                "original_fusion_reference": {"exit": original["exit"], "transfers": original["transfers"],
                                                              "J": original["J"]}})


if __name__ == "__main__":
    main()
