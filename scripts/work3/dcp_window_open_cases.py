"""在两套开放工艺上先锁定公开窗口候选，再做双续策回放。"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from apal.envs.work3.environment import AirLineEnvWork3
from apal.envs.work3.core_types import TaskStatus
from apal.envs.work3.event_queue import EventType
from apal.envs.work3.scheduling_queries import SchedulingQueries
from apal.envs.work3.window_summary import collect_summary, public_next_events
from apal.evaluation.query import evaluate_query_trajectory
from apal.models.work3.actor_critic import ActorCriticWork3
from apal.models.work3.ppo_trainer import PPOTrainerWork3
from apal.training.work3.runtime_config import seed_work3_runtime
from apal.utils.work3.objective_evaluator import evaluate_trajectory_objective

from reproduce_dcp_advance_window_followup import ADVANCE, OUT, SCRATCH, checkpoint, context, forced_task

OPEN = Path("runs/work3_intervention_timing/timing_20261120_01/configs")
MOTHERS = ("680", "3182")
VARIANTS = ("nominal", "release_cap1")
TAU = .0001
LIMIT = 10


def create(spec: dict, weights: Any) -> AirLineEnvWork3:
    env = AirLineEnvWork3(baseline_json_path=Path(spec["baseline"]), raw_data_path=Path(spec["raw"]),
                         worker_pool_path=Path("data/worker_pool_fixed.csv"), weights=weights,
                         transfer_policy="actual_cleared_v0", max_slots_per_station=spec["slots"])
    env.reset()
    if spec["scenario"]:
        env.load_scenario(spec["scenario"])
        env.process_due_events()
    return env


def scan(replay: dict, v: dict, h: dict, actor: Any) -> dict:
    source = []
    for mother in MOTHERS:
        baseline = OPEN / f"{mother}_subset.json"
        raw = Path("data") / f"{mother}.csv"
        profile = replay["read"](baseline)["local_screen"]
        for variant in VARIANTS:
            scenario = ({"scenario_id": f"{mother}_t0", "tau": 0., "recovery_time": profile["release"],
                         "affected_task_keys": [profile["release_target"]], "valid": True}
                        if variant == "release_cap1" else None)
            source.append({"case": f"{mother}/{variant}", "mother": mother, "baseline": baseline.as_posix(),
                           "raw": raw.as_posix(), "baseline_sha256": replay["sha"](baseline),
                           "raw_sha256": replay["sha"](raw), "slots": 1 if scenario else 3, "scenario": scenario})
    scans = {}
    for spec in source:
        seed_work3_runtime(43, deterministic=True)
        env = create(spec, h["WEIGHTS"])
        over_width = {str(k): len(x) for k, x in env.state.station_worker_bindings.items() if len(x) > actor.max_station_workers}
        if over_width:
            scans[spec["case"]] = spec | {"omitted": "冻结Actor站内候选超宽", "over_width": over_width, "proposals": []}
            continue
        actions, proposals = [], []
        counts = Counter()
        done = truncated = False
        for index in range(2500):
            snap = v["select_snapshot"](actor, env)
            action = actor.select_snapshot(snap, deterministic=True)[0]
            if snap.advance_available and any(mask[0] for mask in snap.branch_masks):
                counts["dispatch_and_wait"] += 1
                conditions = tuple(value.best() for value in snap.query_tables)
                summary = collect_summary(env, snap.team_contexts, snap.branch_masks, conditions)
                flags = dict(zip(("W1", "W2", "W3"), summary.release_flags, strict=True))
                flags["W1"] &= float(summary.gate[4]) <= .15
                bucket = None
                if summary.next_time is None:
                    counts["no_public_next"] += 1
                elif summary.gate[0] == 0 and any(flags.values()):
                    bucket = "W"
                elif summary.gate[0] == 1 and summary.gate[2] < .10:
                    bucket = "D"
                if bucket:
                    legal = [i for i, valid in enumerate(summary.valid) if valid]
                    tight = min(legal, key=lambda i: (float(summary.tasks[i, 0]), snap.candidate_task_keys[i]))
                    proposals.append({"index": index, "cycle": snap.cycle_id, "time": snap.current_time,
                                      "next_time": summary.next_time, "bucket": bucket, "gate": summary.gate.tolist(),
                                      "flags": flags, "tight": snap.candidate_task_keys[tight],
                                      "tight_u": summary.tasks[tight].tolist(), "floor": summary.line_floor,
                                      "eligible_ops": len(legal), "natural": replay["normalize"](action)})
                    counts[bucket] += 1
            _, _, done, truncated, _ = env.step(action)
            actions.append(replay["normalize"](action))
            if done or truncated:
                break
        scans[spec["case"]] = spec | {"counts": dict(counts), "actions": actions, "proposals": proposals,
                                     "completed": done, "truncated": truncated, "n_tasks": len(env.state.tasks)}
        print(spec["case"], env.step_count, counts, done, truncated, flush=True)
    selected = []
    for mother in MOTHERS:
        for bucket in "WD":
            ordered = [(key, p) for key, scan in scans.items() if scan["mother"] == mother
                       for p in scan["proposals"] if p["bucket"] == bucket]
            ordered.sort(key=lambda pair: (pair[1]["cycle"], pair[1]["time"], pair[0], pair[1]["index"]))
            n = min(LIMIT, len(ordered))
            indices = (range(len(ordered)) if n == len(ordered) else
                       [round(i * (len(ordered)-1) / (n-1)) for i in range(n)])
            selected.extend({"case": ordered[i][0], **ordered[i][1]} for i in indices)
    result = {"scans": scans, "selected": selected, "weights": replay["sha"](v["C43"]),
              "selection": "母工艺内按周期、当前时刻、场景身份和步数排序，在桶内等距取最多十个。"}
    replay["write"](SCRATCH / "open_frozen_selection.json", result)
    return result


def calculate(env: AirLineEnvWork3, continuation: Any, action: dict, expected_next: float,
              recorded_suffix: list[dict] | None = None) -> dict:
    started = perf_counter()
    cost, start_reward = env.cumulative_cost, len(env.step_rewards)
    _, _, _, _, info = env.step(action)
    action_clock = env.state.current_time
    if recorded_suffix is not None:
        for old_action in recorded_suffix:
            env.step(old_action)
        assert env._check_terminated(), "冻结自然动作后缀未复现完整终局"
    report = evaluate_query_trajectory(env, continuation, max_decisions=2500, max_wall_seconds=300, reset=False)
    matches = math.isclose(env.cumulative_cost-cost, -sum(env.step_rewards[start_reward:]), abs_tol=1e-8)
    expected_event = action["branch"] != 2 or math.isclose(action_clock, expected_next, abs_tol=1e-7)
    return {"J": report["objective"]["j_total"] if report["success"] else None, "exit": report["makespan"],
            "success": report["success"] and matches and expected_event, "ledger": matches and report["cost_ledger_matches"],
            "feasible": report["independent_feasible"], "reason": report["termination_reason"],
            "next_matches_public": expected_event, "first_release_clock": action_clock,
            "first_advance_cause": info["advance_cause"], "postpones": sum(t.postpone_count for t in env.state.tasks.values()),
            "transfers": list(env.state.transfer_history), "objective": report["objective"], "action": action,
            "team_changed_tasks": sum(t.actual_start is not None and set(t.assigned_team) != set(t.base_team)
                                      for t in env.state.tasks.values()),
            "recorded_suffix": recorded_suffix is not None, "seconds": perf_counter() - started}


def classify(rows: dict) -> tuple[str, float | None]:
    if len(rows) != 3 or not all(r["success"] for r in rows.values()):
        return "未完成", None
    diff = rows["WAIT"]["J"] - min(rows["DISPATCH-Policy"]["J"], rows["DISPATCH-Tight"]["J"])
    return ("等待更优" if diff < -TAU else "派工更优" if diff > TAU else "持平"), diff


def time_deviation_hours(record: dict) -> float | None:
    objective = record.get("objective")
    if objective is None:
        return None
    normalized = objective["normalization"]
    count = normalized["fixed_task_count"] if normalized["normalize_by_n"] else 1
    return objective["metrics_unweighted"]["d_t"] * normalized["h0_hours"] * count


def restore_recorded_team_counts(panel: dict, records: dict, h: dict) -> None:
    """用冻结自然动作链复核可复用分支的换班组工序数。"""
    terminal = {}
    for point in panel["selected"]:
        case = point["case"]
        groups = records.get(f"{case}/{point['index']}", {}).get("evaluations", {})
        for name, arms in groups.items():
            for row in arms.values():
                if not row["success"] or "team_changed_tasks" in row:
                    continue
                if row["objective"]["metrics_unweighted"]["d_w"] == 0.:
                    row["team_changed_tasks"] = 0
                    continue
                if name != "C43" or row["action"] != point["natural"]:
                    continue
                if case not in terminal:
                    spec = panel["scans"][case]
                    env = create(spec, h["WEIGHTS"])
                    for action in spec["actions"]:
                        env.step(action)
                    assert env._check_terminated()
                    terminal[case] = (evaluate_trajectory_objective(env, env.weights).j_total,
                                      list(env.state.transfer_history),
                                      sum(t.actual_start is not None and set(t.assigned_team) != set(t.base_team)
                                          for t in env.state.tasks.values()))
                J, times, changed = terminal[case]
                assert row["J"] == J and row["transfers"] == times
                row["team_changed_tasks"] = changed


def controller(env: AirLineEnvWork3, cycle: int) -> dict:
    detail = env.state.cycle_execution_records.get(cycle)
    if detail is None or not detail.station_first_cleared_times:
        return {}
    ready = detail.station_first_cleared_times
    latest = max(ready.values())
    return {"transfer": detail.transfer_time, "ready": dict(ready),
            "controlling_tasks": [t.task_key for s, clock in ready.items() for t in env.state.tasks.values()
                                  if abs(clock-latest) <= 1e-7
                                  and t.actual_start_station == s and t.cycle_start_time == detail.cycle_start_time
                                  and t.actual_end is not None and abs(t.actual_end-clock) <= 1e-7]}


def audit_public_trigger(env: AirLineEnvWork3, snap: Any, point: dict) -> dict:
    """核验候选筛选的预约见证，保持冻结面板和全部终局。"""
    now, eps, next_time = snap.current_time, env.tolerance, point["next_time"]
    events = public_next_events(env.event_queue, now, eps)
    finish = [env.state.tasks[e.task_key] for e in events if e.event_type == EventType.TASK_FINISH]
    keys = {e.task_key for e in events if e.event_type == EventType.MATERIAL_ARRIVE}
    for task in finish:
        keys.update(f"{task.aircraft_id}_{n}" for n in env._successors_map[task.aircraft_id][task.task_id])
    unlocks = []
    for key in sorted(keys):
        task = env.state.tasks[key]
        if (task.status != TaskStatus.UNREADY or task.material_ready_time > next_time + eps
                or task.current_station != env.state.aircraft[task.aircraft_id].current_station):
            continue
        ready = env._predecessor_release_time(task)
        if ready is not None and ready <= next_time + eps:
            unlocks.append(task)
    workers = {worker for task in finish for worker in task.assigned_team}
    result: dict[str, Any] = {"event_types": sorted({e.event_type.name for e in events}),
                             "W1": None, "W2": None, "W3": None}
    queries = SchedulingQueries(env)
    for i, key in enumerate(snap.candidate_task_keys):
        if not snap.branch_masks[i][0]:
            continue
        task = env.state.tasks[key]
        condition = snap.query_tables[i].best()
        if condition.start is None:
            continue
        same_site = [t for t in unlocks if t.current_station == task.current_station]
        occupied = sum(1 for name in env._station_occupied_tasks[task.current_station]
                       if (reserved := env.state.tasks[name]).scheduled_start is not None
                       and reserved.scheduled_start <= now + eps
                       < reserved.scheduled_start + reserved.execution_duration)
        last_slot = env.max_slots_per_station - occupied == 1
        for other in same_site:
            if (point["flags"]["W1"] and other.duration > task.duration
                    and (other.skill == task.skill or last_slot)):
                result["W1"] = {"candidate": key, "release": other.task_key}
            if point["flags"]["W3"] and last_slot and condition.start <= now + eps:
                result["W3"] = {"candidate": key, "release": other.task_key, "site": task.current_station}
        planned = tuple(sorted(task.base_team))
        if (point["flags"]["W2"] and planned != condition.team and workers.intersection(planned)
                and len(planned) == task.demand and set(planned).issubset(snap.query_tables[i].eligible_worker_ids)):
            slot = queries.fixed_team(key, planned, align=0)
            if slot.start is not None and abs(slot.start-next_time) <= eps:
                result["W2"] = {"candidate": key, "team": planned, "start": slot.start, "end": slot.end}
    return result


def lock_strict_extension(panel: dict, replay: dict, v: dict, h: dict, actor: Any) -> None:
    """公开见证校验后补足 W 桶，已冻结的面板项全部保留。"""
    witnesses, pools = {}, {mother: [] for mother in MOTHERS}
    for case, spec in panel["scans"].items():
        if "actions" not in spec:
            continue
        proposals = {point["index"]: point for point in spec["proposals"] if point["bucket"] == "W"}
        env = create(spec, h["WEIGHTS"])
        for index, action in enumerate(spec["actions"]):
            if index in proposals:
                point = proposals[index]
                assert env.state.current_time == point["time"]
                proof = audit_public_trigger(env, v["select_snapshot"](actor, env), point)
                witnesses[f"{case}/{index}"] = proof
                if any(proof[key] for key in ("W1", "W2", "W3")):
                    pools[spec["mother"]].append({"case": case, **point})
            env.step(action)
    initial = {f"{point['case']}/{point['index']}" for point in panel["selected"]}
    additions = []
    counts = {}
    for mother, pool in pools.items():
        pool.sort(key=lambda p: (p["cycle"], p["time"], p["case"], p["index"]))
        anchored = [i for i, p in enumerate(pool) if f"{p['case']}/{p['index']}" in initial]
        counts[mother] = {"verified_candidates": len(pool), "original_verified": len(anchored)}
        pending = set(range(len(pool))) - set(anchored)
        while pending and len(anchored) < LIMIT:
            choice = max(pending, key=lambda i: (min((abs(i-k) for k in anchored), default=len(pool)), -i))
            pending.remove(choice)
            anchored.append(choice)
            additions.append(pool[choice] | {"panel": "strict_W_extension"})
        counts[mother]["verified_selected"] = len(anchored)
    replay["write"](SCRATCH / "open_strict_extension.json", {"selected": additions, "counts": counts,
        "selection": "逐个校验公开见证。各母工艺按周期与时刻排序，按与已有见证样本的最大顺位距离补足。"})
    relevant = initial | {f"{point['case']}/{point['index']}" for point in additions}
    replay["write"](SCRATCH / "open_public_trigger_audit.json", {key: val for key, val in witnesses.items() if key in relevant})
    print("W 公开见证补样", counts, flush=True)


def publish(panel: dict, records: dict, predictions: dict, replay: dict) -> None:
    table = []
    totals = Counter()
    examples = []
    strict_path = SCRATCH / "open_public_trigger_audit.json"
    strict = replay["read"](strict_path) if strict_path.is_file() else {}
    for point in panel["selected"]:
        root_id = f"{point['case']}/{point['index']}"
        row = records.get(root_id, {}).get("evaluations", {})
        label43, d43 = classify(row.get("C43", {}))
        label42, d42 = classify(row.get("C42", {}))
        stable = label43 == label42 and label43 in ("等待更优", "派工更优")
        totals[(point["case"].split("/")[0], point["bucket"], label43, label42)] += 1
        if stable and label43 == "等待更优":
            examples.append((root_id, point, row, d43, d42))
        for continuation in ("C43", "C42"):
            group = row.get(continuation, {})
            exit_delta = None
            if len(group) == 3 and all(r["success"] for r in group.values()):
                best = min((r for key, r in group.items() if key != "WAIT"), key=lambda r: r["J"])
                exit_delta = group["WAIT"]["exit"] - best["exit"]
            for arm in ("WAIT", "DISPATCH-Policy", "DISPATCH-Tight"):
                record = group.get(arm, {})
                refer = group.get("WAIT", {}).get("transfers", [])
                times = record.get("transfers", [])
                first_diff = next((i for i, (a,b) in enumerate(zip(refer, times), 1) if abs(a-b) > 1e-8), None)
                table.append({"root": root_id, "scenario": point["case"], "mother": point["case"].split("/")[0],
                              "bucket": point["bucket"], "time": point["time"], "cycle": point["cycle"],
                              "public_next": point["next_time"], "gate": json.dumps(point["gate"]),
                              "visible_flags": json.dumps(point["flags"]), "public_witness": json.dumps(strict.get(root_id)),
                              "panel": point.get("panel", "original"),
                              "root_sha256": records.get(root_id, {}).get("sha256"), "tight": point["tight"],
                              "continuation": continuation, "arm": arm, "action": json.dumps(record.get("action")),
                              "J": record.get("J"), "exit": record.get("exit"), "first_transfer_diff": first_diff,
                              "delta_exit_wait_vs_best_J_dispatch": exit_delta,
                              "transfers": json.dumps(times), "costs": json.dumps(record.get("objective")),
                              "postpones": record.get("postpones"), "seconds": record.get("seconds"),
                              "team_changed_tasks": record.get("team_changed_tasks"),
                              "time_deviation_hours": time_deviation_hours(record),
                              "feasible": record.get("feasible"), "ledger": record.get("ledger"),
                              "success": record.get("success"), "reason": record.get("reason", "待运行"),
                              "delta_J_C43": d43, "delta_J_C42": d42, "label_C43": label43, "label_C42": label42,
                              "dual_stable": stable, "closed_loop_predictions": json.dumps(predictions.get(root_id, {}))})
    if table:
        with (OUT / "e3_open_process_bidirectional_cases.csv").open("w", newline="", encoding="utf-8") as file:
            write = csv.DictWriter(file, fieldnames=list(table[0]))
            write.writeheader()
            write.writerows(table)
    report = ["# 开放母工艺等待收益反例", "", f"双续策确认等待占优 {len(examples)} 个根。", ""]
    if strict:
        examples.sort(key=lambda entry: not any(strict.get(entry[0], {}).get(k) for k in ("W1", "W2", "W3")))
    details_path = SCRATCH / "open_wait_explanations.json"
    details = replay["read"](details_path) if details_path.is_file() else {}
    for root_id, point, row, d43, d42 in examples[:5]:
        report.extend((f"## {root_id}", "",
                       f"决策时刻 {point['time']:.6f} 小时，下一公开事件 {point['next_time']:.6f} 小时。"
                       f"公开触发 {point['flags']}。等待相对最好的已测派工分支，C43 下 ΔJ={d43:.8f}，C42 下 ΔJ={d42:.8f}。", ""))
        if root_id in strict:
            report.extend((f"公开释放与预约证据 `{strict[root_id]}`。", ""))
        for continuation, group in row.items():
            for name, outcome in group.items():
                report.append(f"- {continuation} {name} 的动作 `{outcome['action']}`，"
                              f"离线 {outcome['exit']:.6f}，J={outcome['J']:.9f}，"
                              f"加权费用 `{outcome['objective']['cost_components_weighted']}`。")
        for name, detail in details.get(root_id, {}).items():
            report.append(f"- {name} 首个不同的转站周期及放行约束 `{detail}`。")
        report.append("")
    if not examples:
        for root_id, detail in details.items():
            report.extend((f"## 单续策等待收益 · {root_id}", "",
                           f"公开触发证据 `{strict.get(root_id)}`。该根在两套续策下方向不同。", ""))
            row = records[root_id]["evaluations"]
            for cont, group in row.items():
                _, diff = classify(group)
                report.append(f"- {cont} 的等待 ΔJ={diff:.9f}，优劣由该续策下的对照决定。")
                for arm, outcome in group.items():
                    report.append(f"  - {arm} 首步 `{outcome['action']}`，J={outcome['J']:.9f}，"
                                  f"离线 {outcome['exit']:.6f} 小时，后移 {outcome['postpones']} 次。")
                report.append(f"- {cont} 首个不同的转站周期及放行约束 `{detail[cont]}`。")
            report.append("")
    report.extend(("## 筛选漏斗", "", *(f"- {key} · {value.get('counts', value.get('omitted'))}"
                                          for key, value in panel["scans"].items()), "",
                   "共享同一母场景的不同根和容量条件按同一母工艺解读。"))
    (OUT / "e3_wait_wins_top_cases.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    replay["write"](SCRATCH / "open_label_totals.json", [{"mother": k[0], "bucket": k[1], "C43": k[2], "C42": k[3], "n": n}
                                                        for k, n in totals.items()])


def run(phase: str) -> None:
    replay, v, h, _ = context()
    c42_path = v["C43"].parents[2] / "C_s42" / "checkpoints" / v["C43"].name
    actors = {"C43": v["actor"]("legacy", v["C43"]), "C42": v["actor"]("legacy", c42_path)}
    locked = SCRATCH / "open_frozen_selection.json"
    branches = SCRATCH / "open_terminal_branches.json"
    extension_branches = SCRATCH / "open_extension_branches.json"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        panel = replay["read"](locked) if locked.is_file() else scan(replay, v, h, actors["C43"])
        extension = SCRATCH / "open_strict_extension.json"
        if phase == "e3-extend":
            lock_strict_extension(panel, replay, v, h, actors["C43"])
            return
        if phase == "e3-replay-extension":
            assert extension.is_file()
            branches = extension_branches
            panel["selected"] = []
        if extension.is_file():
            panel["selected"] += replay["read"](extension)["selected"]
        records = replay["read"](branches) if branches.is_file() else {}
        if phase != "e3-replay-extension" and extension_branches.is_file():
            records.update(replay["read"](extension_branches))
        counts_path = SCRATCH / "open_team_counts.json"
        separate_counts = replay["read"](counts_path) if counts_path.is_file() else {}
        for root_id, continuations in separate_counts.items():
            if root_id not in records:
                continue
            for name, rows in continuations.items():
                for arm, count in rows.items():
                    records[root_id]["evaluations"][name][arm]["team_changed_tasks"] = count
        if phase in ("e3-predict", "e3-teams"):
            restore_recorded_team_counts(panel, records, h)
        if phase == "e3-scan":
            publish(panel, records, {}, replay)
            return
        if phase == "e3-predict":
            from dcp_window_training import DIRECTORY

            replay["install_residual"]()
            shadow = {"C43": actors["C43"], "residual_2048": v["actor"]("dcp_route1", checkpoint(replay, "residual"))}
            p = DIRECTORY / "A_43" / "checkpoints" / "pilot_method_query_weights.pt"
            model = ActorCriticWork3(condition_queries=True, query_injection_scope="worker",
                                     query_program_path=v["PROGRAM"], window_gate_mode="shared_summary").cuda().eval()
            PPOTrainerWork3(model, device="cuda", create_optimizer=False).load_checkpoint(str(p))
            shadow["window_2048"] = model
        points = panel["selected"]
        explanatory_roots: set[str] = set()
        if phase == "e3-explain":
            strict_path = SCRATCH / "open_public_trigger_audit.json"
            strict = replay["read"](strict_path) if strict_path.is_file() else {}
            points = sorted(points, key=lambda p: not any(strict.get(f"{p['case']}/{p['index']}", {}).get(k)
                                                          for k in ("W1", "W2", "W3")))
            waiting = []
            for point in points:
                key = f"{point['case']}/{point['index']}"
                groups = records.get(key, {}).get("evaluations", {})
                results = [classify(groups.get(name, {})) for name in actors]
                if all(label == "等待更优" for label, _ in results):
                    explanatory_roots.add(key)
                elif all(delta is not None for _, delta in results) and any(label == "等待更优" for label, _ in results):
                    edge = any(strict.get(key, {}).get(k) for k in ("W1", "W2", "W3"))
                    waiting.append((not edge, min(delta for _, delta in results), key))
            if not explanatory_roots and waiting:
                explanatory_roots.add(min(waiting)[2])
        prediction_path = SCRATCH / "open_predictions.json"
        predictions = (replay["read"](prediction_path)
                       if phase == "e3-predict" and prediction_path.is_file() else {})
        explained = {}
        witnesses = {}
        for point in points:
            if phase == "e3-audit" and point["bucket"] != "W":
                continue
            root_id = f"{point['case']}/{point['index']}"
            row = records.get(root_id, {}).get("evaluations", {})
            if phase == "e3-predict":
                labels = [classify(row.get(c, {}))[0] for c in actors]
                if (root_id in predictions or labels[0] != labels[1]
                        or labels[0] not in ("等待更优", "派工更优")):
                    continue
            if phase == "e3-explain" and (len(explained) >= 5 or root_id not in explanatory_roots):
                continue
            if phase in ("e3-replay", "e3-replay-extension") and all(len(row.get(c, {})) == 3 for c in actors):
                continue
            if phase == "e3-teams" and (
                not all(len(row.get(name, {})) == 3 for name in actors)
                or not any(item["success"] and "team_changed_tasks" not in item
                           for group in row.values() for item in group.values())
            ):
                continue
            seed_work3_runtime(43, deterministic=True)
            spec = panel["scans"][point["case"]]
            env = create(spec, h["WEIGHTS"])
            for action in spec["actions"][:point["index"]]:
                env.step(action)
            assert env.state.current_time == point["time"]
            identity = h["digest"](h["facts"](env))
            snap = v["select_snapshot"](actors["C43"], env)
            assert snap.advance_available
            if phase == "e3-teams":
                assert identity == records[root_id]["sha256"]
                for name, actor in actors.items():
                    cached_counts: dict[str, int] = {}
                    for arm, item in row[name].items():
                        if not item["success"]:
                            continue
                        key = json.dumps(item["action"], sort_keys=True)
                        if "team_changed_tasks" in item:
                            cached_counts[key] = item["team_changed_tasks"]
                        if key not in cached_counts:
                            trial = calculate(deepcopy(env), actor, item["action"], point["next_time"])
                            assert trial["success"] and (trial["J"], trial["transfers"]) == (item["J"], item["transfers"])
                            assert trial["objective"]["metrics_unweighted"] == item["objective"]["metrics_unweighted"]
                            cached_counts[key] = trial["team_changed_tasks"]
                        item["team_changed_tasks"] = cached_counts[key]
                        separate_counts.setdefault(root_id, {}).setdefault(name, {})[arm] = cached_counts[key]
                    replay["write"](counts_path, separate_counts)
                    print(root_id, name, "换班组工序数核验完成", flush=True)
                continue
            if phase == "e3-audit":
                witnesses[root_id] = audit_public_trigger(env, snap, point)
                assert h["digest"](h["facts"](env)) == identity
                continue
            if phase == "e3-predict":
                predictions[root_id] = {}
                outcome_cache = {}
                for name, model in shadow.items():
                    action = replay["normalize"](model.select_snapshot(v["select_snapshot"](model, env), deterministic=True)[0])
                    hit = (action["branch"] == 2) == (labels[0] == "等待更优")
                    values, deltas = {}, {}
                    for cont, actor in actors.items():
                        seen = next((r for r in row[cont].values() if r["action"] == action), None)
                        if seen is None:
                            key = (cont, json.dumps(action, sort_keys=True))
                            if key not in outcome_cache:
                                outcome_cache[key] = calculate(deepcopy(env), actor, action, point["next_time"])
                            seen = outcome_cache[key]
                        reference = min(r["J"] for r in row[cont].values())
                        delta = seen["J"]-reference if seen["success"] else None
                        deltas[cont] = delta
                        values[cont] = max(0., delta) if delta is not None else None
                    predictions[root_id][name] = {"action": action, "direction_hit": hit, "regret": values,
                                                  "delta_to_reference": deltas}
                replay["write"](prediction_path, predictions)
                continue
            if phase == "e3-explain":
                details = {}
                for name, actor in actors.items():
                    wait = row[name]["WAIT"]
                    other = min((r for arm, r in row[name].items() if arm != "WAIT"), key=lambda r: r["J"])
                    q = next((i for i, (a, b) in enumerate(zip(wait["transfers"], other["transfers"]), 1)
                              if abs(a-b) > 1e-8), None)
                    details[name] = {"cycle": q, "wait_action_clock": wait["first_release_clock"],
                                     "dispatch_action_clock": other["first_release_clock"]}
                    if q is not None:
                        for arm, trace in (("WAIT", wait), ("DISPATCH", other)):
                            clone = deepcopy(env)
                            now = calculate(clone, actor, trace["action"], point["next_time"])
                            assert now["J"] == trace["J"] and now["transfers"] == trace["transfers"]
                            details[name][arm] = controller(clone, q)
                explained[root_id] = details
                replay["write"](SCRATCH / "open_wait_explanations.json", explained)
                continue
            domain = records.setdefault(root_id, {"sha256": identity, "evaluations": {}})
            assert identity == domain["sha256"]
            actions = {"WAIT": ADVANCE,
                       "DISPATCH-Policy": actors["C43"].select_snapshot(replace(snap, advance_available=False), deterministic=True)[0],
                       "DISPATCH-Tight": forced_task(actors["C43"], snap, point["tight"])}
            for cont, actor in actors.items():
                rows = domain["evaluations"].setdefault(cont, {})
                for arm, action in actions.items():
                    if arm in rows:
                        continue
                    normalized = replay["normalize"](action)
                    peer = next((r for r in rows.values() if r["action"] == normalized), None)
                    previous = (spec["actions"][point["index"] + 1:]
                                if cont == "C43" and spec["completed"] and normalized == point["natural"] else None)
                    rows[arm] = calculate(deepcopy(env), actor, normalized, point["next_time"], previous) if peer is None else peer
                    assert h["digest"](h["facts"](env)) == identity
                print(root_id, cont, classify(rows), flush=True)
                replay["write"](branches, records)
            if phase != "e3-replay-extension":
                publish(panel, records, predictions, replay)
        if phase == "e3-audit":
            replay["write"](SCRATCH / "open_public_trigger_audit.json", witnesses)
        if phase in ("e3-explain", "e3-audit", "e3-teams"):
            predictions = replay["read"](prediction_path) if prediction_path.is_file() else {}
        if phase != "e3-replay-extension":
            publish(panel, records, predictions, replay)
