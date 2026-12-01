"""工作三统一公平闭环评测沙盒引擎与冷复算轨迹校验器。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from apal.baselines_work3.protocol import (
    WORK3_OFFICIAL_WEIGHTS,
    PolicyCategory,
    PolicyDecisionMeta,
    Work3BaselinePolicy,
    load_baselines_config,
    lock_all_seeds,
    resolve_repo_path,
)
from apal.baselines_work3.visible_wrapper import StaticTopologyCache, VisibleOnlyEnvProxy
from apal.envs.work3.core_types import ActionBranch, TaskStatus
from apal.envs.work3.environment import AirLineEnvWork3
from apal.utils.work3.objective_evaluator import (
    ObjectiveBreakdown,
    evaluate_trajectory_objective,
)
from apal.utils.work3.trajectory_feasibility import check_environment_trajectory_feasibility

RESULT_CSV_FIELDS: tuple[str, ...] = (
    "suite",
    "algo_name",
    "algo_category",
    "budget_tier",
    "seed",
    "condition",
    "dataset_scale",
    "total_tasks",
    "completed_tasks",
    "completed",
    "feasible",
    "ledger_closed",
    "j_total",
    "j_takt",
    "d_time",
    "d_team",
    "j_postpone",
    "j_revision",
    "j_makespan",
    "cmax_hours",
    "c_task_hours",
    "total_postpones",
    "num_decisions",
    "episode_wall_sec",
    "decision_wall_sec",
    "fallback_count",
    "peak_vram_mb",
    "cpsat_improved_over_hint_count",
    "solver_status_dist_json",
    "trace_sha256",
    "delta_J_vs_c43",
    "delta_hours_vs_c43",
    "delta_J_vs_a1",
    "delta_hours_vs_a1",
)


def _clean_action(action: dict[str, Any]) -> dict[str, Any]:
    """将工作三动作字典序列化为与历史轨迹格式兼容的纯 JSON 字典。"""
    branch = int(ActionBranch(action["branch"]))
    if branch == int(ActionBranch.ADVANCE_TO_NEXT_EVENT):
        return {"branch": branch}
    if branch == int(ActionBranch.POSTPONE):
        return {"task_key": str(action["task_key"]), "branch": branch}
    return {
        "task_key": str(action["task_key"]),
        "branch": branch,
        "team": [int(w) for w in action.get("team", ())],
        "align": int(action.get("align", 0)),
    }


def load_suite_specs(suite_name: str = "main_industrial") -> dict[str, dict[str, Any]]:
    """从 suites.yaml 与权威 panel.json 加载指定评测套件的条件定义（跨平台 Path）。"""
    cfg = load_baselines_config("suites")
    panel_path = resolve_repo_path(cfg.panel_json_relpath)
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    worker_pool = resolve_repo_path(cfg.worker_pool_relpath)
    if suite_name not in cfg.suites:
        raise ValueError(f"未知评测套件: {suite_name!r}")

    specs: dict[str, dict[str, Any]] = {}
    suite_cfg = cfg.suites[suite_name]
    for cond in suite_cfg.conditions:
        cond_str = str(cond)
        if cond_str not in panel:
            raise KeyError(f"panel.json 缺少条件 {cond_str!r}")
        raw_spec = panel[cond_str]
        # 兼容 panel.json 内存储的绝对 Windows 路径：按仓库相对语义回落定位
        baseline_p = Path(raw_spec["baseline"])
        if not baseline_p.is_file():
            # 回落到仓库相对查找
            parts = baseline_p.as_posix().split("APAL-Dynamic-2/")[-1]
            baseline_p = resolve_repo_path(parts)
        raw_p = Path(raw_spec["raw"])
        if not raw_p.is_file():
            parts = raw_p.as_posix().split("APAL-Dynamic-2/")[-1]
            raw_p = resolve_repo_path(parts)
        specs[cond_str] = {
            "condition": cond_str,
            "dataset_scale": cond_str.split("/")[0],
            "baseline": baseline_p,
            "raw": raw_p,
            "worker_pool": worker_pool,
            "slots": int(raw_spec["slots"]),
            "scenario": raw_spec.get("scenario"),
            "size": int(raw_spec["size"]),
            "scope": str(raw_spec.get("scope", "")),
        }

    # 支持 blind_extrapolation 的可选全量/K10 扩展槽位
    extra_slots = suite_cfg.get("extra_slots", {})
    for slot_name, slot_cfg in extra_slots.items():
        if bool(slot_cfg.get("enabled", False)):
            specs[str(slot_name)] = {
                "condition": str(slot_name),
                "dataset_scale": str(slot_name).split("_")[0],
                "baseline": resolve_repo_path(slot_cfg.baseline_relpath),
                "raw": resolve_repo_path(slot_cfg.raw_relpath),
                "worker_pool": worker_pool,
                "slots": int(slot_cfg.slots),
                "scenario": slot_cfg.get("scenario"),
                "size": -1,
                "scope": str(slot_cfg.get("scope", "")),
            }
    return specs


def build_work3_env(
    spec: dict[str, Any],
    *,
    weights: Any = WORK3_OFFICIAL_WEIGHTS,
    transfer_policy: str = "actual_cleared_v0",
) -> AirLineEnvWork3:
    """按给定工业条件规格构造并重置工作三原生仿真环境。"""
    env = AirLineEnvWork3(
        baseline_json_path=spec["baseline"],
        raw_data_path=spec["raw"],
        worker_pool_path=spec["worker_pool"],
        max_slots_per_station=int(spec["slots"]),
        weights=weights,
        transfer_policy=transfer_policy,
    )
    env.reset()
    if spec.get("scenario") is not None:
        env.load_scenario(spec["scenario"])
    return env


class FrozenActorPolicyAdapter:
    """将原生 ActorCriticWork3（如冻结 C43 / Multi-Only A1）包装为标准沙盒策略。"""

    def __init__(
        self,
        *,
        name: str,
        category: PolicyCategory,
        actor: Any,
        deterministic: bool = True,
        amp_dtype: str = "fp32",
        lazy_worker_only: bool = False,
    ) -> None:
        self.name = str(name)
        self.category = category
        self.deterministic_rule = False
        self.actor = actor
        self.deterministic = bool(deterministic)
        self.amp_dtype = str(amp_dtype)
        self.lazy_worker_only = bool(lazy_worker_only)
        if self.lazy_worker_only:
            from apal.envs.work3.decision_snapshot import validate_lazy_worker_only_for_actor

            validate_lazy_worker_only_for_actor(self.actor)
        self.actor.eval()

    def reset_episode(
        self,
        proxy: VisibleOnlyEnvProxy,
        *,
        seed: int,
        time_budget_sec: float | None = None,
    ) -> None:
        del proxy, seed, time_budget_sec
        self.actor.eval()

    def select_action(
        self,
        proxy: VisibleOnlyEnvProxy,
    ) -> tuple[dict[str, Any], PolicyDecisionMeta]:
        t0 = perf_counter()
        device = next(self.actor.parameters()).device
        use_bf16 = self.amp_dtype.lower() in ("bf16", "bfloat16") and device.type == "cuda"
        snapshot = proxy.build_model_snapshot(
            self.actor,
            allow_postpone=True,
            lazy_worker_only=self.lazy_worker_only,
        )
        with torch.inference_mode():
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if use_bf16 else torch.float32,
                enabled=use_bf16,
            ):
                action, _, _, _ = self.actor.select_snapshot(
                    snapshot, deterministic=self.deterministic
                )
        assert action is not None
        dt = float(perf_counter() - t0)
        return action, PolicyDecisionMeta(decision_wall_sec=dt)


class Work3FairEvalHarness:
    """工作三统一公平闭环评测引擎：账本三方核验 + 双计时 + 轨迹落盘 + 冷复算。"""

    def __init__(
        self,
        *,
        output_dir: Path,
        suite_name: str = "main_industrial",
        max_decisions: int = 5000,
        ledger_abs_tol: float = 1e-8,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir = self.output_dir / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.suite_name = str(suite_name)
        self.specs = load_suite_specs(suite_name)
        self.max_decisions = int(max_decisions)
        self.ledger_abs_tol = float(ledger_abs_tol)
        self._static_cache_by_cond: dict[str, StaticTopologyCache] = {}
        self._c43_refs = self._load_c43_refs()
        self._a1_refs = self._load_a1_refs()

    def _load_c43_refs(self) -> dict[str, dict[str, float]]:
        cfg = load_baselines_config("suites")
        p = resolve_repo_path(cfg.c43_baselines_relpath)
        if not p.is_file():
            return {}
        data = json.loads(p.read_text(encoding="utf-8")).get("scenarios", {})
        return {
            sc: {"J": float(v["J"]), "hours": float(v["hours"])}
            for sc, v in data.items()
        }

    def _load_a1_refs(self) -> dict[tuple[int, str], dict[str, float]]:
        cfg = load_baselines_config("suites")
        p = resolve_repo_path(cfg.a1_panel_csv_relpath)
        if not p.is_file():
            return {}
        refs: dict[tuple[int, str], dict[str, float]] = {}
        with p.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("arm") == "arm_a1":
                    refs[(int(row["seed"]), str(row["scenario"]))] = {
                        "J": float(row["J"]),
                        "hours": float(row["hours"]),
                    }
        return refs

    def evaluate_episode(
        self,
        policy: Work3BaselinePolicy,
        *,
        condition: str,
        seed: int,
        budget_tier: str = "default",
        time_budget_sec: float | None = None,
        save_trace: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """在指定工业条件下闭环运行单局轨迹并核验三方目标账本与可行性。"""
        lock_all_seeds(seed)
        spec = self.specs[condition]
        env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS, transfer_policy="actual_cleared_v0")
        if condition not in self._static_cache_by_cond:
            self._static_cache_by_cond[condition] = VisibleOnlyEnvProxy._build_static_cache(env)
        proxy = VisibleOnlyEnvProxy(env, static_cache=self._static_cache_by_cond[condition])

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        initial_cost = float(env.cumulative_cost)
        initial_obj = float(evaluate_trajectory_objective(env, weights=env.weights).j_total)
        assert math.isclose(initial_cost, initial_obj, rel_tol=1e-8, abs_tol=self.ledger_abs_tol)

        ep_t0 = perf_counter()
        policy.reset_episode(proxy, seed=seed, time_budget_sec=time_budget_sec)

        trace: list[dict[str, Any]] = []
        decision_wall_sec = 0.0
        fallback_count = 0
        cpsat_improved_over_hint_count = 0
        solver_status_dist: dict[str, int] = {}

        for _ in range(self.max_decisions):
            if env._check_terminated():
                break
            dec_t0 = perf_counter()
            action, meta = policy.select_action(proxy)
            dec_dt = meta.decision_wall_sec if meta.decision_wall_sec > 0.0 else float(perf_counter() - dec_t0)
            decision_wall_sec += float(dec_dt)
            if meta.fallback_triggered:
                fallback_count += 1
            if meta.improved_over_hint is True:
                cpsat_improved_over_hint_count += 1
            if meta.solver_status:
                solver_status_dist[meta.solver_status] = solver_status_dist.get(meta.solver_status, 0) + 1

            t_before = float(env.state.current_time)
            cyc_before = len(env.state.transfer_history) + 1
            _, reward, terminated, truncated, info = env.step(action)
            trace.append(
                {
                    "time": t_before,
                    "cycle": cyc_before,
                    "action": _clean_action(action),
                    "after": float(env.state.current_time),
                    "reward": float(reward),
                    "start": info.get("scheduled_start"),
                    "advance_cause": str(info.get("advance_cause", "none")),
                }
            )
            if terminated or truncated:
                break

        episode_wall_sec = float(perf_counter() - ep_t0)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if torch.cuda.is_available()
            else 0.0
        )

        complete = bool(env._check_terminated())
        feasible, violations = check_environment_trajectory_feasibility(env)
        breakdown: ObjectiveBreakdown = evaluate_trajectory_objective(env, weights=env.weights)
        reward_sum_cost = float(-sum(env.step_rewards))
        ledger_closed = bool(
            math.isclose(env.cumulative_cost, breakdown.j_total, rel_tol=1e-8, abs_tol=self.ledger_abs_tol)
            and math.isclose(reward_sum_cost, breakdown.j_total, rel_tol=1e-8, abs_tol=self.ledger_abs_tol)
        )
        assert complete, f"{policy.name} ({condition}, seed={seed}) 未完整完工: {violations}"
        assert feasible, f"{policy.name} ({condition}, seed={seed}) 轨迹违规: {violations}"
        assert ledger_closed, (
            f"{policy.name} ({condition}, seed={seed}) 账本未闭合: "
            f"env={env.cumulative_cost}, obj={breakdown.j_total}, rew={reward_sum_cost}"
        )

        cmax_hours = float(env.state.current_time)
        c_task_hours = float(max(t.actual_end for t in env.state.tasks.values() if t.actual_end is not None))
        total_postpones = int(sum(int(t.postpone_count) for t in env.state.tasks.values()))
        j_total = float(breakdown.j_total)
        j_takt = float(env.weights.w_h * breakdown.j_takt)
        d_time = float(env.weights.w_t * breakdown.d_time)
        d_team = float(env.weights.w_w * breakdown.d_team)
        j_postpone = float(env.weights.w_p * breakdown.j_postpone)
        j_revision = float(breakdown.j_revision)
        j_makespan = float(env.weights.w_makespan * breakdown.makespan_h0)

        trace_sha = hashlib.sha256(json.dumps(trace, sort_keys=True).encode("utf-8")).hexdigest()
        c43_ref = self._c43_refs.get(condition)
        a1_ref = self._a1_refs.get((int(seed), condition))

        row: dict[str, Any] = {
            "suite": self.suite_name,
            "algo_name": policy.name,
            "algo_category": policy.category,
            "budget_tier": budget_tier,
            "seed": int(seed),
            "condition": condition,
            "dataset_scale": spec["dataset_scale"],
            "total_tasks": int(len(env.state.tasks)),
            "completed_tasks": int(sum(t.status == TaskStatus.COMPLETED for t in env.state.tasks.values())),
            "completed": complete,
            "feasible": feasible,
            "ledger_closed": ledger_closed,
            "j_total": j_total,
            "j_takt": j_takt,
            "d_time": d_time,
            "d_team": d_team,
            "j_postpone": j_postpone,
            "j_revision": j_revision,
            "j_makespan": j_makespan,
            "cmax_hours": cmax_hours,
            "c_task_hours": c_task_hours,
            "total_postpones": total_postpones,
            "num_decisions": len(trace),
            "episode_wall_sec": episode_wall_sec,
            "decision_wall_sec": decision_wall_sec,
            "fallback_count": fallback_count,
            "peak_vram_mb": peak_vram_mb,
            "cpsat_improved_over_hint_count": cpsat_improved_over_hint_count,
            "solver_status_dist_json": json.dumps(solver_status_dist, ensure_ascii=False, sort_keys=True),
            "trace_sha256": trace_sha,
            "delta_J_vs_c43": (j_total - c43_ref["J"]) if c43_ref else None,
            "delta_hours_vs_c43": (cmax_hours - c43_ref["hours"]) if c43_ref else None,
            "delta_J_vs_a1": (j_total - a1_ref["J"]) if a1_ref else None,
            "delta_hours_vs_a1": (cmax_hours - a1_ref["hours"]) if a1_ref else None,
        }

        trace_doc = {
            "suite": self.suite_name,
            "algo_name": policy.name,
            "algo_category": policy.category,
            "budget_tier": budget_tier,
            "seed": int(seed),
            "condition": condition,
            "row": row,
            "trace": trace,
        }
        if save_trace:
            safe_algo = policy.name.replace("/", "_").replace(" ", "_")
            safe_cond = condition.replace("/", "_")
            tpath = self.traces_dir / f"{safe_algo}__{budget_tier}__s{seed}__{safe_cond}.json"
            tpath.write_text(json.dumps(trace_doc, ensure_ascii=False), encoding="utf-8")
        return row, trace_doc

    def cold_replay_trace(
        self,
        trace_doc: dict[str, Any],
        *,
        abs_tol: float = 1e-6,
    ) -> dict[str, Any]:
        """独立冷复算：仅从落盘动作序列重放进全新环境，校验 0.0 误差一致性。"""
        condition = str(trace_doc["condition"])
        spec = self.specs[condition]
        env = build_work3_env(spec, weights=WORK3_OFFICIAL_WEIGHTS, transfer_policy="actual_cleared_v0")
        for step_entry in trace_doc["trace"]:
            act = dict(step_entry["action"])
            act["branch"] = ActionBranch(int(act["branch"]))
            if "team" in act:
                act["team"] = tuple(int(w) for w in act["team"])
            _, _, terminated, truncated, _ = env.step(act)
            if terminated or truncated:
                break

        assert env._check_terminated(), "冷复算轨迹未自然终止"
        feasible, violations = check_environment_trajectory_feasibility(env)
        assert feasible, f"冷复算轨迹可行性违规: {violations}"
        breakdown = evaluate_trajectory_objective(env, weights=env.weights)
        ref_row = trace_doc["row"]
        err_j = abs(float(breakdown.j_total) - float(ref_row["j_total"]))
        err_h = abs(float(env.state.current_time) - float(ref_row["cmax_hours"]))
        err_post = abs(
            sum(int(t.postpone_count) for t in env.state.tasks.values()) - int(ref_row["total_postpones"])
        )
        assert err_j <= abs_tol and err_h <= abs_tol and err_post == 0, (
            f"冷复算误差超限: err_J={err_j}, err_h={err_h}, err_post={err_post}"
        )
        return {
            "condition": condition,
            "algo_name": trace_doc["algo_name"],
            "seed": trace_doc["seed"],
            "err_J": err_j,
            "err_hours": err_h,
            "err_postpones": err_post,
        }

    @staticmethod
    def write_results_csv(dest: Path, rows: list[dict[str, Any]]) -> None:
        """按标准 Schema 落盘汇总 CSV。"""
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(RESULT_CSV_FIELDS))
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k) for k in RESULT_CSV_FIELDS})
