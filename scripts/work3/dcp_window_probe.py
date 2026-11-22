"""用隔离场景检验冻结表示对公开窗口标签的可读性。"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn

from apal.envs.work3.window_summary import collect_summary
from apal.training.work3.runtime_config import seed_work3_runtime

from reproduce_dcp_advance_window_followup import OUT, SCRATCH, checkpoint, context, check_baseline

TRAIN = tuple(f"TRAIN_{i:02d}" for i in range(1, 8))
TEST = ("VAL_01", "VAL_02", "VAL_03")


def extract(actor: Any, snap: Any, conditions: tuple) -> tuple:
    device = next(actor.parameters()).device
    _, gate, nodes, _, hierarchy = actor._encode_state_components(
        snap.state_features.to(device), snap.time_features.to(device), snap.graph_snapshot)
    metadata = {"candidate_task_node_indices": snap.candidate_task_node_indices,
                "candidate_aircraft_ids": snap.candidate_aircraft_ids,
                "candidate_station_ids": snap.candidate_station_ids}
    query = torch.stack([value.features(snap.current_time, snap.h0) for value in conditions])
    candidates = actor._candidate_embeddings(snap.candidate_task_features.to(device), nodes, hierarchy, metadata, query)
    # 共享状态 [H] 扩展后与工序表示 [N,H] 合成真实指针输入 [N,2H]。
    op = torch.cat((gate.expand(len(candidates), -1), candidates), dim=-1)
    dispatch = actor._advance_logits(gate).softmax(-1)[1].item() if snap.advance_available else 0.
    probabilities = actor.task_score_fc(op).squeeze(-1).softmax(-1)
    return gate.cpu().tolist(), op.cpu().tolist(), dispatch, probabilities.cpu().tolist()


def observe(actors: dict, env: Any, snap: Any) -> dict:
    conditions = tuple(value.best() for value in snap.query_tables)
    summary = collect_summary(env, snap.team_contexts, snap.branch_masks, conditions)
    indices = [i for i, valid in enumerate(summary.valid) if valid]
    labels = []
    for i in indices:
        end = conditions[i].end
        waited = max(end, summary.next_time + conditions[i].duration) if summary.next_time is not None else end
        labels.append([(summary.line_floor - end) / snap.h0, float(summary.tasks[i, 2]),
                        (max(0., waited - summary.line_floor) - max(0., end - summary.line_floor)) / snap.h0])
    return {"keys": [snap.candidate_task_keys[i] for i in indices], "all_keys": snap.candidate_task_keys,
            "time": snap.current_time, "cycle": snap.cycle_id, "next_time": summary.next_time,
            "line_floor": summary.line_floor, "advance_legal": snap.advance_available,
            "labels": labels, "gate_labels": [float(summary.gate[0]), min(
                (float(summary.tasks[i, 0]) for i in indices), default=0.)],
            "views": {name: {"gate": g, "op": [op[i] for i in indices],
                             "advance": advance, "op_probs": probs}
                      for name, actor in actors.items()
                      for g, op, advance, probs in (extract(actor, snap, conditions),)}}


def capture() -> tuple[list, dict, dict]:
    replay, v, h, _ = context()
    baseline = check_baseline(replay)
    e0 = replay["read"](OUT / "e0_val01_027_attribution.json")
    cases = {row["key"]: row for row in replay["read"](v["OLD"] / "configs" / "cases.json")["cases"]
             if row.get("key") in TRAIN + TEST}
    replay["install_residual"]()
    weights = {"legacy": v["C43"], "residual_2048": checkpoint(replay, "residual")}
    actors = {"legacy": v["actor"]("legacy", weights["legacy"]),
              "residual_2048": v["actor"]("dcp_route1", weights["residual_2048"])}
    archive = SCRATCH / "probe_data.json"
    data = {}
    with torch.inference_mode():
        for name in TRAIN + TEST:
            seed_work3_runtime(43, deterministic=True)
            env = h["replay_fork"](cases[name])
            rows = []
            for decision in range(1100):
                snap = v["select_snapshot"](actors["residual_2048"], env)
                if snap.advance_available and any(mask[0] for mask in snap.branch_masks):
                    row = observe(actors, env, snap)
                    if row["next_time"] is not None:
                        rows.append(row | {"scene": name, "decision": decision})
                action = actors["legacy"].select_snapshot(snap, deterministic=True)[0]
                _, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
            data[name] = {"rows": rows, "terminated": terminated, "truncated": truncated}
            print(name, len(rows), terminated, truncated, flush=True)
        audit = {}
        for name, prefix in (("0_26", baseline["root"]["prefix_actions"]), ("0_27", e0["prefix"])):
            env = h["replay_fork"](cases["VAL_01"])
            for action in prefix:
                env.step(action)
            snap = v["select_snapshot"](actors["residual_2048"], env)
            audit[name] = observe(actors, env, snap)
    identity = {"sha256": {name: replay["sha"](path) for name, path in weights.items()},
                "scene_counts": {name: len(value["rows"]) for name, value in data.items()},
                "terminated": {name: value["terminated"] for name, value in data.items()}}
    rows = [row for value in data.values() for row in value["rows"]]
    replay["write"](archive, {"rows": rows, "audit": audit, "identity": identity})
    return rows, audit, identity


def metrics(truth: np.ndarray, guess: np.ndarray, binary: bool) -> dict:
    if binary:
        positives = int(truth.sum())
        negatives = len(truth) - positives
        rank = rankdata(guess)
        auc = float((rank[truth == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)) if positives and negatives else None
        order = np.argsort(-guess, kind="stable")
        sorted_truth = truth[order]
        tps = sorted_truth.cumsum()
        unique_ends = np.flatnonzero(np.r_[guess[order][:-1] != guess[order][1:], True])
        pr_auc = float(np.sum(np.diff(np.r_[0, tps[unique_ends]]) * tps[unique_ends] / (unique_ends + 1)) / positives) if positives else None
        tp = int(((guess >= .5) & (truth == 1)).sum())
        den = int((guess >= .5).sum()) + positives
        return {"AUROC": auc, "PR_AUC_AP": pr_auc, "F1": 2 * tp / max(1, den),
                "positive": positives, "negative": negatives}
    error = guess - truth
    total = np.square(truth - truth.mean()).sum()
    return {"MAE": float(np.abs(error).mean()), "R2": float(1 - np.square(error).sum() / total) if total > 0 else None}


def fit(x: np.ndarray, y: np.ndarray, dev: np.ndarray, binary: bool, mlp: bool) -> Any:
    torch.manual_seed(43)
    train = ~dev if mlp else np.ones(len(y), dtype=bool)
    center, scale = x[train].mean(0), x[train].std(0).clip(1e-5)
    data = torch.as_tensor((x-center)/scale, dtype=torch.float32)
    center_y = 0. if binary else float(y[train].mean())
    scale_y = 1. if binary else max(1e-6, float(y[train].std()))
    target = torch.as_tensor((y-center_y)/scale_y, dtype=torch.float32)
    width = data.shape[1]
    model = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1)) if mlp else nn.Linear(width, 1)
    loss = nn.BCEWithLogitsLoss() if binary else nn.MSELoss()
    if not mlp and not binary:
        d = data.double()
        w = torch.linalg.solve(d.T @ d + (1e-3 * len(y)) * torch.eye(width, dtype=d.dtype),
                               d.T @ target.double())
        with torch.no_grad():
            model.weight.copy_(w[None])
            model.bias.zero_()
    elif mlp:
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        best, until = math.inf, 0
        for update in range(160):
            opt.zero_grad()
            loss(model(data[train]).squeeze(-1), target[train]).backward()
            opt.step()
            with torch.no_grad():
                value = float(loss(model(data[dev]).squeeze(-1), target[dev]))
            if value < best - 1e-5:
                best, until = value, update + 18
                saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if update >= until:
                break
        model.load_state_dict(saved)
    else:
        opt = torch.optim.LBFGS(model.parameters(), max_iter=70, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            objective = loss(model(data).squeeze(-1), target) + .001 * model.weight.square().sum()
            objective.backward()
            return objective

        opt.step(closure)

    def predict(values: list | np.ndarray) -> np.ndarray:
        with torch.no_grad():
            raw = model(torch.as_tensor((np.asarray(values)-center)/scale, dtype=torch.float32)).squeeze(-1)
            return (raw.sigmoid() if binary else raw * scale_y + center_y).numpy()

    return predict


def run() -> None:
    replay, _, _, _ = context()
    archive = SCRATCH / "probe_data.json"
    rows, audit, identity = (lambda x: (x["rows"], x["audit"], x["identity"]))(replay["read"](archive)) if archive.is_file() else capture()
    results = {"train": TRAIN, "test": TEST, "early_stop": TRAIN[-1], "identity": identity, "models": {}}
    for model in ("legacy", "residual_2048"):
        model_output = {}
        results["models"][model] = model_output
        for level, label, column, binary in (
            ("gate", "miss_any", 0, True), ("gate", "min_slack", 1, False),
            ("op", "slack", 0, False), ("op", "miss", 1, True), ("op", "wait_loss", 2, False),
        ):
            samples = []
            for group, row in enumerate(rows):
                if level == "gate":
                    samples.append((row["scene"], group, row["views"][model][level], row["gate_labels"][column]))
                else:
                    samples.extend((row["scene"], group, x, y[column])
                                   for x, y in zip(row["views"][model][level], row["labels"], strict=True))
            scene, group, x, y = zip(*samples, strict=True)
            train = np.isin(scene, TRAIN)
            x, y, scene, group = np.asarray(x), np.asarray(y), np.asarray(scene), np.asarray(group)
            for mlp in (False, True):
                name = f"{level}_{label}_{'mlp' if mlp else 'linear'}"
                predict = fit(x[train], y[train], scene[train] == TRAIN[-1], binary, mlp)
                guesses = predict(x[~train])
                record = metrics(y[~train], guesses, binary)
                record.update(train_n=int(train.sum()), test_n=int((~train).sum()))
                if level == "op" and not binary and label == "slack":
                    scores = []
                    for code, count in Counter(group[~train]).items():
                        if count < 2:
                            continue
                        indices = group[~train] == code
                        a, b = rankdata(y[~train][indices]), rankdata(guesses[indices])
                        if a.std() > 0 and b.std() > 0:
                            scores.append(float(np.corrcoef(a,b)[0,1]))
                    record.update(spearman_mean=float(np.mean(scores)) if scores else None, spearman_n=len(scores))
                model_output[name] = record
                for item in audit.values():
                    features = item["views"][model][level]
                    if level == "gate":
                        features = [features]
                    item["views"][model].setdefault("predictions", {})[name] = predict(features).tolist()
    for item in audit.values():
        if item["next_time"] is None:
            item["gate_labels"][0] = None
            for row in item["labels"]:
                row[1:] = [None, None]
        for view in item["views"].values():
            del view["gate"], view["op"]
    OUT.mkdir(parents=True, exist_ok=True)
    replay["write"](OUT / "e1_probe_metrics.json", results)
    replay["write"](OUT / "e1_val01_case_audit.json", audit)
