"""路线一状态编码的间隙消息与资源隔离回归。"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from apal.envs.work3.core_types import ActionBranch, TaskStatus, TimeInterval
from apal.envs.work3.environment import AirLineEnvWork3
from apal.envs.work3.query_program import ConditionProgram
from apal.envs.work3.scheduling_queries import SchedulingQueries
from apal.models.work3 import actor_critic as policy
from apal.models.work3.actor_critic import ActorCriticWork3
from apal.models.work3.dcp_route1 import DirectedTaskEdges, gap_features, known_schedule
from apal.models.work3.ppo_trainer import PPOTrainerWork3

from .test_work3_m02_disturbed_pulse_trace import TEAMS, _two_aircraft_env_after_first_pulse


def route_actor() -> ActorCriticWork3:
    return ActorCriticWork3(condition_queries=True, query_injection_scope="worker",
                            state_fusion="dcp_route1").eval()


def capture_scores(actor: ActorCriticWork3, snapshot: object, teacher: dict) -> tuple:
    distributions = []
    original = policy.Categorical

    def capture(*args: object, **kwargs: object) -> torch.distributions.Categorical:
        distributions.append(kwargs["logits"].detach().clone())
        return original(*args, **kwargs)

    with patch.object(policy, "Categorical", capture):
        action, probability, value, record = actor.select_snapshot(snapshot, teacher_action=teacher)
    return distributions, action, probability, value, record


def test_single_edge_gap_changes_message() -> None:
    layer = DirectedTaskEdges(4)
    with torch.no_grad():
        layer.edge_value.weight.zero_()
        layer.edge_value.weight[:, 1] = torch.arange(1.0, 5.0)
    nodes = torch.arange(8.0).reshape(2, 4)
    index = torch.tensor([[0], [1]])
    short = gap_features(0.02, actual=True)
    long = gap_features(0.16, actual=True)
    before = layer(nodes, index, torch.tensor([short]))
    after = layer(nodes, index, torch.tensor([long]))
    torch.testing.assert_close(after[1] - before[1], 0.14 * torch.arange(1.0, 5.0))
    assert short[5] == 1 and long[5] == 0
    assert gap_features(0.02, actual=False)[5] == gap_features(None, actual=False)[5] == 0


def test_active_calendar_edges_merge_support_and_ignore_stale_reservations() -> None:
    env = AirLineEnvWork3(baseline_json_path=Path("data", "work3", "local_diagnostics", "mini210.json"))
    env.reset()
    team = (12, 72)
    for key in ("0_2", "0_3"):
        _, _, terminated, truncated, _ = env.step({
            "task_key": key, "branch": ActionBranch.STATION_EXECUTE, "team": team, "align": 0,
        })
        assert not terminated and not truncated
    assert env.state.tasks["0_2"].status == TaskStatus.RUNNING
    assert env.state.tasks["0_3"].status == TaskStatus.RESERVED

    actor = route_actor()
    builder = actor._get_graph_builder(env)
    facts = actor.build_graph_snapshot(env).dcp_facts
    is_resource = facts["edge_attr"][:, 0] == 1
    assert is_resource.sum() == 1
    assert facts["edge_index"][:, is_resource].flatten().tolist() == [
        builder.task_key_to_idx["0_2"], builder.task_key_to_idx["0_3"],
    ]
    assert facts["edge_attr"][is_resource].flatten().tolist() == list(gap_features(
        0.0, actual=True, resource_support=2,
    ))

    calendar = env.state.workers[team[0]]
    calendar.intervals.append(TimeInterval(0.2, 0.3, "0_3"))
    before = tuple(calendar.intervals)
    changed = actor.build_graph_snapshot(env).dcp_facts
    assert tuple(calendar.intervals) == before
    for key in ("edge_index", "edge_attr", "worker_edges", "worker_availability"):
        torch.testing.assert_close(changed[key], facts[key], rtol=0, atol=0)


def test_virtual_pool_is_structurally_isolated() -> None:
    env = AirLineEnvWork3(baseline_json_path=Path("data", "work3", "local_diagnostics", "mini210.json"))
    env.reset()
    actor = route_actor()
    snapshot = actor.make_decision_snapshot(env, torch.zeros(32), torch.zeros(2))
    selected = next(i for i, (stay, _) in enumerate(snapshot.branch_masks)
                    if stay and snapshot.query_tables[i].best().team)
    teacher = {"branch": ActionBranch.STATION_EXECUTE,
               "task_key": snapshot.candidate_task_keys[selected],
               "team": snapshot.query_tables[selected].best().team, "align": 0}
    graph = snapshot.graph_snapshot
    assert graph.dcp_facts["edge_index"].size(1) > 0
    waiting = env.state.current_cycle
    assert env.state.aircraft[waiting].current_station == -1
    assert graph.dcp_facts["cycle_aircraft"][1, 0] == waiting
    scores, action, lp, value, _ = capture_scores(actor, snapshot, teacher)
    changed = graph.clone()
    members = changed.dcp_facts["pool_membership"]
    members[5] = 1000
    members.requires_grad_()
    removed = graph.clone()
    removed.dcp_facts["pool_membership"] = removed.dcp_facts["pool_membership"][:5]
    observed = []
    hook = actor.graph_encoder.dcp_route1.task_edges
    inputs = (snapshot.state_features.unsqueeze(0), snapshot.time_features.unsqueeze(0))
    attention = hook.attention

    def compare_attention(*args: object) -> torch.Tensor:
        weights = attention(*args)
        observed.append(weights.detach())
        return weights

    for candidate in (changed, removed):
        with patch.object(hook, "attention", compare_attention):
            base = actor.graph_encoder(graph, return_hierarchical=True)
            result = actor.graph_encoder(candidate, return_hierarchical=True)
        torch.testing.assert_close(*observed[-2:], rtol=0, atol=1e-6)
        for actual, expected in zip(result[:3], base[:3], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
        for field in base[3]:
            torch.testing.assert_close(result[3][field], base[3][field], rtol=0, atol=1e-6)
        perturbed_scores, actual_action, actual_lp, actual_v, record = capture_scores(
            actor, replace(snapshot, graph_snapshot=candidate), teacher,
        )
        assert (actual_action, actual_lp, actual_v) == (action, lp, value)
        for original, changed_scores in zip(scores, perturbed_scores, strict=True):
            torch.testing.assert_close(changed_scores, original, rtol=0, atol=1e-6)
        replay = actor.evaluate_action_log_probs(*inputs, [record])[1]
        assert replay.item() == pytest.approx(lp, abs=1e-6)
        if candidate is changed:
            result[0].square().sum().backward()
            assert members.grad is not None and not members.grad[5].any()


def test_role_layout_and_empty_supply(tmp_path: Path) -> None:
    env = _two_aircraft_env_after_first_pulse(tmp_path)
    actor = route_actor()
    builder = actor._get_graph_builder(env)
    current = env.state.tasks["0_18"]
    unstamped = replace(current, status=TaskStatus.RESERVED, scheduled_start=10.0, execution_duration=None)
    assert known_schedule(unstamped) == (10.0, None)
    graph = actor.build_graph_snapshot(env)
    facts = graph.dcp_facts
    task_idx = builder.task_key_to_idx[current.task_key]
    assert facts["task_role"][task_idx] == 0
    assert facts["task_stage"][task_idx] == 1
    assert facts["cycle_aircraft"][1, 2] == 0
    assert env.state.aircraft[1].current_station == 0
    assert facts["aircraft_roles"][1, 0] == 0
    original = current.current_station
    current.current_station = original + 1
    current.status = TaskStatus.POSTPONED
    env.state.move_task_station(current, original, current.current_station)
    postponed = actor.build_graph_snapshot(env).dcp_facts
    assert postponed["task_stage"][task_idx] == 2 and postponed["task_role"][task_idx] == 1
    assert postponed["aircraft_roles"][0].tolist() == [-1, 0, 1, 2, 2]
    env.state.aircraft[0].current_station = 4
    last = actor.build_graph_snapshot(env)
    assert last.dcp_facts["aircraft_roles"][0].tolist() == [-1, -1, -1, -1, 0]

    # 同一个工人同时属于两个技能池，人时按技能等分且站位总供给只计一次。
    worker = int(torch.nonzero(facts["worker_stations"][1])[0])
    facts["pool_membership"][1, :, worker] = 0
    facts["pool_membership"][1, :2, worker] = 1
    facts["pool_membership"][2] = 0
    facts["worker_stations"][2] = 0
    module = actor.graph_encoder.dcp_route1
    modules = (module.pool, module.resource)
    captures = []
    handles = [child.register_forward_pre_hook(lambda _, args: captures.append(args[0].detach()))
               for child in modules]
    try:
        context = actor.graph_encoder(graph)[0]
    finally:
        for handle in handles:
            handle.remove()
    expected_hours = facts["worker_stations"][1] @ facts["worker_availability"]
    torch.testing.assert_close(captures[0][1, :, -1].sum(), expected_hours)
    assert captures[1][1, -2] == expected_hours
    assert not captures[0][2].any() and captures[1][2, -2] == 0
    assert torch.isfinite(context).all()
    context.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())
    assert module.station_summary[0].weight.grad is not None
    assert torch.count_nonzero(module.station_summary[0].weight.grad)

    empty = graph.clone()
    for key in ("pool_membership", "worker_stations"):
        empty.dcp_facts[key].zero_()
    for key in ("task_role", "aircraft_roles", "cycle_aircraft"):
        empty.dcp_facts[key].fill_(-1)
    context, _, _, hierarchy = actor.graph_encoder(empty, return_hierarchical=True)
    assert all(not hierarchy[key].any() for key in ("aircraft", "station_current", "station_next"))
    context.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())


def test_common_initialization_leaves_rng_and_shared_parameters_equal() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        legacy = ActorCriticWork3(condition_queries=True, query_injection_scope="worker")
        old_rng = torch.get_rng_state()
        torch.manual_seed(43)
        route = route_actor()
        torch.testing.assert_close(torch.get_rng_state(), old_rng, rtol=0, atol=0)
    shared = legacy.state_dict().keys() & route.state_dict().keys()
    assert shared
    for name in shared:
        torch.testing.assert_close(legacy.state_dict()[name], route.state_dict()[name], rtol=0, atol=0)


def test_replay_branches_and_checkpoint_without_live_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _two_aircraft_env_after_first_pulse(tmp_path)
    actor = route_actor()
    snapshot = actor.make_decision_snapshot(env, torch.zeros(32), torch.zeros(2))
    advance = {"branch": ActionBranch.ADVANCE_TO_NEXT_EVENT}
    stay = {"branch": ActionBranch.STATION_EXECUTE, "task_key": "0_18", "team": TEAMS[18], "align": 1}
    postpone = {"branch": ActionBranch.POSTPONE, "task_key": "0_18"}
    cases = [(snapshot, stay), (snapshot, postpone)]
    # 预约开启真实事件推进分支，之后构造只有待处理事件的零供给快照。
    env.step(stay)
    updated = actor.make_decision_snapshot(env, torch.zeros(32), torch.zeros(2))
    assert updated.advance_available
    cases.append((updated, advance))
    for worker in env.state.station_worker_bindings[0]:
        env.worker_skills[worker] = frozenset()
    forced = actor.make_decision_snapshot(env, torch.zeros(32), torch.zeros(2), allow_postpone=False)
    assert not forced.candidate_task_keys
    assert env.event_queue.peek() is not None
    cases.append((forced, advance))
    outputs = [actor.select_snapshot(s, teacher_action=teacher) for s, teacher in cases]
    inputs = (torch.stack([s.state_features for s, _ in cases]),
              torch.stack([s.time_features for s, _ in cases]))
    for (s, _), (_, _, _, record) in zip(cases, outputs, strict=True):
        assert record["candidate_task_keys"] == s.candidate_task_keys
        assert record["candidate_branch_masks"] == s.branch_masks
        assert record["graph_snapshot"].dcp_fact_version == s.graph_snapshot.dcp_fact_version
        for key, data in record["graph_snapshot"].dcp_facts.items():
            assert data.device.type == "cpu"
            torch.testing.assert_close(data, s.graph_snapshot.dcp_facts[key], rtol=0, atol=0)
    assert [result[3]["action_type"] for result in outputs] == [
        "schedule", "schedule", "advance_to_next_event", "forced_advance",
    ]

    def reject(*args: object, **kwargs: object) -> None:
        raise AssertionError("重放与截断估值不能调用实时查询")

    monkeypatch.setattr(SchedulingQueries, "completions", reject)
    monkeypatch.setattr(ConditionProgram, "execute_candidates", reject)
    records = [result[3] for result in outputs]
    values, replay, entropy = actor.evaluate_action_log_probs(*inputs, records)
    torch.testing.assert_close(replay, torch.tensor([result[1] for result in outputs]), rtol=0, atol=1e-6)
    torch.testing.assert_close(values, torch.tensor([result[2] for result in outputs]), rtol=0, atol=1e-6)
    assert torch.isfinite(entropy).all()
    bootstrap = actor.encode_state(forced.state_features, forced.time_features, forced.graph_snapshot)[0]
    torch.testing.assert_close(bootstrap, values[-1], rtol=0, atol=1e-6)
    path = tmp_path / "dcp.pt"
    PPOTrainerWork3(actor, create_optimizer=False).save_checkpoint(str(path))
    restored = route_actor()
    PPOTrainerWork3(restored, create_optimizer=False).load_checkpoint(str(path))
    torch.testing.assert_close(restored.evaluate_action_log_probs(*inputs, records)[1], replay, rtol=0, atol=1e-6)
    legacy = ActorCriticWork3(condition_queries=True, query_injection_scope="worker")
    with pytest.raises(ValueError, match="输入语义"):
        PPOTrainerWork3(legacy, create_optimizer=False).load_checkpoint(str(path))
