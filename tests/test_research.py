"""Contracts shared by the study's scenarios, policies and experiment runner."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from ai_gym_td.engine import BuildEvent, Enemy
from ai_gym_td.research_env import (
    MAPS, STUDY_POLICIES, TEST_MAPS, TRAIN_MAPS, WAIT, PlacementHeuristic, make_scenario,
)

from ai_gym_td.research_eval import evaluate_research, placement_metrics
from ai_gym_td.research_report import evaluation_rows, learning_auc, paired_budget_rows


@pytest.mark.parametrize("map_name", MAPS)
def test_research_scenarios_are_seeded_gym_envs(map_name):
    env = make_scenario(map_name, 20)
    check_env(env, skip_render_check=True)
    assert not set(TRAIN_MAPS) & set(TEST_MAPS)
    assert env.game.path == env.cfg.path

def test_placement_and_spending_use_current_engine_legality():
    env = make_scenario("s_curve", 20)
    placement = PlacementHeuristic(env)
    obs, info = env.reset(seed=1)
    tower, y, x = placement.choose(obs, info, tower=1, region=2)
    assert tower == 1 and placement.regions[y, x] == 2
    assert obs["action_mask"][tower, y, x]

    obs, _, _, _, info = env.step((tower, y, x))
    events = [event for event in info["events"] if isinstance(event, BuildEvent)]
    assert len(events) == 1
    assert events[0].cost == env.cfg.starting_gold - info["gold"]
    assert not obs["action_mask"][1:, y, x].any()

def test_straight_range_mask_excludes_tesla_tangent():
    env = make_scenario("straight", 100, range_mask=True)
    obs, _ = env.reset(seed=149)
    assert obs["action_mask"][4, 4, 10]
    assert not obs["action_mask"][4, 3, 10]
    assert not obs["action_mask"][4, 2, 10]
    assert obs["action_mask"][1, 3, 10]
    _, _, _, _, info = env.step((4, 3, 10))
    assert info["invalid_action"]
    assert info["gold"] == 120


def test_combat_greedy_can_choose_cannon_against_a_cluster():
    from ai_gym_td.research_env import CombatPlacementHeuristic

    env = make_scenario("straight", 20, range_mask=True)
    env.reset(seed=149)
    env.game.start_next_wave()
    grunt = env.cfg.enemies["grunt"]
    for i in range(5):
        env.game.enemies[i + 100] = Enemy(i + 100, grunt, 10, 0, 10, 6, 60, 60)
    obs = env._observe()
    info = env._base_info(obs["action_mask"])
    old = PlacementHeuristic(env).choose(obs, info)
    action = CombatPlacementHeuristic(env).choose(obs, info)
    assert old[0] == 1
    assert action[0] == 2
    assert obs["action_mask"][action]
    assert env.step(action)[4]["placed_tower"]


def test_legal_tower_can_be_out_of_range():
    env = make_scenario("straight", 20)
    placement = PlacementHeuristic(env)
    obs, _ = env.reset(seed=1)
    y, x = np.argwhere(obs["action_mask"][1] & ~placement.coverage[0].any(axis=-1))[0]
    _, _, _, _, info = env.step((1, y, x))
    metrics = placement_metrics(env, placement)
    assert not info["invalid_action"]
    assert metrics["off_path_towers"] == metrics["never_fired_towers"] == 1
    assert metrics["path_coverage"] == 0
    assert metrics["placements"][0]["path_cells_in_range"] == 0

    masked = make_scenario("straight", 20, range_mask=True)
    obs, _ = masked.reset(seed=1)
    assert not obs["action_mask"][1, y, x]
    assert obs["action_mask"][WAIT]
    _, _, _, _, info = masked.step((1, y, x))
    assert info["invalid_action"]
    assert info["gold"] == masked.cfg.starting_gold

def test_greedy_gif_and_metrics(tmp_path):
    from PIL import Image

    gif = tmp_path / "replay.gif"
    report = evaluate_research(TRAIN_MAPS[:1], [100], 8, gif=gif)
    row = report["episodes"][0]
    assert row["gold_spent"] == sum(row["spending_per_wave"].values()) > 0
    assert row["invalid_actions"] == 0
    assert row["off_path_towers"] == 0
    assert row["path_coverage"] > 0
    with Image.open(gif) as replay:
        assert replay.n_frames > 1

@pytest.mark.parametrize("budget, expected", [(0, 0), (49, 25), (50, 50)])
def test_spending_cap_is_reset_and_wait_stays_available(budget, expected):
    result = evaluate_research(["straight"], [149, 150], 4, spending_cap=budget)
    assert result["spending_cap"] == budget
    assert [episode["gold_spent"] for episode in result["episodes"]] == [expected, expected]
    assert not any(episode["invalid_actions"] for episode in result["episodes"])


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield torch
    torch.set_num_threads(previous)

@pytest.mark.parametrize("architecture", STUDY_POLICIES)
@pytest.mark.parametrize("range_mask", [False, True])
def test_policy_masks_and_rollout_rescoring(torch_cpu, architecture, range_mask):
    torch = torch_cpu
    from ai_gym_td.research_policy import ResearchPolicy, tensor_observation

    env = make_scenario("straight", 20, range_mask=range_mask)
    obs, info = env.reset(seed=1)
    placement = PlacementHeuristic(env)
    model = ResearchPolicy(env, architecture)
    tensor_obs = tensor_observation(obs, "cpu")
    batch = {key: value.repeat((32,) + (1,) * (value.ndim - 1)) for key, value in tensor_obs.items()}
    with torch.no_grad():
        actions, sampled_log_prob, _, _ = model.decision(batch)
        _, replayed_log_prob, _, _ = model.decision(batch, actions)
    torch.testing.assert_close(sampled_log_prob, replayed_log_prob)
    for action in actions:
        decoded = model.decode(action, obs, info, placement)
        assert obs["action_mask"][decoded]
        if architecture == "hybrid" and decoded != WAIT:
            assert placement.regions[decoded[1:]] == action[1].item()

    batch["action_mask"][:, 1:] = 0
    actions, log_prob, entropy, _ = model.decision(batch)
    assert not actions.any()
    assert torch.equal(log_prob, torch.zeros_like(log_prob))
    assert torch.equal(entropy, torch.zeros_like(entropy))
    (log_prob + entropy).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

def test_gae_bootstraps_truncation_without_crossing_reset(torch_cpu):
    torch = torch_cpu
    from ai_gym_td.research_train import advantages_for_rollout

    result = advantages_for_rollout(
        torch.tensor([1.0, 2.0, 100.0]), torch.zeros(3),
        torch.tensor([0.0, 5.0, 0.0]), torch.tensor([0.0, 1.0, 1.0]), 0.5, 1.0,
    )
    torch.testing.assert_close(result, torch.tensor([3.25, 4.5, 100.0]))

@pytest.mark.parametrize("architecture", STUDY_POLICIES)
@pytest.mark.parametrize("range_mask", [False, True])
def test_short_training_and_held_out_eval(torch_cpu, architecture, range_mask):
    from ai_gym_td.research_train import TrainingConfig, train_research

    checkpoint = train_research(TrainingConfig(
        architecture, total_steps=10, rollout_steps=4, max_episode_steps=3, epochs=1, range_mask=range_mask,
    ))
    assert checkpoint["steps"] == 10
    assert checkpoint["map_steps"] == {"s_curve": 5, "straight": 5}
    assert [row["map"] for row in checkpoint["learning_curve"]] == list(TRAIN_MAPS)
    assert [row["step"] for row in checkpoint["learning_curve"]] == [5, 7]
    assert np.isfinite(checkpoint["learning_curve_auc"])
    result = evaluate_research(TEST_MAPS, [100], 4, checkpoint, range_mask=range_mask)
    assert set(result["maps"]) == set(TEST_MAPS)
    assert all(row["invalid_actions"] == 0 for row in result["episodes"])
    if range_mask:
        assert all(row["off_path_towers"] == 0 for row in result["episodes"])


def test_independent_range_mask_preserves_relative_joint_mass(torch_cpu):
    torch = torch_cpu
    from ai_gym_td.research_policy import ResearchPolicy, tensor_observation

    env = make_scenario("straight", 20, range_mask=True)
    obs, _ = env.reset(seed=1)
    model = ResearchPolicy(env, "independent")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        _, log_prob, _, _ = model.decision(tensor_observation(obs, "cpu"), torch.zeros((1, 2), dtype=torch.long))
    vacant = np.count_nonzero(obs["grid"][..., 0] == 0)
    valid_pairs = obs["action_mask"][1:].sum()
    assert log_prob.exp().item() == pytest.approx(1 / (1 + valid_pairs / vacant))


def test_one_region_hybrid_can_decode_across_old_quadrants(torch_cpu):
    from ai_gym_td.research_policy import ResearchPolicy, tensor_observation

    env = make_scenario("straight", 10)
    policy = ResearchPolicy(env, "hybrid-one-region")
    placement = PlacementHeuristic(env)
    for y, x in ((1, 1), (9, 18)):
        obs, info = env.reset(seed=149)
        obs["action_mask"][1:] = 0
        obs["action_mask"][1, y, x] = 1
        action = torch_cpu.tensor([[1, 0]])
        _, log_prob, entropy, _ = policy.decision(tensor_observation(obs, "cpu"), action)
        assert torch_cpu.isfinite(log_prob).all() and torch_cpu.isfinite(entropy).all()
        assert policy.decode(action[0], obs, info, placement) == (1, y, x)


def test_shared_autoregressive_can_change_cell_preference_by_tower(torch_cpu):
    from ai_gym_td.research_policy import ResearchPolicy, tensor_observation

    torch = torch_cpu
    env = make_scenario("straight", 10)
    obs, _ = env.reset(seed=149)
    obs["action_mask"][1:] = 0
    obs["action_mask"][1:3, 0, :2] = 1
    obs["grid"][0, 0, 0] = 1
    obs["grid"][0, 1, 0] = 0
    policy = ResearchPolicy(env, "autoregressive-shared")
    with torch.no_grad():
        for param in policy.parameters():
            param.zero_()
        policy.cell_key.weight[0, 0] = 1
        policy.tower_embedding.weight[0, 0] = 1
        policy.tower_embedding.weight[1, 0] = -1
        inp = tensor_observation(obs, "cpu")
        def score(tower, cell):
            return policy.decision(inp, torch.tensor([[tower, cell]]))[1].item()
        assert score(1, 0) > score(1, 1)
        assert score(2, 0) < score(2, 1)
        assert score(1, 2) == float("-inf")
    assert policy.actor_parameter_count() < ResearchPolicy(env, "autoregressive").actor_parameter_count()


def test_auc_uses_shared_interval():
    runs = [
        {"learning_curve": [{"step": 10, "reward": 0}, {"step": 30, "reward": 20}]},
        {"learning_curve": [{"step": 20, "reward": 10}, {"step": 40, "reward": 10}]},
    ]
    assert learning_auc(runs) == ((20, 30), [150.0, 100.0])

def test_report_requires_paired_eval_seeds():
    def report(training_seed, eval_seed, reward):
        return {
            "policy": "flat", "training_seed": training_seed, "max_episode_steps": 8000,
            "episodes": [{"map": "spiral", "seed": eval_seed, "reward": reward,
                          "phase": "lost", "truncated": False}],
        }

    rows = evaluation_rows([report(1, 100, 1), report(2, 100, 3)])
    assert rows[0]["mean_reward"] == 2
    assert rows[0]["sd_reward"] == pytest.approx(2 ** 0.5)
    with pytest.raises(ValueError, match="matching evaluation seeds"):
        evaluation_rows([report(1, 100, 1), report(2, 101, 3)])

def test_report_rejects_mixed_training_budgets():
    def report(seed, steps):
        return {
            "policy": "flat", "training_seed": seed, "max_episode_steps": 12000,
            "protocol": "balanced-routes-v1", "training_steps": steps,
            "map_steps": {"s_curve": steps // 2, "straight": steps // 2},
            "episodes": [{"map": "spiral", "seed": 149, "reward": 1,
                          "phase": "won", "truncated": False}],
        }

    with pytest.raises(ValueError, match="training budgets"):
        evaluation_rows([report(1, 50000), report(2, 5000)])

def test_report_writes_paired_training_seed_effects(tmp_path):
    import csv
    import json

    from ai_gym_td.research_report import write_report

    for training_seed, base_hp, range_hp in ((1, 5, 11), (2, 10, 8)):
        for masked, hp in ((False, base_hp), (True, range_hp)):
            report = {
                "policy": "flat", "training_seed": training_seed, "max_episode_steps": 12000,
                "range_mask": masked, "training_range_mask": masked,
                "episodes": [{"map": "spiral", "seed": 149, "base_hp": hp,
                              "phase": "won", "truncated": False}],
            }
            (tmp_path / f"{training_seed}-{masked}.eval.json").write_text(json.dumps(report))
    write_report([tmp_path], tmp_path / "report")
    with (tmp_path / "report" / "paired-mask-effects.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["training_seed"]) for row in rows] == [1, 2]
    assert [float(row["delta_base_hp"]) for row in rows] == [6, -2]

def test_budget_report_pairs_matched_seed_and_cap():
    base = {
        "policy": "flat", "training_seed": 1, "max_episode_steps": 12000, "spending_cap": 500,
        "episodes": [{"map": "spiral", "seed": 149, "phase": "lost", "truncated": False, "base_hp": 0}],
    }
    retrained = {**base, "training_spending_cap": 500, "episodes": [
        {**base["episodes"][0], "phase": "won", "base_hp": 20},
    ]}
    unmatched = {**retrained, "training_seed": 2}
    comparison = evaluation_rows([base, retrained, unmatched])
    assert len(comparison) == 2
    rows = paired_budget_rows([base, retrained, unmatched])
    assert len(rows) == 1
    assert rows[0]["delta_win_rate"] == 1
    assert rows[0]["delta_base_hp"] == 20

def test_validation_does_not_change_training_weights(torch_cpu):
    from ai_gym_td.research_train import TrainingConfig, train_research

    torch = torch_cpu
    options = dict(total_steps=10, rollout_steps=4, max_episode_steps=3, epochs=1)
    baseline = train_research(TrainingConfig("flat", **options))
    calls = []

    def validate(step, payload):
        torch.manual_seed(991)
        torch.rand(100)
        calls.append((step, sum(payload["map_steps"].values())))
        return {"step": step}

    actual = train_research(
        TrainingConfig("flat", validation_steps=(0, 4, 10), **options), on_checkpoint=validate,
    )
    assert calls == [(0, 0), (4, 4), (10, 10)]
    assert [point["step"] for point in actual["validation_curve"]] == [0, 4, 10]
    assert actual["map_steps"] == {"s_curve": 5, "straight": 5}
    for key, weight in baseline["weights"].items():
        torch.testing.assert_close(weight, actual["weights"][key], rtol=0, atol=0)

def test_validation_auc_requires_matched_step_grid():
    from ai_gym_td.research_report import validation_auc

    curve = [{"step": 0, "mean_reward": 0}, {"step": 4, "mean_reward": 2}, {"step": 10, "mean_reward": 2}]
    assert validation_auc(curve, [0, 4, 10]) == 16
    with pytest.raises(ValueError, match="validation steps"):
        validation_auc(curve[::2], [0, 4, 10])
