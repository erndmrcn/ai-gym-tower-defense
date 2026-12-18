"""Contracts shared by the study's scenarios, policies and experiment runner."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from ai_gym_td.engine import BuildEvent, Enemy
from ai_gym_td.research_env import (
    MAPS, POLICIES, TEST_MAPS, TRAIN_MAPS, WAIT, PlacementHeuristic, make_scenario,
)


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
