import numpy as np

from ai_gym_td.config import GameConfig
from ai_gym_td.engine import BuildEvent
from ai_gym_td.env import TowerDefenseEnv


def test_build_reports_cost_and_consistent_mask():
    env = TowerDefenseEnv(config=GameConfig.straight_path(), max_env_steps=10)
    obs, info = env.reset(seed=1)
    assert np.array_equal(obs["action_mask"], info["action_mask"])
    obs, _, _, _, info = env.step((1, 5, 3))
    events = [event for event in info["events"] if isinstance(event, BuildEvent)]
    assert len(events) == 1
    assert events[0].cost == env.cfg.starting_gold - info["gold"] == 25
    assert not obs["action_mask"][1:, 5, 3].any()
    assert np.array_equal(obs["action_mask"], info["action_mask"])
    assert env.step((1, 5, 3))[4]["invalid_action"]
    assert env.gold_spent == 25


def test_environment_rejects_purchase_above_remaining_cap():
    env = TowerDefenseEnv(config=GameConfig.straight_path(), max_env_steps=10, spending_cap=50)
    env.reset(seed=149)
    action = (1, 5, 3)
    next_obs, _, _, _, info = env.step(action)
    assert info["gold_spent"] == 25
    assert next_obs["action_mask"][1, 5, 4]
    assert not next_obs["action_mask"][2, 5, 4]
    assert env.step((2, 5, 4))[4]["invalid_action"]
    assert env.gold_spent == 25
    assert env.step((1, 5, 4))[4]["gold_spent"] == 50
    assert env.step((0, 0, 0))[4]["gold_spent"] == 50
    assert env.reset(seed=150)[1]["gold_spent"] == 0
