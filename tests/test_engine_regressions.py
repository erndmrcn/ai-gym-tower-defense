import pytest

from ai_gym_td.config import GameConfig
from ai_gym_td.engine import Enemy, KillEvent, TowerDefenseGame
from ai_gym_td.env import TowerDefenseEnv


def test_spiral_preserves_configured_route():
    cfg = GameConfig.spiral_path()
    assert TowerDefenseGame(cfg).path == cfg.path


def test_spawn_schedule_does_not_delay_early_scouts():
    env = TowerDefenseEnv(config=GameConfig.straight_path(), max_env_steps=100, render_mode=None)
    env.reset(seed=149)
    env.game.start_next_wave()
    for _ in range(10):
        env.game.step(1 / 30)
    assert len(env.game.enemies) == 1
    for _ in range(35):
        env.game.step(1 / 30)
    assert len(env.game.enemies) == 3
