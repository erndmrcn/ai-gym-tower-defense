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

def test_second_tesla_skips_enemy_killed_in_same_tick():
    env = TowerDefenseEnv(config=GameConfig.straight_path(), max_env_steps=100, render_mode=None)
    env.reset(seed=149)
    game = env.game
    game._gold = 160
    first = game.build_tower(2, 5, "tesla")
    second = game.build_tower(3, 5, "tesla")
    game.start_next_wave()
    game._spawn_queue = [(999, "scout")]
    game.enemies[99] = Enemy(99, env.cfg.enemies["scout"], 3, 0, 3, 6, 1, 28)
    game.step(1 / 30)
    assert game.towers[first].shots_fired == 1
    assert game.towers[second].shots_fired == 0
    assert game.gold == 5
    assert sum(isinstance(event, KillEvent) for event in game.events_this_step) == 1

def test_cannon_records_direct_and_splash_damage():
    env = TowerDefenseEnv(config=GameConfig.straight_path(), max_env_steps=100, render_mode=None)
    env.reset(seed=149)
    game = env.game
    tid = game.build_tower(3, 5, "cannon")
    game.start_next_wave()
    game._spawn_queue = [(999, "grunt")]
    game.enemies[99] = Enemy(99, env.cfg.enemies["grunt"], 3, 0, 3, 6, 60, 60)
    game.enemies[100] = Enemy(100, env.cfg.enemies["grunt"], 3, 0.2, 3.2, 6, 60, 60)
    for _ in range(12):
        game.step(1 / 30)
    assert sum(enemy.hp for enemy in game.enemies.values()) == pytest.approx(75.2)
    assert game.towers[tid].total_damage == pytest.approx(44.8)
