"""Shared scenarios and placement heuristic for the resource-allocation study."""

import numpy as np

from ai_gym_td.config import GameConfig
from ai_gym_td.env import TowerDefenseEnv

TRAIN_MAPS = ("s_curve", "straight")
TEST_MAPS = ("chokepoint", "spiral")
POLICIES = ()
STUDY_POLICIES = POLICIES
GREEDY_SCORERS = ("coverage",)
GREEDY_LABELS = {"coverage": "greedy"}
PROTOCOL = "balanced-routes-v1"
MAPS = {
    "s_curve": GameConfig.default_20x12,
    "straight": GameConfig.straight_path,
    "chokepoint": GameConfig.chokepoint_path,
    "spiral": GameConfig.spiral_path,
}
WAIT = (0, 0, 0)
REGION_COUNT = 4


def region_grid(height, width):
    y, x = np.indices((height, width))
    return (2 * y // height) * 2 + (2 * x // width)


def make_scenario(map_name, max_steps, *, range_mask=False, spending_cap=None):
    config = MAPS[map_name]()
    cls = RangeMaskedEnv if range_mask else TowerDefenseEnv
    return cls(config=config, max_env_steps=max_steps, render_mode=None, spending_cap=spending_cap)


class RangeMaskedEnv(TowerDefenseEnv):
    """Restrict builds to towers that cover a positive length of the route."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._in_range = route_reach(self)

    def action_masks(self):
        mask = super().action_masks()
        mask[1:] &= self._in_range
        return mask

    def _build_tower(self, x, y, name, tower_idx):
        if 0 <= y < self.cfg.height and 0 <= x < self.cfg.width:
            if not self._in_range[tower_idx - 1, y, x]:
                return None
        return super()._build_tower(x, y, name, tower_idx)


def path_coverage(env):
    cfg = env.cfg
    y, x = np.indices((cfg.height, cfg.width))
    path = np.asarray(env.game.path)
    distances_sq = (x[..., None] - path[:, 0]) ** 2 + (y[..., None] - path[:, 1]) ** 2
    ranges = np.array([cfg.towers[name].range for name in sorted(cfg.towers)])
    return distances_sq[None, ...] <= ranges[:, None, None, None] ** 2


def route_reach(env):
    """A segment enters the circle iff its closest point is strictly inside."""
    y, x = np.indices((env.cfg.height, env.cfg.width))
    cells = np.stack((x, y), axis=-1)[..., None, :]
    path = np.asarray(env.game.path)
    start, direction = path[:-1], np.diff(path, axis=0)
    offset = cells - start
    fraction = np.clip((offset * direction).sum(-1) / (direction ** 2).sum(-1), 0, 1)
    closest_sq = ((offset - fraction[..., None] * direction) ** 2).sum(-1).min(-1)
    ranges = np.array([env.cfg.towers[name].range for name in sorted(env.cfg.towers)])
    return closest_sq[None, ...] < ranges[:, None, None] ** 2


class PlacementHeuristic:
    """Rank candidates by marginal path coverage times damage per gold."""

    def __init__(self, env):
        cfg = env.cfg
        self.regions = region_grid(cfg.height, cfg.width)
        self.specs = [cfg.towers[name] for name in sorted(cfg.towers)]
        self.by_name = {name: i for i, name in enumerate(sorted(cfg.towers))}
        self.coverage = path_coverage(env)
        self.route_reach = route_reach(env)
        self.efficiency = np.array([
            spec.damage * spec.fire_rate / max(1, spec.cost) for spec in self.specs
        ])

    def choose(self, obs, info, tower=None, region=None):
        legal = obs["action_mask"][1:].astype(bool)
        if tower is not None:
            legal &= np.arange(1, len(self.specs) + 1)[:, None, None] == tower
        if region is not None:
            legal &= self.regions == region
        if not legal.any():
            return WAIT

        coverage = np.zeros(self.coverage.shape[-1])
        for built in info["snapshot"]["towers"]:
            coverage += self.coverage[self.by_name[built["name"]], built["y"], built["x"]]
        candidates = np.argwhere(legal)
        utility = (self.coverage[legal] / (1 + coverage)).sum(axis=1)
        utility *= self.efficiency[candidates[:, 0]]
        best = self.rank(utility, candidates, info["snapshot"])
        if utility[best] <= 0 and tower is None:
            return WAIT
        t, y, x = candidates[best]
        return int(t + 1), int(y), int(x)

    def rank(self, utility, candidates, snapshot):
        return utility.argmax()
