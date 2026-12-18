"""Episode metrics and headless replays for the proposal."""

from pathlib import Path

import numpy as np

from ai_gym_td.engine import BuildEvent, KillEvent, TowerDefenseGame
from ai_gym_td.render import PILRenderer, save_frames_as_gif
from ai_gym_td.research_agent import make_research_actor
from ai_gym_td.research_env import CombatPlacementHeuristic, PlacementHeuristic, make_scenario


def placement_metrics(env, placement):
    """Measure route reach at tile centers and actual shots separately."""
    covered = np.zeros(len(env.game.path), dtype=bool)
    towers = []
    for tower in env.game.towers.values():
        index = placement.by_name[tower.spec.name], tower.y, tower.x
        reach = placement.coverage[index]
        covered |= reach
        towers.append({
            "tower": tower.spec.name, "x": tower.x, "y": tower.y,
            "path_cells_in_range": int(reach.sum()), "shots": tower.shots_fired,
            "reaches_route": bool(placement.route_reach[index]),
            "damage": tower.total_damage,
        })
    outside = sum(not row["reaches_route"] for row in towers)
    return {
        "placements": towers,
        "off_path_towers": outside,
        "off_path_tower_rate": outside / len(towers) if towers else None,
        "never_fired_towers": sum(row["shots"] == 0 for row in towers),
        "path_coverage": float(covered.mean()),
    }


def evaluate_research(
    map_names, seeds, max_steps, checkpoint=None, gif=None, *, range_mask=False, greedy_scorer="coverage",
    spending_cap=None, policy_seed_offset=0,
):
    map_names, seeds = tuple(map_names), tuple(seeds)
    if not map_names or not seeds or max_steps < 1:
        raise ValueError("Evaluation requires maps, seeds and a positive step limit")
    if spending_cap is not None and spending_cap < 0:
        raise ValueError("Spending cap must be non-negative")
    results = []
    for map_name in map_names:
        env = make_scenario(map_name, max_steps, range_mask=range_mask, spending_cap=spending_cap)
        try:
            scorer = CombatPlacementHeuristic if checkpoint is None and greedy_scorer == "combat" else PlacementHeuristic
            placement = scorer(env)
            for seed in seeds:
                obs, info = env.reset(seed=seed)
                policy_seed = seed + policy_seed_offset
                act = make_research_actor(env, placement, checkpoint, policy_seed)
                renderer = PILRenderer(env.cfg, cell_px=20) if gif and not results else None
                frames = [renderer.render_frame(env.game)] if renderer else []
                total_reward = 0.0
                waits = waits_with_purchase = purchase_opportunities = kills = invalid = 0
                spending = {}
                opening_off_route_gold = 0
                opening_builds = opening_off_route_builds = 0
                wave_3_hp = None
                spent = 0
                for step in range(1, max_steps + 1):
                    action = act(obs, info)
                    if obs["action_mask"][1:].any():
                        purchase_opportunities += 1
                        waits_with_purchase += action[0] == 0
                    wave = info["wave"]
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    waits += action[0] == 0
                    invalid += info["invalid_action"]
                    for event in info["events"]:
                        if isinstance(event, BuildEvent):
                            spending[wave] = spending.get(wave, 0) + event.cost
                            spent += event.cost
                            if wave == 0:
                                opening_builds += 1
                                if not placement.route_reach[placement.by_name[event.tower], event.y, event.x]:
                                    opening_off_route_gold += event.cost
                                    opening_off_route_builds += 1
                        elif isinstance(event, KillEvent):
                            kills += 1
                    if renderer and (step % 4 == 0 or terminated or truncated):
                        frames.append(renderer.render_frame(env.game))
                    if wave_3_hp is None and (
                        info["wave"] > 3
                        or (info["wave"] == 3 and info["phase"] in (TowerDefenseGame.BUILD, TowerDefenseGame.WON))
                    ):
                        wave_3_hp = max(0, info["lives"])
                    if terminated or truncated:
                        break
                if renderer:
                    Path(gif).parent.mkdir(parents=True, exist_ok=True)
                    save_frames_as_gif(frames, gif, fps=12)
                if spent != env.gold_spent or (spending_cap is not None and spent > spending_cap):
                    raise RuntimeError("Evaluation spending disagrees with the environment")
                results.append({
                    "map": map_name, "seed": seed, "steps": step, "reward": total_reward,
                    "policy_seed": policy_seed if checkpoint is not None else None,
                    "phase": info["phase"], "truncated": truncated, "wave_reached": info["wave"],
                    "waves_survived": info["wave"] - int(info["phase"] in (
                        TowerDefenseGame.WAVE, TowerDefenseGame.LOST
                    )),
                    "base_hp": max(0, info["lives"]), "gold_spent": spent, "kills": kills,
                    "kills_per_gold": kills / spent if spent else None,
                    "wait_frequency": waits / step, "invalid_actions": invalid,
                    "wait_when_can_buy": (
                        waits_with_purchase / purchase_opportunities if purchase_opportunities else None
                    ),
                    "purchase_opportunities": purchase_opportunities,
                    "spending_per_wave": spending,
                    "opening_gold_spent": spending.get(0, 0),
                    "opening_off_route_gold": opening_off_route_gold,
                    "opening_off_route_build_rate": (
                        opening_off_route_builds / opening_builds if opening_builds else None
                    ),
                    "wave_3_completed": wave_3_hp is not None, "wave_3_hp": wave_3_hp,
                    **placement_metrics(env, placement),
                })
        finally:
            env.close()

    summary = {}
    for map_name in map_names:
        episodes = [row for row in results if row["map"] == map_name]
        summary[map_name] = {
            "win_rate": sum(row["phase"] == "won" for row in episodes) / len(episodes),
            "episodes": len(episodes),
            "truncations": sum(row["truncated"] for row in episodes),
            **{
                f"mean_{key}": sum(row[key] for row in episodes) / len(episodes)
                for key in (
                    "reward", "waves_survived", "base_hp", "gold_spent", "wait_frequency",
                    "off_path_towers", "never_fired_towers", "path_coverage",
                )
            },
        }
    return {"spending_cap": spending_cap, "maps": summary, "episodes": results}
