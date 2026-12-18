"""Run a research policy in a real-time Pygame spectator window."""

from dataclasses import dataclass

from ai_gym_td.research_agent import make_research_actor
from ai_gym_td.research_env import GREEDY_LABELS, CombatPlacementHeuristic, PlacementHeuristic, make_scenario
from ai_gym_td.viewer import PygameViewer

SPEEDS = (0.25, 0.5, 1, 2, 4, 8)
CONTROLS = "Space pause  |  Left/Right speed  |  Click inspect  |  R replay  |  Esc quit"


@dataclass
class PlaybackClock:
    decision_seconds: float
    speed_index: int
    pending: float = 0.0
    paused: bool = False

    @property
    def speed(self):
        return SPEEDS[self.speed_index]

    def advance(self, wall_seconds):
        if self.paused:
            return 0
        self.pending += min(wall_seconds, 0.25) * self.speed
        decisions = int(self.pending / self.decision_seconds)
        self.pending -= decisions * self.decision_seconds
        return decisions


def watch_research(map_name, seed, max_steps, checkpoint=None, speed=1, *, range_mask=False, greedy_scorer="coverage"):
    env = make_scenario(map_name, max_steps, range_mask=range_mask)
    viewer = None
    try:
        name = checkpoint["config"]["architecture"] if checkpoint else GREEDY_LABELS[greedy_scorer]
        if range_mask:
            name = f"{name} + range mask"
        viewer = PygameViewer(env.cfg, hud_height=110, caption=f"AI Gym TD | {name} | {map_name}")
        pygame = viewer.pygame
        scorer = CombatPlacementHeuristic if checkpoint is None and greedy_scorer == "combat" else PlacementHeuristic
        placement = scorer(env)
        playback = PlaybackClock(env.steps_per_action / env.cfg.tick_rate, SPEEDS.index(speed))
        obs, info = env.reset(seed=seed)
        act = make_research_actor(env, placement, checkpoint, seed)
        selected = None
        steps = reward = 0
        done = False
        last_build = "None yet"
        names = tuple(sorted(env.cfg.towers))
        print(CONTROLS, flush=True)

        while True:
            elapsed = viewer.clock.tick(60) / 1000
            restarted = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    return
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    x, y = (coordinate // viewer.cell for coordinate in event.pos)
                    selected = (x, y) if y < env.cfg.height else None
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_SPACE:
                    playback.paused = not playback.paused
                elif event.key == pygame.K_LEFT:
                    playback.speed_index = max(0, playback.speed_index - 1)
                elif event.key == pygame.K_RIGHT:
                    playback.speed_index = min(len(SPEEDS) - 1, playback.speed_index + 1)
                elif event.key == pygame.K_r:
                    obs, info = env.reset(seed=seed)
                    act = make_research_actor(env, placement, checkpoint, seed)
                    steps = reward = 0
                    done = False
                    restarted = True
                    playback.pending = 0.0
                    playback.paused = False
                    last_build = "None yet"
                    selected = None

            if not done and not restarted:
                for _ in range(playback.advance(elapsed)):
                    tower, y, x = act(obs, info)
                    obs, delta, terminated, truncated, info = env.step((tower, y, x))
                    steps += 1
                    reward += delta
                    if info["placed_tower"]:
                        last_build = f"{names[tower - 1]} at ({x}, {y})"
                    done = terminated or truncated
                    if done:
                        break
            status = (
                ("Step limit" if truncated else info["phase"].upper())
                if done else "Paused" if playback.paused else "Playing"
            )
            detail = f"Last build: {last_build}"
            if selected is not None:
                for built in env.game.towers.values():
                    if (built.x, built.y) == selected:
                        reach = placement.coverage[placement.by_name[built.spec.name], built.y, built.x]
                        detail = (
                            f"{built.spec.name} {selected}  |  Range {built.spec.range:g}  |  "
                            f"Path cells in range {reach.sum()}  |  Shots {built.shots_fired}"
                        )
                        break
                else:
                    detail = f"Cell {selected} has no tower"
            viewer.draw(env.game, fps=0, poll_events=False, inspect_cell=selected, hud_lines=(
                f"{name} / {map_name} / seed {seed}   {status} {playback.speed:g}x   "
                f"Step {steps}/{max_steps}   Return {reward:+.2f}",
                detail,
                CONTROLS,
            ))
    finally:
        if viewer is not None:
            viewer.close()
        env.close()
