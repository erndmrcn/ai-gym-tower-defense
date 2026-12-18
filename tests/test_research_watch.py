"""Spectator timing and SDL window loop."""

import pytest

from ai_gym_td.research_watch import PlaybackClock, watch_research
from ai_gym_td.viewer import PygameViewer


def test_playback_clock_respects_speed_and_pause():
    clock = PlaybackClock(decision_seconds=0.125, speed_index=2)
    assert sum(clock.advance(0.0625) for _ in range(16)) == 8
    clock.paused = True
    assert clock.advance(0.25) == 0
    clock.paused = False
    clock.speed_index = 0
    assert sum(clock.advance(0.0625) for _ in range(16)) == 2


def test_live_window_steps_pauses_replays_and_exits(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    draw = PygameViewer.draw
    ticks = []
    events = (pygame.K_SPACE, pygame.K_SPACE, pygame.K_r, pygame.K_ESCAPE)

    def draw_and_control(viewer, game, **kwargs):
        draw(viewer, game, **kwargs)
        ticks.append(game.tick)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=events[len(ticks) - 1]))

    class Clock:
        def tick(self, fps):
            return 140

    monkeypatch.setattr(pygame.time, "Clock", Clock)
    monkeypatch.setattr(PygameViewer, "draw", draw_and_control)
    watch_research("chokepoint", seed=100, max_steps=2)
    assert ticks == [4, 4, 8, 0]
    assert not pygame.get_init()
