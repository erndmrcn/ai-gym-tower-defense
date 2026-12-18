import pytest

from ai_gym_td.config import GameConfig
from ai_gym_td.engine import TowerDefenseGame
from ai_gym_td.viewer import PygameViewer


def test_viewer_supports_external_event_polling(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    cfg = GameConfig.default_20x12()
    viewer = PygameViewer(cfg, hud_height=110)
    try:
        game = TowerDefenseGame(cfg)
        viewer.draw(game)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        viewer.draw(game, fps=0, poll_events=False, hud_lines=("test",), inspect_cell=(0, 0))
        assert any(e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE for e in pygame.event.get())
    finally:
        viewer.close()
    assert not pygame.get_init()
