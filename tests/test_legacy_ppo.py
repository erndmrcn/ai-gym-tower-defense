import pytest

from ai_gym_td.env import TowerDefenseEnv


def test_legacy_checkpoint_loads_after_encoder_extraction():
    torch = pytest.importorskip("torch")
    from ai_gym_td.ppo import TowerDefensePPOAgent, batch_obs

    env = TowerDefenseEnv()
    agent = TowerDefensePPOAgent(env)
    agent.load_state_dict(torch.load("agent.pt", map_location="cpu", weights_only=True), strict=True)
    obs, _ = env.reset(seed=1)
    batched, _ = batch_obs([obs])
    with torch.no_grad():
        assert torch.isfinite(agent.get_value(batched)).all()
