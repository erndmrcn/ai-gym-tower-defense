"""Matched actor-critics for the proposal's four action representations."""

import torch
from torch import nn
from torch.distributions import Categorical

from ai_gym_td.ppo import TowerDefenseEncoder
from ai_gym_td.research_env import STUDY_POLICIES, WAIT


def tensor_observation(obs, device):
    return {key: torch.as_tensor(value, device=device).unsqueeze(0) for key, value in obs.items()}


def masked_categorical(logits, mask):
    return Categorical(logits=logits.masked_fill(~mask, -torch.inf))


class ResearchPolicy(TowerDefenseEncoder):
    """One shared encoder and critic. Each head defines a distribution over decisions."""

    def __init__(self, env, architecture):
        super().__init__(env)
        if architecture not in STUDY_POLICIES:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.architecture = architecture
        types, self.height, self.width = map(int, env.action_space.nvec)
        self.towers = types - 1
        self.cells = self.height * self.width
        self.value_head = nn.Linear(256, 1)
        self.joint = nn.Linear(256, 1 + self.towers * self.cells)

    def actor_parameter_count(self):
        return sum(p.numel() for name, p in self.named_parameters()
                   if name.startswith(("joint.", "tower_head.", "cell_", "tower_embedding.")))

    def get_value(self, obs):
        return self.value_head(self._features(obs)).squeeze(-1)

    def decision(self, obs, action=None):
        """Sample a latent [type, destination] or rescore one from a rollout."""
        features = self._features(obs)
        value = self.value_head(features).squeeze(-1)
        legal = obs["action_mask"][:, 1:].flatten(2).bool()
        batch = legal.shape[0]
        wait = torch.ones((batch, 1), dtype=torch.bool, device=legal.device)

        destinations = legal.shape[-1]
        dist = masked_categorical(self.joint(features), torch.cat((wait, legal.flatten(1)), 1))
        if action is None:
            index = dist.sample()
            tower = torch.where(index == 0, 0, (index - 1) // destinations + 1)
            destination = torch.where(index == 0, 0, (index - 1) % destinations)
            action = torch.stack((tower, destination), dim=-1)
        else:
            tower, destination = action.unbind(-1)
            index = torch.where(tower == 0, 0, 1 + (tower - 1) * destinations + destination)
        return action, dist.log_prob(index), dist.entropy(), value

    def decode(self, action, obs, info, placement):
        tower, destination = map(int, action)
        if tower == 0:
            return WAIT
        y, x = divmod(destination, self.width)
        return tower, y, x
