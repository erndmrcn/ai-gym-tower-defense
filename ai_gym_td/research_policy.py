"""Matched actor-critics for the proposal's four action representations."""

import torch
from torch import nn
from torch.distributions import Categorical

from ai_gym_td.ppo import TowerDefenseEncoder
from ai_gym_td.research_env import REGION_COUNT, STUDY_POLICIES, WAIT, RangeMaskedEnv, region_grid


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
        self.range_mask = isinstance(env, RangeMaskedEnv)
        types, self.height, self.width = map(int, env.action_space.nvec)
        self.towers = types - 1
        self.cells = self.height * self.width
        self.region_count = 1 if architecture == "hybrid-one-region" else REGION_COUNT
        self.is_hybrid = architecture in ("hybrid", "hybrid-one-region")
        self.value_head = nn.Linear(256, 1)
        if architecture == "flat" or self.is_hybrid:
            destinations = self.cells if architecture == "flat" else self.region_count
            self.joint = nn.Linear(256, 1 + self.towers * destinations)
        else:
            self.tower_head = nn.Linear(256, types)
            if architecture == "autoregressive-shared":
                width = 32
                self.cell_key = nn.Linear(env.observation_space["grid"].shape[-1] + 2, width)
                self.cell_query = nn.Linear(256, width)
                self.tower_embedding = nn.Embedding(self.towers, width)
                y, x = torch.meshgrid(
                    torch.linspace(-1, 1, self.height), torch.linspace(-1, 1, self.width), indexing="ij"
                )
                self.register_buffer("cell_coordinates", torch.stack((x, y), dim=-1), persistent=False)
            else:
                cell_outputs = self.cells * (self.towers if architecture == "autoregressive" else 1)
                self.cell_head = nn.Linear(256, cell_outputs)

        regions = torch.from_numpy(region_grid(self.height, self.width).ravel())
        if self.region_count == 1:
            regions.zero_()
        self.register_buffer("regions", regions, persistent=False)

    def actor_parameter_count(self):
        return sum(p.numel() for name, p in self.named_parameters()
                   if name.startswith(("joint.", "tower_head.", "cell_", "tower_embedding.")))

    def _cell_logits(self, features, obs):
        if self.architecture != "autoregressive-shared":
            return self.cell_head(features)
        grid = obs["grid"]
        coords = self.cell_coordinates.expand(grid.shape[0], -1, -1, -1)
        keys = self.cell_key(torch.cat((grid, coords), dim=-1)).flatten(1, 2)
        queries = self.cell_query(features).unsqueeze(1) + self.tower_embedding.weight
        return queries @ keys.transpose(1, 2) / queries.shape[-1] ** 0.5

    def get_value(self, obs):
        return self.value_head(self._features(obs)).squeeze(-1)

    def decision(self, obs, action=None):
        """Sample a latent [type, destination] or rescore one from a rollout."""
        features = self._features(obs)
        value = self.value_head(features).squeeze(-1)
        legal = obs["action_mask"][:, 1:].flatten(2).bool()
        batch = legal.shape[0]
        wait = torch.ones((batch, 1), dtype=torch.bool, device=legal.device)

        if self.architecture == "flat" or self.is_hybrid:
            if self.is_hybrid:
                legal = torch.stack([
                    (legal & (self.regions == region)).any(-1) for region in range(self.region_count)
                ], dim=-1)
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

        tower_logits = self.tower_head(features)
        tower_mask = torch.cat((wait, legal.any(-1)), 1)
        cell_logits = self._cell_logits(features, obs)
        if self.architecture == "independent" and not self.range_mask:
            # In this environment, all affordable towers share the same vacant cells.
            legal_cells = legal.any(1)
            cell_dist = self._cell_distribution(cell_logits, legal_cells)
            tower_dist = masked_categorical(tower_logits, tower_mask)
            tower = tower_dist.sample() if action is None else action[:, 0]
            cell_entropy = (1 - tower_dist.probs[:, 0]) * cell_dist.entropy()
        else:
            if self.architecture == "independent":
                # Condition the product distribution on valid purchases plus WAIT.
                # WAIT has no location. Normalize against the original vacant cells
                # before measuring how much probability survives for each tower.
                grid = obs["grid"]
                vacant = (grid[..., 0] == 0) & ~grid[..., 1:5].bool().any(-1)
                base = self._cell_distribution(cell_logits, vacant.flatten(1))
                base_logits = base.logits.unsqueeze(1).expand_as(legal)
                safe_logits = torch.where(legal.any(-1, keepdim=True), base_logits, 0.0)
                mass = safe_logits.masked_fill(~self._cell_mask(legal), -torch.inf).logsumexp(-1)
                tower_logits = torch.cat((tower_logits[:, :1], tower_logits[:, 1:] + mass), 1)
                # Build fallback distributions directly from finite raw logits.
                cell_logits = cell_logits.unsqueeze(1).expand_as(legal)
            else:
                cell_logits = cell_logits.reshape_as(legal)
            tower_dist = masked_categorical(tower_logits, tower_mask)
            tower = tower_dist.sample() if action is None else action[:, 0]
            all_cells = self._cell_distribution(cell_logits, legal)
            rows = torch.arange(batch, device=legal.device)
            cell_dist = Categorical(logits=all_cells.logits[rows, (tower - 1).clamp_min(0)])
            cell_entropy = (tower_dist.probs[:, 1:] * all_cells.entropy()).sum(1)

        if action is None:
            destination = torch.where(tower == 0, 0, cell_dist.sample())
            action = torch.stack((tower, destination), dim=-1)
        else:
            destination = action[:, 1]
        cell_log_prob = cell_dist.log_prob(destination)
        log_prob = tower_dist.log_prob(tower) + torch.where(tower == 0, 0.0, cell_log_prob)
        return action, log_prob, tower_dist.entropy() + cell_entropy, value

    @staticmethod
    def _cell_mask(legal):
        # A dummy cell makes unused conditionals finite when no purchase is possible.
        mask = legal.clone()
        mask[..., 0] |= ~legal.any(-1)
        return mask

    @staticmethod
    def _cell_distribution(logits, legal):
        return masked_categorical(logits, ResearchPolicy._cell_mask(legal))

    def decode(self, action, obs, info, placement):
        tower, destination = map(int, action)
        if tower == 0:
            return WAIT
        if self.is_hybrid:
            region = None if self.region_count == 1 else destination
            return placement.choose(obs, info, tower=tower, region=region)
        y, x = divmod(destination, self.width)
        return tower, y, x
