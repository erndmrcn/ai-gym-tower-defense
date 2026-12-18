"""Common PPO rollout and optimization loop for the four research policies."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Optional

import numpy as np
import torch

from ai_gym_td.env import TowerDefenseEnv
from ai_gym_td.research_env import PROTOCOL, TRAIN_MAPS, PlacementHeuristic, make_scenario
from ai_gym_td.research_policy import ResearchPolicy, tensor_observation


@dataclass(frozen=True)
class TrainingConfig:
    architecture: str
    seed: int = 1
    total_steps: int = 50_000
    rollout_steps: int = 256
    max_episode_steps: int = 8_000
    learning_rate: float = 2.5e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    epochs: int = 4
    minibatch: int = 64
    range_mask: bool = False
    spending_cap: Optional[int] = None
    validation_steps: tuple = ()


def advantages_for_rollout(rewards, values, next_values, boundaries, gamma, gae_lambda):
    """Use terminal-observation bootstrap at time limits, without crossing resets."""
    advantages = torch.empty_like(rewards)
    gae = 0.0
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * next_values[i] - values[i]
        gae = delta + gamma * gae_lambda * (1 - boundaries[i]) * gae
        advantages[i] = gae
    return advantages


def update_policy(policy, optimizer, batch, config):
    obs, actions, old_log_prob, advantages, returns = batch
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    for _ in range(config.epochs):
        for idx in torch.randperm(len(actions)).split(config.minibatch):
            _, log_prob, entropy, value = policy.decision(
                {key: value[idx] for key, value in obs.items()}, actions[idx]
            )
            ratio = (log_prob - old_log_prob[idx]).exp()
            gain = advantages[idx] * ratio
            clipped = advantages[idx] * ratio.clamp(0.8, 1.2)
            loss = (
                -torch.minimum(gain, clipped).mean()
                + 0.25 * (value - returns[idx]).square().mean()
                - 0.01 * entropy.mean()
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()


@dataclass
class TrainingStream:
    env: TowerDefenseEnv
    placement: PlacementHeuristic
    obs: dict
    info: dict
    seed_rng: np.random.Generator
    episodes: int = 0
    steps: int = 0
    episode_reward: float = 0.0

    def collect(self, policy, count, global_start, config, curve):
        observations, actions, log_probs = [], [], []
        rewards, values, next_values, boundaries = [], [], [], []
        with torch.no_grad():
            for step in range(count):
                tensor_obs = tensor_observation(self.obs, "cpu")
                action, log_prob, _, value = policy.decision(tensor_obs)
                env_action = policy.decode(action[0], self.obs, self.info, self.placement)
                self.obs, reward, terminated, truncated, self.info = self.env.step(env_action)
                self.steps += 1
                self.episode_reward += reward
                done = terminated or truncated
                observations.append(tensor_obs)
                actions.append(action)
                log_probs.append(log_prob)
                rewards.append(reward)
                values.append(value)
                if terminated:
                    next_value = torch.zeros_like(value)
                elif done or step == count - 1:
                    next_value = policy.get_value(tensor_observation(self.obs, "cpu"))
                else:
                    next_value = None  # Reuse the following decision's critic output.
                next_values.append(next_value)
                boundaries.append(float(done))
                if done:
                    curve.append({
                        "step": global_start + step + 1, "reward": self.episode_reward,
                        "map": self.env.cfg.map_name, "map_step": self.steps,
                    })
                    self.episodes += 1
                    self.episode_reward = 0.0
                    seed = int(self.seed_rng.integers(2**32))
                    self.obs, self.info = self.env.reset(seed=seed)
        advantages = advantages_for_rollout(
            torch.tensor(rewards), torch.cat(values),
            torch.cat([values[i + 1] if v is None else v for i, v in enumerate(next_values)]),
            torch.tensor(boundaries), config.gamma, config.gae_lambda,
        )
        obs = {key: torch.cat([entry[key] for entry in observations]) for key in observations[0]}
        return obs, torch.cat(actions), torch.cat(log_probs), advantages, advantages + torch.cat(values)


def train_research(config, on_rollout=None, on_checkpoint=None):
    """Train for exactly total_steps engine decisions and return a checkpoint payload."""
    if min(config.total_steps, config.rollout_steps, config.max_episode_steps,
           config.epochs, config.minibatch) < 1:
        raise ValueError("Step budgets, epochs and minibatch size must be positive")
    steps_requested = tuple(config.validation_steps)
    if steps_requested != tuple(sorted(set(steps_requested))) or any(
        step < 0 or step > config.total_steps
        or (step != config.total_steps and step % config.rollout_steps)
        for step in steps_requested
    ):
        raise ValueError("Validation steps must be ordered, unique rollout boundaries or the final step")
    if steps_requested and on_checkpoint is None:
        raise ValueError("Validation steps require a checkpoint callback")
    started = perf_counter()
    validation_seconds = 0.0
    torch.manual_seed(config.seed)
    with ExitStack() as stack:
        envs = [
            make_scenario(name, config.max_episode_steps,
                          range_mask=config.range_mask, spending_cap=config.spending_cap)
            for name in TRAIN_MAPS
        ]
        for env in envs:
            stack.callback(env.close)
        streams = []
        for i, env in enumerate(envs):
            seed_rng = np.random.default_rng(np.random.SeedSequence([config.seed, i]))
            obs, info = env.reset(seed=int(seed_rng.integers(2**32)))
            streams.append(TrainingStream(env, PlacementHeuristic(env), obs, info, seed_rng))
        policy = ResearchPolicy(envs[0], config.architecture)
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
        steps = 0
        curve = []
        validation_curve = []

        def payload():
            return {
                "format": 1, "config": asdict(config), "train_maps": list(TRAIN_MAPS),
                "map_steps": {stream.env.cfg.map_name: stream.steps for stream in streams},
                "protocol": PROTOCOL, "steps": steps, "weights": policy.state_dict(),
                "actor_parameters": policy.actor_parameter_count(),
            }

        def validate():
            nonlocal validation_seconds
            begin = perf_counter()
            with torch.random.fork_rng(devices=[]):
                validation_curve.append(on_checkpoint(steps, payload()))
            validation_seconds += perf_counter() - begin

        if 0 in steps_requested:
            validate()

        while steps < config.total_steps:
            end = min(steps + config.rollout_steps, config.total_steps)
            batches = []
            for i, stream in enumerate(streams):
                target = (end + len(streams) - 1 - i) // len(streams)
                count = target - stream.steps
                if count:
                    batches.append(stream.collect(policy, count, steps, config, curve))
                    steps += count
            obs = {key: torch.cat([batch[0][key] for batch in batches]) for key in batches[0][0]}
            tensors = tuple(torch.cat(items) for items in zip(*(batch[1:] for batch in batches)))
            update_policy(policy, optimizer, (obs, *tensors), config)
            if on_rollout is not None:
                on_rollout(steps, curve[-1] if curve else None)
            if steps in steps_requested:
                validate()

    auc = None
    if len(curve) >= 2:
        auc = sum(
            (right["step"] - left["step"]) * (left["reward"] + right["reward"]) / 2
            for left, right in zip(curve, curve[1:])
        )
    return {
        **payload(),
        "learning_curve": curve,
        "learning_curve_auc": auc,
        "validation_curve": validation_curve,
        "training_wall_seconds": perf_counter() - started - validation_seconds,
        "validation_wall_seconds": validation_seconds,
    }
