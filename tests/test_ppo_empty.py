"""Slow (~1-2 min on CPU): flat PPO must solve Empty-8x8. Run with -m slow."""
import numpy as np
import pytest
import torch

from skillcomp.envs.make_env import EnvConfig, make_vec_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.nets.heads import ActorCritic
from skillcomp.rl.ppo import PPO, PPOConfig


@pytest.mark.slow
def test_ppo_solves_empty8():
    torch.manual_seed(0)
    cfg = PPOConfig()
    envs = make_vec_env(EnvConfig("MiniGrid-Empty-8x8-v0"), cfg.num_envs, (0, 10000), 0, SharedCounter(), False)
    agent = ActorCritic(envs.single_observation_space.shape, 7, 0)
    ppo = PPO(envs, agent, cfg, total_iters=60)
    rets = []
    for _ in range(60):  # ~250k steps
        b = ppo.collect()
        ppo.update(b, b["ext_rewards"])
        rets = [r for r, _ in ppo.pop_episode_stats()] or rets
    assert np.mean(np.array(rets) > 0) > 0.9
