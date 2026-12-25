"""METRA's phi should respect ||phi(s) - phi(s')|| <= 1 on adjacent states and
spread along skill directions. Short run on Empty-8x8 with random actions."""
import torch

from skillcomp.envs.make_env import EnvConfig, make_vec_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.nets.heads import ActorCritic
from skillcomp.rl.ppo import PPO, PPOConfig
from skillcomp.skills.metra import METRA, METRAConfig


def test_metra_phi_constraint_holds():
    torch.manual_seed(0)
    envs = make_vec_env(EnvConfig("MiniGrid-Empty-8x8-v0", max_steps=30), 8, (0, 100), 0, SharedCounter(), True)
    shape = envs.single_observation_space.shape
    m = METRA(shape, METRAConfig(n_skills=2, grad_steps=50, lr=1e-3))
    agent = ActorCritic(shape, 7, 2)
    ppo = PPO(envs, agent, PPOConfig(num_envs=8, n_steps=64), skill_sampler=m.sample_skill)
    for _ in range(8):
        stats = m.update(ppo.collect())
    s, z, s2 = m.buffer.sample(2048)
    with torch.no_grad():
        d2 = ((m.phi(s2) - m.phi(s)) ** 2).sum(-1)
    assert (d2 > 1.05 ** 2).float().mean() < 0.05
    assert stats["phi_obj"] > 0.0  # phi has learned to align moves with skills
