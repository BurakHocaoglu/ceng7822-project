import torch

from skillcomp.envs.make_env import EnvConfig, make_vec_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.nets.heads import ActorCritic
from skillcomp.rl.ppo import PPO, PPOConfig
from skillcomp.skills.diayn import DIAYN, DIAYNConfig


def test_diayn_shapes_and_reward_bounds():
    envs = make_vec_env(EnvConfig("MiniGrid-Empty-8x8-v0", max_steps=10), 4, (0, 100), 0, SharedCounter(), True)
    shape = envs.single_observation_space.shape
    d = DIAYN(shape, DIAYNConfig(n_skills=4, grad_steps=2))
    ppo = PPO(envs, ActorCritic(shape, 7, 4), PPOConfig(num_envs=4, n_steps=16), skill_sampler=d.sample_skill)
    b = ppo.collect()
    stats = d.update(b)
    r = d.reward_fn(b)
    assert r.shape == (16, 4)
    assert (r <= torch.log(torch.tensor(4.0)) + 1e-5).all() and (r >= -10).all()
    assert "disc_acc" in stats
    hist = [b["obs"][t] for t in range(3)]
    assert d.skill_done(hist, b["skills"][2]).shape == (4,)
