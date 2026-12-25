import numpy as np
import torch
from minigrid.core.constants import OBJECT_TO_IDX

from skillcomp.envs.make_env import EnvConfig, make_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.hl.option_env import SkillOptionEnv, mask_goal
from skillcomp.hl.termination import TerminationRule
from skillcomp.nets.heads import ActorCritic

CONF = EnvConfig("MiniGrid-FourRooms-v0", max_steps=40, actions=[0, 1, 2])


def test_mask_goal_turns_goal_into_empty():
    env = make_env(CONF, 0, 100, 0, SharedCounter(), reward_free=False)
    obs, _ = env.reset()
    assert obs[OBJECT_TO_IDX["goal"]].sum() == 1
    m = mask_goal(obs)
    assert m[OBJECT_TO_IDX["goal"]].sum() == 0
    blank = make_env(CONF, 0, 100, 0, SharedCounter(), reward_free=True)
    obs_rf, _ = blank.reset(seed=env.get_wrapper_attr("last_layout_seed"))
    np.testing.assert_array_equal(m[:-4], obs_rf[:-4])  # same grid as the reward-free env


def test_option_env_counts_every_primitive_step():
    c = SharedCounter()
    agent = ActorCritic((24, 19, 19), 3, 4)
    env = SkillOptionEnv(make_env(CONF, 0, 100, 0, c, reward_free=False), agent, None,
                         TerminationRule("fixed", k=7, k_max=50))
    env.reset()
    total, done = 0, False
    while not done:
        _, _, te, tr, info = env.step(1)
        total += info["tau"]
        done = te or tr
        assert info["tau"] == 7 or done
    assert total == c.value and total <= 40
