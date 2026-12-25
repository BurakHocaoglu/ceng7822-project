import numpy as np
from minigrid.core.world_object import Goal

from skillcomp.envs.make_env import EnvConfig, make_env, make_vec_env
from skillcomp.envs.wrappers import N_CHANNELS, SharedCounter

FOUR = EnvConfig("MiniGrid-FourRooms-v0", max_steps=20)


def test_reward_free_removes_goal_and_never_terminates():
    env = make_env(FOUR, 0, 100, 0, SharedCounter(), reward_free=True)
    for _ in range(5):
        env.reset()
        assert not any(isinstance(o, Goal) for o in env.unwrapped.grid.grid)
        for t in range(20):
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            assert r == 0.0 and not term
        assert trunc  # ends only by truncation at max_steps


def test_onehot_shape_and_agent_plane():
    env = make_env(FOUR, 0, 100, 0, SharedCounter(), reward_free=True)
    obs, info = env.reset()
    assert obs.shape == (N_CHANNELS, 19, 19) and obs.dtype == np.float32
    dir_planes = obs[-4:]
    assert dir_planes.sum() == 1.0
    x, y = info["agent_pos"]
    assert dir_planes[info["agent_dir"], x, y] == 1.0
    # Every cell has exactly one object type.
    assert np.all(obs[:11].sum(0) == 1.0)


def test_seed_range_enforced():
    env = make_env(FOUR, 100000, 101000, 0, SharedCounter(), reward_free=False)
    for s in [None, 5, 100500]:
        env.reset(seed=s)
        lay = env.get_wrapper_attr("last_layout_seed")
        assert 100000 <= lay < 101000
    env.reset(seed=100500)
    assert env.get_wrapper_attr("last_layout_seed") == 100500


def test_step_counter_shared_across_vector_envs():
    c = SharedCounter()
    envs = make_vec_env(FOUR, 4, (0, 100), 0, c, True)
    envs.reset()
    for _ in range(25):  # crosses an episode boundary (max_steps=20)
        envs.step(envs.action_space.sample())
    assert c.value == 100


def test_final_obs_available_on_truncation():
    envs = make_vec_env(EnvConfig("MiniGrid-Empty-8x8-v0", max_steps=3), 2, (0, 100), 0, SharedCounter(), True)
    envs.reset()
    for t in range(3):
        _, _, _, trunc, info = envs.step(envs.action_space.sample())
    assert trunc.all() and info["_final_obs"].all()
    assert info["final_obs"][0].shape == (N_CHANNELS, 8, 8)


def test_key_and_door_event_flags():
    from minigrid.core.world_object import Door, Key
    env = make_env(EnvConfig("MiniGrid-DoorKey-8x8-v0", max_steps=10), 0, 100, 0, SharedCounter(), reward_free=True)
    _, info = env.reset()
    assert not info["ep_key_picked"] and not info["ep_door_opened"]
    u = env.unwrapped
    u.carrying = Key("yellow")
    _, _, _, _, info = env.step(0)
    assert info["carrying_key"] and info["ep_key_picked"]
    u.carrying = None
    door = next(o for o in u.grid.grid if isinstance(o, Door))
    door.is_locked, door.is_open = False, True
    _, _, _, _, info = env.step(0)
    assert info["ep_key_picked"] and info["ep_door_opened"] and not info["carrying_key"]
    _, info = env.reset()
    assert not info["ep_key_picked"] and not info["ep_door_opened"]
