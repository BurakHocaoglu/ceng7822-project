"""Hand-written DoorKey skills: the sanity check behind the prerequisite analysis."""
from skillcomp.envs.make_env import EnvConfig, make_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.hl.skill_runner import ScriptedDoorKeySkills

CONF = EnvConfig("MiniGrid-DoorKey-8x8-v0", max_steps=10_000, actions=[0, 1, 2, 3, 5])


def test_scripted_chain_solves_doorkey_and_order_matters():
    env = make_env(CONF, 100000, 100100, 0, SharedCounter(), reward_free=False)
    sk = ScriptedDoorKeySkills(k_max=60)
    for layout in range(100000, 100010):
        obs, info = env.reset(seed=layout)
        r = sk.run(env, obs, info, 1)            # open_door without the key fails
        assert not r.success and not r.info["ep_door_opened"]
        obs, info = env.reset(seed=layout)
        for z in (0, 1, 2):                      # get_key -> open_door -> go_goal
            r = sk.run(env, obs, info, z)
            assert r.success, (layout, z)
            obs, info = r.obs, r.info
        assert r.goal and r.done
