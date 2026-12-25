"""Observation and bookkeeping wrappers for MiniGrid skill discovery.

Order used by make_env (inner to outer):
    SeedRange -> RewardFree (pretraining only) -> OneHotFullObs -> AgentState -> StepCounter
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX, STATE_TO_IDX
from minigrid.core.world_object import Door, Goal, Key

N_OBJ = len(OBJECT_TO_IDX)      # 11
N_COLOR = len(COLOR_TO_IDX)     # 6
N_STATE = len(STATE_TO_IDX)     # 3
N_DIR = 4
N_CHANNELS = N_OBJ + N_COLOR + N_STATE + N_DIR  # 24


class SeedRange(gym.Wrapper):
    """Every reset draws its layout seed from [lo, hi).

    This is what enforces the train/eval split: training envs only ever see
    layouts from the training range, evaluation envs only from the eval range.
    `rng_seed` makes the sequence of drawn layout seeds reproducible per run.
    """

    def __init__(self, env: gym.Env, lo: int, hi: int, rng_seed: int = 0):
        super().__init__(env)
        assert hi > lo
        self.lo, self.hi = lo, hi
        self._rng = np.random.default_rng(rng_seed)
        self.last_layout_seed: int | None = None

    def reset(self, *, seed=None, options=None):
        # An explicit seed is only honoured if it lies inside the allowed range.
        if seed is None or not (self.lo <= seed < self.hi):
            seed = int(self._rng.integers(self.lo, self.hi))
        self.last_layout_seed = seed
        return self.env.reset(seed=seed, options=options)


class RewardFree(gym.Wrapper):
    """Pretraining wrapper: removes goal tiles and all extrinsic signal.

    Without this, reaching the green square ends skill episodes early and leaks
    the downstream task into pretraining. Episodes end only by truncation.
    """

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        grid = self.unwrapped.grid
        for i, obj in enumerate(grid.grid):
            if isinstance(obj, Goal):
                grid.grid[i] = None
        # Re-render the observation now that the goal is gone.
        obs = self.unwrapped.gen_obs()
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        info["env_terminated"] = terminated
        return obs, 0.0, False, truncated, info


class OneHotFullObs(gym.ObservationWrapper):
    """Fully observed grid, one-hot encoded, channels first: (24, W, H).

    Channels: object type (11), colour (6), door state (3), agent direction (4).
    The agent is NOT written into the object channels; its cell keeps whatever
    lies underneath (usually empty, or an open door) and the direction plane
    marks where it stands and which way it faces.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        w, h = self.unwrapped.width, self.unwrapped.height
        self.observation_space = spaces.Box(0.0, 1.0, (N_CHANNELS, w, h), np.float32)
        self._eye_obj = np.eye(N_OBJ, dtype=np.float32)
        self._eye_col = np.eye(N_COLOR, dtype=np.float32)
        self._eye_st = np.eye(N_STATE, dtype=np.float32)

    def observation(self, obs):
        env = self.unwrapped
        enc = env.grid.encode()  # (W, H, 3) uint8: object, colour, state
        obj = self._eye_obj[enc[..., 0]]
        col = self._eye_col[enc[..., 1]]
        # The state channel is only a door state for doors; zero it elsewhere.
        st = self._eye_st[np.clip(enc[..., 2], 0, N_STATE - 1)]
        st = st * (enc[..., 0] == OBJECT_TO_IDX["door"])[..., None]
        dirp = np.zeros(enc.shape[:2] + (N_DIR,), dtype=np.float32)
        x, y = env.agent_pos
        dirp[x, y, env.agent_dir] = 1.0
        out = np.concatenate([obj, col, st, dirp], axis=-1)  # (W, H, C)
        return np.ascontiguousarray(out.transpose(2, 0, 1))


class AgentState(gym.Wrapper):
    """Adds agent position, direction and object events to info at every step.

    info["agent_pos"], info["agent_dir"]: where the agent is now.
    info["carrying_key"]: the agent holds a key now.
    info["ep_key_picked"], info["ep_door_opened"]: has the agent picked up a key /
        has any door that started closed or locked been opened, at any point in
        this episode (sticky flags; read them from final_info at episode end).
    Diagnostics, evaluation and can-follow read these; networks never see them.
    """

    def _add(self, info):
        env = self.unwrapped
        info["agent_pos"] = np.array(env.agent_pos, dtype=np.int64)
        info["agent_dir"] = int(env.agent_dir)
        carrying = isinstance(env.carrying, Key)
        self._key_picked |= carrying
        self._door_opened |= any(d.is_open for d in self._doors)
        info["carrying_key"] = carrying
        info["ep_key_picked"] = self._key_picked
        info["ep_door_opened"] = self._door_opened
        return info

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        grid = self.unwrapped.grid.grid
        self._doors = [o for o in grid if isinstance(o, Door) and not o.is_open]
        self._key_picked, self._door_opened = False, False
        return obs, self._add(info)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r, term, trunc, self._add(info)


class ActionSubset(gym.ActionWrapper):
    """Expose only a subset of MiniGrid's 7 actions, e.g. [0, 1, 2] = left, right, forward.

    With all 7 actions, 5 do nothing in navigation envs, so a random policy moves
    forward only ~14% of the time and skill learners see almost no state change.
    `action_map[i]` is the MiniGrid action that agent action i stands for.
    """

    def __init__(self, env: gym.Env, actions: list[int]):
        super().__init__(env)
        self.action_map = list(actions)
        self.action_space = spaces.Discrete(len(self.action_map))

    def action(self, act):
        return self.action_map[int(act)]


class SharedCounter:
    """A mutable integer shared by every env of a SyncVectorEnv (same process)."""

    def __init__(self, value: int = 0):
        self.value = value


class StepCounter(gym.Wrapper):
    """Counts every environment step into a SharedCounter.

    One counter object is passed through every phase of an experiment
    (pretraining, high-level training), so logged steps are total samples.
    """

    def __init__(self, env: gym.Env, counter: SharedCounter):
        super().__init__(env)
        self.counter = counter

    def step(self, action):
        self.counter.value += 1
        out = self.env.step(action)
        out[4]["global_env_steps"] = self.counter.value
        return out
