"""Build single and vectorized MiniGrid envs with the project wrapper stack."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401  (registers MiniGrid envs)

from skillcomp.envs.wrappers import (
    ActionSubset,
    AgentState,
    OneHotFullObs,
    RewardFree,
    SeedRange,
    SharedCounter,
    StepCounter,
)


@dataclass
class EnvConfig:
    env_id: str
    max_steps: int | None = None          # episode length (pretraining T or downstream cap)
    kwargs: dict[str, Any] = field(default_factory=dict)
    actions: list[int] | None = None      # MiniGrid action subset; None = all 7


def make_env(
    cfg: EnvConfig,
    seed_lo: int,
    seed_hi: int,
    rng_seed: int,
    counter: SharedCounter,
    reward_free: bool,
) -> gym.Env:
    kwargs = dict(cfg.kwargs)
    for k in ("agent_pos", "goal_pos"):          # YAML gives lists; MiniGrid wants tuples
        if kwargs.get(k) is not None:
            kwargs[k] = tuple(kwargs[k])
    if cfg.max_steps is not None:
        kwargs["max_steps"] = cfg.max_steps
    env = gym.make(cfg.env_id, **kwargs)
    if cfg.actions is not None:
        env = ActionSubset(env, cfg.actions)
    env = SeedRange(env, seed_lo, seed_hi, rng_seed)
    if reward_free:
        env = RewardFree(env)
    env = OneHotFullObs(env)
    env = AgentState(env)
    env = StepCounter(env, counter)
    return env


def make_vec_env(
    cfg: EnvConfig,
    num_envs: int,
    seed_range: tuple[int, int],
    run_seed: int,
    counter: SharedCounter,
    reward_free: bool,
) -> gym.vector.SyncVectorEnv:
    """SyncVectorEnv with SAME_STEP autoreset, so final observations of finished
    episodes arrive in infos["final_obs"] at the step they finish."""
    lo, hi = seed_range

    def thunk(i):
        return lambda: make_env(cfg, lo, hi, run_seed * 1000 + i, counter, reward_free)

    return gym.vector.SyncVectorEnv(
        [thunk(i) for i in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
