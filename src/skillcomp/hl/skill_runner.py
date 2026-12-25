"""Run one skill to termination on a single env, for relation analyses.

Two kinds of skill sets share one interface:
  LearnedSkills   frozen pi(a|s,z) from a pretrain.py checkpoint + a TerminationRule;
                  success() comes from the skill learner (DIAYN q, METRA progress).
  ScriptedDoorKeySkills
                  hand-written BFS skills for DoorKey: get key, open door, go to goal.
                  They read the true grid, so they are an upper-bound sanity check for
                  the prerequisite analysis, never a baseline for unsupervised methods.

Both return a SkillResult with the task effects observed while the skill ran.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from minigrid.core.actions import Actions
from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.world_object import Door, Goal, Key

from skillcomp.hl.option_env import mask_goal
from skillcomp.hl.termination import TerminationRule

EFFECTS = ("key", "door", "goal")


def effect_state(info: dict, goal_reached: bool) -> dict:
    return {"key": bool(info["ep_key_picked"]), "door": bool(info["ep_door_opened"]), "goal": goal_reached}


@dataclass
class SkillResult:
    obs: np.ndarray          # observation when the skill stopped
    info: dict
    steps: int
    done: bool               # episode ended (goal reached or truncated)
    goal: bool               # goal reached during this skill
    success: bool            # the skill's own notion of success (False if it has none)


class LearnedSkills:
    def __init__(self, agent, learner, rule: TerminationRule, greedy: bool = False, device="cpu"):
        self.agent, self.learner, self.rule, self.greedy = agent, learner, rule, greedy
        self.device = torch.device(device)
        self.n = agent.n_skills
        self.names = [f"z{i}" for i in range(self.n)]
        self.has_success = learner.__class__.__name__ != "RandomSkills"

    def _t(self, obs):
        return torch.as_tensor(mask_goal(obs), device=self.device)[None]

    @torch.no_grad()
    def run(self, env, obs, info, z: int) -> SkillResult:
        zt = torch.tensor([z], device=self.device)
        start = self._t(obs)
        hist = [start]
        t, goal = 0, False
        while True:
            logits = self.agent.pi(self.agent._features(hist[-1], zt))
            a = int(logits.argmax(-1)) if self.greedy else int(torch.distributions.Categorical(logits=logits).sample())
            obs, r, term, trunc, info = env.step(a)
            t += 1
            goal |= bool(term and r > 0)
            if term or trunc:
                break
            hist.append(self._t(obs))
            if self.rule.done(t, hist, zt, self.learner):
                break
        succ = bool(self.learner.success(start, self._t(obs), zt)[0]) if self.has_success else False
        return SkillResult(obs, info, t, bool(term or trunc), goal, succ)


class ScriptedDoorKeySkills:
    """get_key: walk next to the key, face it, pick it up.
    open_door: walk next to the door, face it, toggle (opens only if carrying the key).
    go_goal:  walk onto the goal (impossible while the door is closed).
    With no path to the target a skill takes random moves until k_max, so it
    fails visibly instead of stopping early."""

    names = ["get_key", "open_door", "go_goal"]
    has_success = True

    def __init__(self, k_max: int = 60, seed: int = 0):
        self.n, self.k_max = 3, k_max
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _amap(env):
        try:
            return list(env.get_wrapper_attr("action_map"))
        except AttributeError:
            return list(range(7))

    @staticmethod
    def _passable(cell):
        return cell is None or isinstance(cell, Goal) or (isinstance(cell, Door) and cell.is_open)

    def _plan(self, u, target_cell, onto: bool):
        """BFS over (x, y, dir) with left/right/forward. Goal states: facing target_cell
        from an adjacent cell (onto=False) or standing on it (onto=True)."""
        start = (*u.agent_pos, u.agent_dir)
        tx, ty = target_cell

        def is_goal(s):
            x, y, d = s
            if onto:
                return (x, y) == (tx, ty)
            dx, dy = DIR_TO_VEC[d]
            return (x + dx, y + dy) == (tx, ty)

        prev = {start: None}
        q = deque([start])
        while q:
            s = q.popleft()
            if is_goal(s):
                path = []
                while prev[s] is not None:
                    s, a = prev[s]
                    path.append(a)
                return path[::-1]
            x, y, d = s
            dx, dy = DIR_TO_VEC[d]
            nxt = [((x, y, (d - 1) % 4), Actions.left), ((x, y, (d + 1) % 4), Actions.right)]
            fx, fy = x + dx, y + dy
            if self._passable(u.grid.get(fx, fy)):
                nxt.append(((fx, fy, d), Actions.forward))
            for ns, a in nxt:
                if ns not in prev:
                    prev[ns] = (s, a)
                    q.append(ns)
        return None

    def _find(self, u, cls):
        for i, o in enumerate(u.grid.grid):
            if isinstance(o, cls):
                return (i % u.width, i // u.width)
        return None

    def _success(self, z, u, goal):
        if z == 0:
            return isinstance(u.carrying, Key)
        if z == 1:
            d = self._find(u, Door)
            return d is not None and u.grid.get(*d).is_open
        return goal

    def run(self, env, obs, info, z: int) -> SkillResult:
        u, amap = env.unwrapped, self._amap(env)
        t, goal, term, trunc = 0, False, False, False
        while t < self.k_max and not self._success(z, u, goal):
            if z == 0:
                tgt, onto, final = (self._find(u, Key), False, Actions.pickup)
            elif z == 1:
                tgt, onto, final = (self._find(u, Door), False, Actions.toggle)
            else:
                tgt, onto, final = (self._find(u, Goal), True, None)
            path = self._plan(u, tgt, onto) if tgt is not None else None
            if path is None:
                acts = [Actions(int(self.rng.choice([0, 1, 2])))]
            else:
                acts = path + ([final] if final is not None else [])
                if not acts:            # already facing it and the final action failed (e.g. door without key)
                    acts = [Actions(int(self.rng.choice([0, 1, 2])))]
            a = acts[0]
            obs, r, term, trunc, info = env.step(amap.index(int(a)) if int(a) in amap else 0)
            t += 1
            goal |= bool(term and r > 0)
            if term or trunc:
                break
        return SkillResult(obs, info, t, bool(term or trunc), goal, self._success(z, u, goal))
