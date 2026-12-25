"""Load a frozen skill checkpoint written by scripts/pretrain.py."""
from __future__ import annotations

import torch

from skillcomp.nets.heads import ActorCritic
from skillcomp.skills.diayn import DIAYN, DIAYNConfig
from skillcomp.skills.metra import METRA, METRAConfig
from skillcomp.skills.random_skills import RandomSkills


def load_skills(path: str, device="cpu"):
    """Returns (agent, learner, ckpt). Both networks are frozen (eval, no grad)."""
    ck = torch.load(path, weights_only=False, map_location=device)
    if not ck.get("n_skills"):
        raise ValueError(f"{path} is not a skill checkpoint (n_skills missing or 0)")
    agent = ActorCritic(ck["obs_shape"], ck["n_actions"], ck["n_skills"]).to(device)
    agent.load_state_dict(ck["agent"])
    agent.eval().requires_grad_(False)
    sd, algo = ck["learner"], ck["algo"]
    if algo == "diayn":
        learner = DIAYN(ck["obs_shape"], DIAYNConfig(**sd["cfg"]), device)
        learner.load_state_dict(sd)
        learner.disc.eval().requires_grad_(False)
    elif algo == "metra":
        learner = METRA(ck["obs_shape"], METRAConfig(**sd["cfg"]), device)
        learner.load_state_dict(sd)
        learner.phi.eval().requires_grad_(False)
    elif algo == "random":
        learner = RandomSkills(ck["n_skills"])
    else:
        raise ValueError(algo)
    return agent, learner, ck
