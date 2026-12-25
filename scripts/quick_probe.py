"""Fast in-process probe: train a skill learner for a few iterations and print
per-skill mean end positions. Usage:
    python scripts/quick_probe.py diayn MiniGrid-FourRooms-v0 50 150 ent=0.001 acts=012 disc=position
    python scripts/quick_probe.py metra MiniGrid-FourRooms-v0 50 150 ent=0.001 lr=1e-4
"""
import sys, torch, numpy as np
from skillcomp.envs.make_env import EnvConfig, make_vec_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.nets.heads import ActorCritic
from skillcomp.rl.ppo import PPO, PPOConfig
from skillcomp.skills.diayn import DIAYN, DIAYNConfig
from skillcomp.skills.metra import METRA, METRAConfig
algo, env_id, T, iters = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
kw = dict(a.split("=") for a in sys.argv[5:])
torch.manual_seed(0)
acts=[int(c) for c in kw["acts"]] if "acts" in kw else None   # e.g. acts=012
start=tuple(int(c) for c in kw["start"].split(",")) if "start" in kw else None   # e.g. start=4,4
envs=make_vec_env(EnvConfig(env_id,max_steps=T,actions=acts,kwargs={"agent_pos":start} if start else {}),16,(0,10000),0,SharedCounter(),True)
shape=envs.single_observation_space.shape
if algo=="diayn": L=DIAYN(shape,DIAYNConfig(n_skills=4,buffer_size=int(kw.get("buf",10000)),disc_input=kw.get("disc","position")))
else: L=METRA(shape,METRAConfig(n_skills=4,lr=float(kw.get("lr",1e-4))))
a=ActorCritic(shape,envs.single_action_space.n,4)
ppo=PPO(envs,a,PPOConfig(ent_coef=float(kw.get("ent",0.01)),normalize_rewards=True,lr=float(kw.get("plr",2.5e-4))),skill_sampler=L.sample_skill)
for it in range(1,iters+1):
    b=ppo.collect()
    if L.reward_before_update: r=L.reward_fn(b); ls=L.update(b)
    else: ls=L.update(b); r=L.reward_fn(b)
    ps=ppo.update(b,r)
    if it%10==0:
        # mean final x,y per skill
        fp=b["next_pos"][b["dones"].bool()]; fz=b["skills"][b["dones"].bool()]
        ends=" ".join(f"z{z}:({fp[fz==z].float().mean(0)[0]:.1f},{fp[fz==z].float().mean(0)[1]:.1f})" for z in range(4))
        print(it, f"r={r.mean():.3g}", {k:round(v,4) for k,v in ls.items()}, f"ent={ps['entropy']:.3f} clip={ps['clipfrac']:.3f}", ends, flush=True)
