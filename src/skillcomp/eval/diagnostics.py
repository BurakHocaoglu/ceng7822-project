"""Phase B: the three-level skill diversity diagnostic.

For each skill z, over many reward-free rollouts on evaluation layouts, count
    1. terminal states    (x, y, dir) of the last state of each episode
    2. state visitation   (x, y, dir) of every state reached, s_1 .. s_T
    3. action frequency   over every action taken, a_0 .. a_{T-1}
then compare skills pairwise with the Jensen-Shannon divergence (base 2, so in
[0, 1] bits) and count "effective skills" by agglomerative clustering of each
divergence matrix at a fixed threshold.

The supports are discrete and small, so there is no binning or density
estimation: these are exact empirical histograms. They are still finite-sample
estimates of each skill's distribution, so plug-in JSD has a positive bias that
grows with support size and shrinks with the number of episodes. With 200
episodes per skill, two copies of the SAME random policy score ~0.5 bits apart at
the terminal level. `pairwise_null` measures that bias per pair with a
permutation test over episodes; effective counts are computed on the corrected
matrix max(0, JSD - null mean), and the raw numbers are kept alongside.

The start state s_0 is left out of visitation: with a fixed start it is
identical for every skill and only dilutes the divergence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

LEVELS = ("terminal", "visitation", "actions")


@dataclass
class SkillHistograms:
    """Per-episode counts, so that the permutation null can resample episodes.

    terminal / visitation are (N, E, W, H, 4), actions is (N, E, A); E = episodes
    per skill. Each episode contributes 1 terminal count and T visitation and
    action counts. Use `hist(level)` for the summed (N, K) histogram."""

    terminal: np.ndarray
    visitation: np.ndarray
    actions: np.ndarray
    # (N, E, 2) per-episode flags: [picked up a key, opened a door]. None for old files.
    events: np.ndarray | None = None

    @property
    def n_skills(self) -> int:
        return self.actions.shape[0]

    @property
    def episodes(self) -> int:
        return self.actions.shape[1]

    def per_episode(self, level: str) -> np.ndarray:
        """(N, E, K) per-episode counts."""
        x = getattr(self, level)
        return x.reshape(x.shape[:2] + (-1,))

    def hist(self, level: str) -> np.ndarray:
        """(N, K) summed counts."""
        return self.per_episode(level).sum(1, dtype=np.int64)

    def save(self, path) -> None:
        extra = {} if self.events is None else {"events": self.events}
        np.savez_compressed(path, terminal=self.terminal, visitation=self.visitation, actions=self.actions, **extra)

    @classmethod
    def load(cls, path) -> "SkillHistograms":
        d = np.load(path)
        return cls(d["terminal"], d["visitation"], d["actions"], d["events"] if "events" in d else None)

    def event_rates(self) -> dict | None:
        """Per-skill fraction of episodes in which the key was picked up / a door opened."""
        if self.events is None:
            return None
        r = self.events.mean(1)
        return {"key_picked": r[:, 0].tolist(), "door_opened": r[:, 1].tolist()}


@torch.no_grad()
def collect_histograms(agent, envs, n_skills: int, episodes: int, greedy: bool = False) -> SkillHistograms:
    """Roll out every skill for exactly `episodes` complete episodes on `envs`
    (a SAME_STEP-autoreset vector env built by make_vec_env with AgentState).

    Partial episodes still running when a skill reaches its quota are discarded,
    so every counted episode is complete and each skill gets the same number.
    """
    E = envs.num_envs
    W, H = envs.single_observation_space.shape[1:]
    A = envs.single_action_space.n
    term = np.zeros((n_skills, episodes, W, H, 4), dtype=np.uint8)
    visit = np.zeros((n_skills, episodes, W, H, 4), dtype=np.uint16)
    acts = np.zeros((n_skills, episodes, A), dtype=np.uint16)
    events = np.zeros((n_skills, episodes, 2), dtype=np.uint8)
    for z in range(n_skills):
        obs, _ = envs.reset()
        skills = torch.full((E,), z, dtype=torch.long)
        ep_states: list[list[tuple[int, int, int]]] = [[] for _ in range(E)]
        ep_acts: list[list[int]] = [[] for _ in range(E)]
        k = 0  # completed episodes for this skill
        while k < episodes:
            f = agent._features(torch.as_tensor(obs), skills if agent.n_skills else None)
            logits = agent.pi(f)
            a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
            a = a.numpy()
            obs, _, te, tr, info = envs.step(a)
            for i in range(E):
                ep_acts[i].append(int(a[i]))
                if te[i] or tr[i]:
                    # SAME_STEP autoreset: info holds the NEW episode's start; the
                    # state actually reached is in final_info.
                    x, y = info["final_info"]["agent_pos"][i]
                    d = info["final_info"]["agent_dir"][i]
                    ep_states[i].append((int(x), int(y), int(d)))
                    if k < episodes:
                        for (sx, sy, sd) in ep_states[i]:
                            visit[z, k, sx, sy, sd] += 1
                        term[z, k, x, y, d] = 1
                        np.add.at(acts[z, k], ep_acts[i], 1)
                        fi = info["final_info"]
                        events[z, k] = (bool(fi["ep_key_picked"][i]), bool(fi["ep_door_opened"][i]))
                        k += 1
                    ep_states[i], ep_acts[i] = [], []
                else:
                    x, y = info["agent_pos"][i]
                    ep_states[i].append((int(x), int(y), int(info["agent_dir"][i])))
    return SkillHistograms(term, visit, acts, events)


def drop_direction(h: np.ndarray) -> np.ndarray:
    """(..., W, H, 4) -> (..., W, H): marginalize out the agent's heading."""
    return h.sum(-1)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits between two count (or probability) vectors.
    0 for identical distributions, 1 for disjoint supports."""
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("empty histogram")
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(a):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / m[nz])))

    return max(0.0, 0.5 * kl(p) + 0.5 * kl(q))


def pairwise_js(counts: np.ndarray) -> np.ndarray:
    """(N, ...) histograms -> symmetric (N, N) JSD matrix with a zero diagonal."""
    n = counts.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = js_divergence(counts[i], counts[j])
    return D


def permutation_null(ep_i: np.ndarray, ep_j: np.ndarray, n_perm: int = 50, rng=None) -> np.ndarray:
    """JSD between two random equal-size splits of the pooled episodes of skills i and j.

    ep_i, ep_j: (E, K) per-episode counts. Under the null hypothesis that both
    skills have the same distribution, the observed JSD is one draw from this
    distribution, so its mean is the finite-sample bias at exactly this sample size."""
    rng = np.random.default_rng(rng)
    pool = np.concatenate([ep_i, ep_j]).astype(np.int64)
    n = len(ep_i)
    out = np.empty(n_perm)
    for b in range(n_perm):
        idx = rng.permutation(len(pool))
        out[b] = js_divergence(pool[idx[:n]].sum(0), pool[idx[n:]].sum(0))
    return out


def pairwise_null(ep: np.ndarray, n_perm: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(N, E, K) per-episode counts -> (null mean, null 95th percentile), each (N, N)."""
    n = ep.shape[0]
    mean, q95 = np.zeros((n, n)), np.zeros((n, n))
    rng = np.random.default_rng(seed)
    for i in range(n):
        for j in range(i + 1, n):
            null = permutation_null(ep[i], ep[j], n_perm, rng)
            mean[i, j] = mean[j, i] = null.mean()
            q95[i, j] = q95[j, i] = np.quantile(null, 0.95)
    return mean, q95


def cluster_labels(D: np.ndarray, threshold: float, method: str = "average") -> np.ndarray:
    """Agglomerative clustering of a divergence matrix, cut where merge height > threshold.
    Returns integer labels (N,). Average linkage: two groups merge when their mean
    pairwise divergence is <= threshold."""
    n = D.shape[0]
    if n == 1:
        return np.ones(1, dtype=int)
    Z = linkage(squareform(D, checks=False), method=method)
    return fcluster(Z, t=threshold, criterion="distance")


def effective_count(D: np.ndarray, threshold: float, method: str = "average") -> int:
    """Number of distinct skills at this level: clusters at `threshold` bits."""
    return int(len(np.unique(cluster_labels(D, threshold, method))))


def threshold_curve(D: np.ndarray, thresholds, method: str = "average") -> np.ndarray:
    """Effective count at each threshold; non-increasing in the threshold."""
    return np.array([effective_count(D, t, method) for t in thresholds])


def summarize(h: SkillHistograms, threshold: float, thresholds, method: str = "average",
              n_perm: int = 50, seed: int = 0) -> dict:
    """Everything the report needs, per level:
      matrix        raw plug-in JSD (bits)
      null_mean     permutation-null JSD per pair = finite-sample bias at this sample size
      corrected     max(0, matrix - null_mean); clustering and effective counts use this
      significant   matrix > null 95th percentile (pair distinguishable from noise)
    """
    out = {"episodes_per_skill": h.episodes, "n_skills": h.n_skills, "threshold": threshold,
           "method": method, "n_perm": n_perm, "thresholds": list(map(float, thresholds)), "levels": {},
           "events": h.event_rates()}
    n = h.n_skills
    iu = np.triu_indices(n, 1)
    for lvl in LEVELS:
        D = pairwise_js(h.hist(lvl))
        null_mean, null_q95 = pairwise_null(h.per_episode(lvl), n_perm, seed)
        Dc = np.clip(D - null_mean, 0.0, None)
        np.fill_diagonal(Dc, 0.0)
        off = (lambda M: M[iu]) if n > 1 else (lambda M: np.zeros(1))
        out["levels"][lvl] = {
            "matrix": D.tolist(),
            "null_mean": null_mean.tolist(),
            "corrected": Dc.tolist(),
            "significant": (D > null_q95).tolist(),
            "mean_raw": float(off(D).mean()),
            "mean_null": float(off(null_mean).mean()),
            "mean_corrected": float(off(Dc).mean()),
            "frac_pairs_significant": float(off(D > null_q95).mean()) if n > 1 else 0.0,
            "effective_count": effective_count(Dc, threshold, method),
            "effective_count_raw": effective_count(D, threshold, method),
            "curve": threshold_curve(Dc, thresholds, method).tolist(),
            "curve_raw": threshold_curve(D, thresholds, method).tolist(),
        }
    return out
