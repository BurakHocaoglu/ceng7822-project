import numpy as np
import torch
from scipy.spatial.distance import jensenshannon

from skillcomp.envs.make_env import EnvConfig, make_vec_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.eval.diagnostics import (
    SkillHistograms,
    collect_histograms,
    drop_direction,
    effective_count,
    js_divergence,
    pairwise_js,
    pairwise_null,
    permutation_null,
    summarize,
    threshold_curve,
)
from skillcomp.nets.heads import ActorCritic


def test_js_bounds_symmetry_and_scipy_agreement():
    rng = np.random.default_rng(0)
    p, q = rng.integers(0, 20, 50), rng.integers(0, 20, 50)
    assert js_divergence(p, p) == 0.0
    assert js_divergence([1, 0, 0], [0, 0, 5]) == 1.0            # disjoint supports
    assert abs(js_divergence(p, q) - js_divergence(q, p)) < 1e-12
    assert abs(js_divergence(p, q) - jensenshannon(p, q, base=2) ** 2) < 1e-10
    assert abs(js_divergence(p, 3 * p)) < 1e-12                  # counts are normalized


def test_effective_count_on_block_structure():
    # Skills {0,1} and {2,3} nearly identical within, disjoint across.
    h = np.array([[10, 0, 0, 0], [9, 1, 0, 0], [0, 0, 10, 0], [0, 0, 9, 1]])
    D = pairwise_js(h)
    assert np.allclose(D, D.T) and np.all(np.diag(D) == 0)
    assert effective_count(D, 0.1) == 2
    assert effective_count(D, 1e-6) == 4
    assert effective_count(D, 1.0) == 1
    curve = threshold_curve(D, np.linspace(0, 1, 21))
    assert curve[0] == 4 and curve[-1] == 1 and np.all(np.diff(curve) <= 0)


def _episodes(rng, probs, n):
    """(n, K) one-hot per-episode counts drawn from probs (a terminal-like level)."""
    return np.eye(len(probs), dtype=np.int64)[rng.choice(len(probs), n, p=probs)]


def test_permutation_null_removes_finite_sample_bias():
    """Two skills with the SAME distribution over a large support look distinct to
    plug-in JSD at small sample sizes; the null correction brings them back to ~0,
    while genuinely different skills stay far apart."""
    rng = np.random.default_rng(0)
    K, n = 200, 100
    u = np.full(K, 1 / K)
    left = np.r_[np.full(K // 2, 2 / K), np.zeros(K // 2)]
    ep = np.stack([_episodes(rng, u, n), _episodes(rng, u, n), _episodes(rng, left, n)])
    D = pairwise_js(ep.sum(1))
    null_mean, null_q95 = pairwise_null(ep, n_perm=30)
    assert D[0, 1] > 0.3                         # same policy, yet "distinct" when uncorrected
    assert D[0, 1] <= null_q95[0, 1]              # ... and indistinguishable from the null
    assert abs(D[0, 1] - null_mean[0, 1]) < 0.1
    assert D[0, 2] - null_mean[0, 2] > 0.1        # different policies survive the correction
    assert D[0, 2] > null_q95[0, 2]
    null = permutation_null(ep[0], ep[1], 10, rng=1)
    assert null.shape == (10,) and np.all(null >= 0)


def test_summary_effective_counts_use_corrected_matrix():
    rng = np.random.default_rng(0)
    u = np.full(100, 0.01)
    ep = np.stack([_episodes(rng, u, 60) for _ in range(3)])     # three identical skills
    acts = np.ones((3, 60, 3), dtype=np.int64)
    h = SkillHistograms(terminal=ep.reshape(3, 60, 5, 5, 4), visitation=ep.reshape(3, 60, 5, 5, 4), actions=acts)
    s = summarize(h, 0.1, [0.0, 0.5], n_perm=20)
    t = s["levels"]["terminal"]
    assert t["effective_count_raw"] == 3        # bias alone puts them > 0.1 bits apart
    assert t["effective_count"] == 1            # corrected: one skill
    assert s["levels"]["actions"]["curve"] == [1, 1]   # identical skills merge even at 0
    assert len(t["corrected"]) == 3 and not any(t["significant"][0][1:])


def test_collect_histograms_counts_are_exact(tmp_path):
    torch.manual_seed(0)
    T, E, N, eps = 7, 3, 2, 5
    envs = make_vec_env(EnvConfig("MiniGrid-Empty-8x8-v0", max_steps=T, actions=[0, 1, 2]), E, (0, 100), 0,
                        SharedCounter(), True)
    agent = ActorCritic(envs.single_observation_space.shape, 3, N)
    h = collect_histograms(agent, envs, N, eps)
    assert h.terminal.shape == (N, eps, 8, 8, 4) and h.actions.shape == (N, eps, 3)
    for z in range(N):
        assert h.terminal[z].sum() == eps
        assert h.visitation[z].sum() == eps * T
        assert h.actions[z].sum() == eps * T
    assert h.episodes == eps and h.hist("terminal").shape == (N, 8 * 8 * 4)
    assert np.all(h.terminal.sum(axis=(2, 3, 4)) == 1)          # one terminal state per episode
    # agents never stand in the outer wall
    v = drop_direction(h.visitation.sum(1))
    assert v[:, 0, :].sum() == 0 and v[:, :, 0].sum() == 0
    h.save(tmp_path / "h.npz")
    h2 = SkillHistograms.load(tmp_path / "h.npz")
    assert h2.episodes == eps and np.array_equal(h2.visitation, h.visitation)


def test_identical_policies_have_low_divergence_distinct_ones_high():
    """Two skills that act identically should land near the noise floor; a skill
    that always turns left should be far from one that always moves forward."""
    E, T = 8, 10
    envs = make_vec_env(EnvConfig("MiniGrid-Empty-8x8-v0", max_steps=T, actions=[0, 1, 2]), E, (0, 100), 0,
                        SharedCounter(), True)
    agent = ActorCritic(envs.single_observation_space.shape, 3, 3)
    # Hand-set the policy head so it ignores the grid: hidden units 0..2 carry the
    # skill one-hot; skills 0 and 1 -> forward (action 2), skill 2 -> left (action 0).
    l1, l2, l3 = [m for m in agent.pi if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for m in (l1, l2, l3):
            m.weight.zero_(); m.bias.zero_()
        l1.weight[:3, -3:] = torch.eye(3)
        l2.weight[:3, :3] = torch.eye(3)
        l3.weight[2, 0] = l3.weight[2, 1] = 50.0
        l3.weight[0, 2] = 50.0
    h = collect_histograms(agent, envs, 3, 8)
    Da = pairwise_js(h.hist("actions"))
    assert Da[0, 1] < 0.01 and Da[0, 2] > 0.9
