"""
Correctness checks C1-C7 (Section 9 of the guide) + unit tests.

Run from the project folder:     python -m pytest -q
They use a small SYNTHETIC trace so they finish in seconds and do not need
the real data. (The notebook re-runs C1-C7 on the real traces.)
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calb.cache import PrefixCache
from calb.config import POLICIES, SimConfig
from calb.eda import max_reuse
from calb.policies import CALB, HashRing
from calb.server import Server
from calb.simulator import simulate
from calb.trace import inject_hot_prefix, make_synthetic_trace, most_popular_prefix, validate_trace
from calb.experiments import remap_fraction


@pytest.fixture(scope="module")
def trace():
    return make_synthetic_trace("conversation", seed=7, n=1500, duration_s=600)


# ---------------------------------------------------------------- C1
def test_c1_one_server_all_policies_identical(trace):
    ref = simulate(trace, SimConfig(n_servers=1, policy="RoundRobin")).requests["ttft"].to_numpy()
    for p in POLICIES[1:]:
        got = simulate(trace, SimConfig(n_servers=1, policy=p)).requests["ttft"].to_numpy()
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12, err_msg=p)


# ---------------------------------------------------------------- C2
def test_c2_one_server_infinite_cache_reaches_eda_max(trace):
    res = simulate(trace, SimConfig(n_servers=1, cache_blocks=None, policy="CALB"))
    mr = max_reuse(trace)
    assert res.requests["cached_tokens"].sum() == mr["reusable_tokens"]
    assert math.isclose(res.summary["token_hit_rate"], mr["max_token_hit_rate"], rel_tol=1e-12)


# ---------------------------------------------------------------- C3
@pytest.mark.parametrize("policy", POLICIES)
def test_c3_conservation(trace, policy):
    res = simulate(trace, SimConfig(policy=policy, replay_speed=2.0))
    rq, sv = res.requests, res.servers
    assert len(rq) == len(trace)
    assert rq["req_id"].is_unique
    assert rq["finish"].notna().all(), "every request must finish exactly once"
    assert (rq["cached_tokens"] + rq["new_tokens"] == rq["input_len"]).all()
    assert sv["prefill_tokens"].sum() == rq["input_len"].sum() - rq["cached_tokens"].sum()
    assert sv["requests"].sum() == len(rq)
    assert (rq["ttft"] >= -1e-9).all() and (rq["e2e"] >= rq["ttft"] - 1e-9).all()
    assert (rq["queue_wait"] >= -1e-9).all()


# ---------------------------------------------------------------- C4
def test_c4_zero_cache_calb_equals_least_loaded(trace):
    cfg = SimConfig(cache_blocks=0, replay_speed=2.0)
    ll = simulate(trace, cfg.replace(policy="LeastLoaded")).requests
    ca = simulate(trace, cfg.replace(policy="CALB")).requests
    assert (ll["server"].to_numpy() == ca["server"].to_numpy()).all()
    np.testing.assert_allclose(ll["ttft"], ca["ttft"], atol=1e-12)
    for p in POLICIES:
        assert simulate(trace, cfg.replace(policy=p)).summary["token_hit_rate"] == 0.0


# ---------------------------------------------------------------- C5
class _Ctx:
    record_decisions = False

    def __init__(self, u):
        self.u = u

    def utilisation(self, now):
        return self.u


class _Req:
    def __init__(self, hash_ids, input_len):
        self.hash_ids = hash_ids
        self.input_len = input_len
        self.req_id = 0


def _worked_example_servers():
    blocks = list(range(20))
    servers = [Server(i, 10_000, 640) for i in range(3)]
    for s, cached, wait in zip(servers, (18, 0, 10), (1.50, 0.10, 0.20)):
        s.cache.insert(blocks[:cached])
        s.lane_free_at = wait            # pending = wait * R at now = 0
    return servers, _Req(tuple(blocks), 20 * 512)


@pytest.mark.parametrize("u", [0.0, 0.5, 1.0])
def test_c5_hand_example_calb_picks_s3(u):
    servers, req = _worked_example_servers()
    pol = CALB(SimConfig(n_servers=3))
    assert pol.route(req, servers, 0.0, _Ctx(u)).sid == 2          # S3
    pol_nb = CALB(SimConfig(n_servers=3, use_load_bound=False))
    assert pol_nb.route(req, servers, 0.0, _Ctx(u)).sid == 2
    est = [(s.pending_tokens(0) + max(req.input_len - 512 * s.cache.match(req.hash_ids), 0)) / 10_000
           for s in servers]
    np.testing.assert_allclose(est, [1.6024, 1.1240, 0.7120], atol=1e-4)


# ---------------------------------------------------------------- C6
def test_c6_very_low_load(trace):
    cfg = SimConfig(replay_speed=0.1)
    ll = simulate(trace, cfg.replace(policy="LeastLoaded")).requests
    ca = simulate(trace, cfg.replace(policy="CALB"))
    af = simulate(trace, cfg.replace(policy="Affinity"))
    assert ll["queue_wait"].median() < 1e-3                               # queues ~ 0
    prefill = ll["new_tokens"] / cfg.prefill_rate
    assert np.allclose(ll["ttft"].median(), prefill.median(), rtol=0.05)  # TTFT ~ prefill time
    assert ca.summary["token_hit_rate"] >= af.summary["token_hit_rate"] - 0.02  # CALB reuse >= affinity
    # CALB only waits when that beats an idle server: its mean TTFT is not worse
    assert ca.requests["ttft"].mean() <= ll["ttft"].mean() + 1e-9


# ---------------------------------------------------------------- C7
@pytest.mark.parametrize("policy", POLICIES)
def test_c7_determinism(trace, policy):
    cfg = SimConfig(policy=policy, replay_speed=1.5, seed=3, hot_prefix_mult=3, hot_start_s=100, hot_duration_s=200)
    a = simulate(trace, cfg).requests
    b = simulate(trace, cfg).requests
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- unit tests
def test_cache_prefix_and_lru():
    c = PrefixCache(4)
    c.insert([1, 2, 3])
    assert c.match([1, 2, 3, 4]) == 3
    assert c.match([2, 3]) == 2 and c.match([9, 1]) == 0
    c.insert([7, 8])                     # 5 blocks > 4: LRU = tail of the oldest prompt (3)
    assert 3 not in c and 1 in c and 7 in c
    assert c.match([1, 2, 3]) == 2       # contiguous prefix stops at the evicted block
    z = PrefixCache(0)
    z.insert([1, 2])
    assert z.match([1, 2]) == 0
    inf = PrefixCache(None)
    inf.insert(range(10_000))
    assert len(inf) == 10_000


def test_ring_remaps_about_one_over_n():
    keys = [(i,) for i in range(20_000)]
    r = remap_fraction(keys, n_servers=8, failed=3, vnodes=100, seed=1)
    assert abs(r["ring_remapped"] - r["ring_keys_owned_by_failed"]) < 1e-12
    assert 0.08 < r["ring_remapped"] < 0.17          # ~ 1/8
    assert r["mod_n_remapped"] > 0.8                 # ~ 7/8 for hash mod N


def test_failure_server_gets_no_new_requests(trace):
    for p in POLICIES:
        res = simulate(trace, SimConfig(policy=p, fail_server=3, fail_time_s=300))
        rq = res.requests
        assert not ((rq["t_orig"] >= 300) & (rq["server"] == 3)).any(), p
        assert rq["finish"].notna().all()


def test_hot_prefix_injection(trace):
    key, share = most_popular_prefix(trace)
    out = inject_hot_prefix(trace, mult=3, start_s=100, duration_s=200, seed=0)
    w = trace[(trace["t"] >= 100) & (trace["t"] < 300)]
    n_hot = (w["hash_ids"].apply(lambda h: tuple(h[:1]) == key)).sum()
    assert len(out) == len(trace) + 2 * n_hot
    assert out["injected"].sum() == 2 * n_hot
    assert out["t"].is_monotonic_increasing


def test_utilisation_bounds_and_samples(trace):
    res = simulate(trace, SimConfig(policy="CALB", replay_speed=3.0))
    sm = res.samples
    assert sm["util"].dropna().between(0, 1).all()
    assert sm["eps"].dropna().between(0, 1).all()


def test_record_decisions_matches_choice(trace):
    res = simulate(trace.head(200), SimConfig(policy="CALB", record_decisions=True, replay_speed=3))
    d = res.decisions
    chosen = d[d["chosen"]].set_index("req_id")["server"]
    assert (chosen.reindex(res.requests["req_id"]).to_numpy() == res.requests["server"].to_numpy()).all()
    # chosen server is within the tie band (one block = 512/R s) of the best
    # allowed estimate, and has the fewest pending tokens inside that band
    slack = 512 / 10_000
    for rid, g in d.groupby("req_id"):
        a = g[g["allowed"]]
        band = a[a["est_ttft_s"] <= a["est_ttft_s"].min() + slack + 1e-12]
        ch = a[a["chosen"]].iloc[0]
        assert ch["est_ttft_s"] <= a["est_ttft_s"].min() + slack + 1e-12
        assert ch["queue_wait_s"] <= band["queue_wait_s"].min() + 1e-12


def test_validate_trace_passes_on_synthetic(trace):
    rep = validate_trace(trace, verbose=False)
    assert rep["block_count_mismatch"] == 0 and rep["timestamps_decreasing"] == 0


def test_spread_arrivals_undoes_rounding():
    from calb.trace import spread_arrivals
    df = pd.DataFrame({"timestamp": [0, 0, 0, 0, 3000, 3000], "input_length": [512] * 6,
                       "output_length": [1] * 6, "hash_ids": [(i,) for i in range(6)]})
    df["t"] = df["timestamp"] / 1000
    df["n_blocks"] = 1
    df["req_id"] = range(6)
    out = spread_arrivals(df)
    np.testing.assert_allclose(out["t"], [0.375, 1.125, 1.875, 2.625, 3.75, 5.25])
    assert list(out["hash_ids"]) == [(i,) for i in range(6)]          # file order kept
    fine = df.assign(timestamp=[0, 1, 2, 3, 4, 5])
    assert spread_arrivals(fine) is fine                              # fine-grained: unchanged
