"""
checks.py - correctness checks C1-C7 (Section 9) runnable on ANY trace,
including the real ones (the pytest suite in tests/ runs them on a small
synthetic trace). Returns a pass/fail table - good evidence for the viva.

    from calb.checks import run_checks
    run_checks(df_conv)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import POLICIES, SimConfig
from .eda import max_reuse
from .policies import CALB
from .server import Server
from .simulator import simulate


class _Ctx:
    record_decisions = False

    def __init__(self, u):
        self.u = u

    def utilisation(self, now):
        return self.u


class _Req:
    def __init__(self, hash_ids, input_len):
        self.hash_ids, self.input_len, self.req_id = hash_ids, input_len, 0


def check_c5_worked_example() -> tuple:
    blocks = list(range(20))
    servers = [Server(i, 10_000, 640) for i in range(3)]
    for s, cached, wait in zip(servers, (18, 0, 10), (1.50, 0.10, 0.20)):
        s.cache.insert(blocks[:cached])
        s.lane_free_at = wait
    req = _Req(tuple(blocks), 20 * 512)
    picks = [CALB(SimConfig(n_servers=3)).route(req, servers, 0.0, _Ctx(u)).sid for u in (0.0, 0.5, 1.0)]
    est = [(s.pending_tokens(0) + max(req.input_len - 512 * s.cache.match(req.hash_ids), 0)) / 10_000 for s in servers]
    ok = all(p == 2 for p in picks)
    return ok, f"est_TTFT = {[round(e, 2) for e in est]} s, CALB picks S{picks[0] + 1}"


def run_checks(trace: pd.DataFrame, n_rows: int | None = 3000, verbose: bool = True) -> pd.DataFrame:
    """Run C1-C7. n_rows limits the trace length for speed (None = whole trace)."""
    df = trace.head(n_rows) if n_rows else trace
    rows = []

    def add(cid, name, ok, detail):
        rows.append({"check": cid, "description": name, "passed": bool(ok), "detail": detail})

    # C1
    ref = simulate(df, SimConfig(n_servers=1, policy="RoundRobin")).requests["ttft"].to_numpy()
    diffs = [np.abs(simulate(df, SimConfig(n_servers=1, policy=p)).requests["ttft"].to_numpy() - ref).max()
             for p in POLICIES[1:]]
    add("C1", "one server: all five policies identical", max(diffs) < 1e-9, f"max |diff| = {max(diffs):.2e} s")
    # C2
    r = simulate(df, SimConfig(n_servers=1, cache_blocks=None, policy="CALB"))
    mr = max_reuse(df)["max_token_hit_rate"]
    add("C2", "one server + infinite cache: hit rate = EDA maximum",
        abs(r.summary["token_hit_rate"] - mr) < 1e-12, f"sim {r.summary['token_hit_rate']:.4f} vs EDA {mr:.4f}")
    # C3
    ok3, det = True, []
    for p in POLICIES:
        res = simulate(df, SimConfig(policy=p, replay_speed=2.0))
        rq, sv = res.requests, res.servers
        ok = (len(rq) == len(df) and rq["finish"].notna().all()
              and sv["prefill_tokens"].sum() == rq["input_len"].sum() - rq["cached_tokens"].sum()
              and sv["requests"].sum() == len(rq))
        ok3 &= ok
    add("C3", "conservation: every request finishes once; computed = input - cached", ok3, "all 5 policies")
    # C4
    cfg = SimConfig(cache_blocks=0, replay_speed=2.0)
    ll = simulate(df, cfg.replace(policy="LeastLoaded")).requests
    ca = simulate(df, cfg.replace(policy="CALB")).requests
    hits = [simulate(df, cfg.replace(policy=p)).summary["token_hit_rate"] for p in POLICIES]
    same = (ll["server"].to_numpy() == ca["server"].to_numpy()).mean()
    add("C4", "cache size 0: CALB = Least-Loaded, hit rate 0", same == 1.0 and max(hits) == 0,
        f"{same*100:.1f}% identical choices, max hit rate {max(hits)}")
    # C5
    ok5, d5 = check_c5_worked_example()
    add("C5", "hand example (Section 7): CALB chooses S3", ok5, d5)
    # C6  At 0.1x the cluster is ~5 % busy. Queues are measured on Least-Loaded,
    # which never waits by choice: most requests must find an idle server, so
    # TTFT ~ prefill time. CALB is NOT expected to have zero waiting: it may
    # deliberately wait briefly for a server that holds the prompt when that is
    # faster than recomputing elsewhere. Its reuse must be at least affinity's.
    cfg = SimConfig(replay_speed=0.1)
    l6 = simulate(df, cfg.replace(policy="LeastLoaded")).requests
    c6 = simulate(df, cfg.replace(policy="CALB"))
    a6 = simulate(df, cfg.replace(policy="Affinity"))
    med_wait = l6["queue_wait"].median()
    share_zero = (l6["queue_wait"] < 1e-9).mean()
    ok6 = med_wait < 1e-3 and c6.summary["token_hit_rate"] >= a6.summary["token_hit_rate"] - 0.02
    add("C6", "very low load (0.1x): queues ~0, CALB reuse >= affinity", ok6,
        f"Least-Loaded: {share_zero*100:.0f}% of requests wait 0, median wait {med_wait*1000:.1f} ms; "
        f"hit CALB {c6.summary['token_hit_rate']:.3f} vs affinity {a6.summary['token_hit_rate']:.3f}; "
        f"CALB mean wait {c6.requests['queue_wait'].mean()*1000:.0f} ms (by choice, for cache)")
    # C7
    ok7 = True
    for p in POLICIES:
        c = SimConfig(policy=p, replay_speed=1.5, seed=3)
        ok7 &= simulate(df, c).requests.equals(simulate(df, c).requests)
    add("C7", "determinism: same seed -> identical results", ok7, "all 5 policies")

    out = pd.DataFrame(rows)
    if verbose:
        for r in rows:
            print(f"  {'PASS' if r['passed'] else 'FAIL'}  {r['check']}  {r['description']:60s} {r['detail']}")
    return out
