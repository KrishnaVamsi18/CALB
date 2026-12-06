"""
experiments.py - experiments E1-E8 (Section 10 of the guide).

Every experiment
  * runs each configuration with 3 seeds (seeds change the hash ring, tie-breaks
    and hot-prefix jitter),
  * returns a tidy DataFrame (one row per run) and writes it to results/<E>.csv,
  * can run in parallel (n_jobs > 1) - falls back to serial if a process pool
    cannot be started.

    traces = {"conversation": df_conv, "toolagent": df_tool}
    e1 = run_e1(traces)                  # main comparison
    e2 = run_e2(traces)                  # load sweep (main figure)
    ...
    all_results = run_all(traces)        # E1-E8 in one call

Use aggregate(df, by=[...]) to get mean / min / max over seeds.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import POLICIES, REPLAY_SPEEDS, SEEDS, SimConfig
from .metrics import rolling_hit_rate, rolling_percentile
from .policies import HashRing, stable_hash
from .simulator import simulate
from .trace import most_popular_prefix

RESULTS_DIR = Path("results")

# ---------------------------------------------------------------- worker side
_TRACES: Dict[str, pd.DataFrame] = {}


def _init_worker(traces):
    global _TRACES
    _TRACES = traces


def _run_task(task):
    """task = (trace_name, cfg, tags, extras). Returns a dict (summary + tags + extras)."""
    name, cfg, tags, extras = task
    res = simulate(_TRACES[name], cfg)
    row = {"trace": name, "policy": cfg.policy, "seed": cfg.seed, "replay_speed": cfg.replay_speed,
           "n_servers": cfg.n_servers, "cache_blocks": cfg.cache_blocks, **tags, **res.summary,
           "wall_s": res.wall_time_s}
    out = {"row": row}
    if "ttft" in extras:
        out["ttft"] = res.requests["ttft"].to_numpy()
    if "timeseries" in extras:
        ts = rolling_percentile(res.requests, 95, window_s=60, step_s=10)
        hr = rolling_hit_rate(res.requests, window_s=60, step_s=10)
        ts = ts.merge(hr, on="t", how="left")
        # convert to ORIGINAL trace minutes so runs at different speeds line up
        ts["minute"] = ts["t"] * cfg.replay_speed / 60.0
        out["timeseries"] = ts
    if "samples" in extras:
        out["samples"] = res.samples
    if "servers" in extras:
        out["servers"] = res.servers
    return out


def run_tasks(traces: Dict[str, pd.DataFrame], tasks: List[tuple], n_jobs: Optional[int] = None,
              label: str = "", verbose: bool = True) -> List[dict]:
    """Run simulation tasks, in parallel when possible. Order of results = order of tasks."""
    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    if verbose:
        print(f"[{label}] {len(tasks)} simulations on {n_jobs} process(es) ...", flush=True)
    results = None
    if n_jobs > 1 and len(tasks) > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_worker,
                                     initargs=(traces,)) as ex:
                results = list(ex.map(_run_task, tasks, chunksize=1))
        except Exception as e:   # e.g. restricted environments
            print(f"   process pool failed ({type(e).__name__}: {e}); running serially")
            results = None
    if results is None:
        _init_worker(traces)
        results = []
        for i, t in enumerate(tasks, 1):
            results.append(_run_task(t))
            if verbose and (i % 10 == 0 or i == len(tasks)):
                print(f"   {i}/{len(tasks)} done ({time.time()-t0:.0f}s)", flush=True)
    if verbose:
        print(f"[{label}] finished in {time.time()-t0:.1f}s", flush=True)
    return results


def _save(df: pd.DataFrame, name: str, out_dir) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    return df


def aggregate(df: pd.DataFrame, by: Sequence[str],
              metrics: Sequence[str] = ("ttft_p50", "ttft_p95", "ttft_p99", "sla_attainment",
                                        "token_hit_rate", "load_imbalance")) -> pd.DataFrame:
    """Mean and min-max range over seeds."""
    g = df.groupby(list(by), sort=False)[list(metrics)]
    out = g.mean()
    lo, hi = g.min(), g.max()
    for m in metrics:
        out[f"{m}_min"] = lo[m]
        out[f"{m}_max"] = hi[m]
    return out.reset_index()


# ====================================================================== E1
def run_e1(traces, seeds=SEEDS, base=SimConfig(), n_jobs=None, out_dir=RESULTS_DIR):
    """E1 main comparison: both traces, N=8, real speed, P1-P5."""
    tasks = [(name, base.replace(policy=p, seed=s, replay_speed=1.0), {}, ("ttft",) if s == seeds[0] else ())
             for name in traces for p in POLICIES for s in seeds]
    res = run_tasks(traces, tasks, n_jobs, "E1")
    df = _save(pd.DataFrame([r["row"] for r in res]), "E1_main", out_dir)
    ttft = {(r["row"]["trace"], r["row"]["policy"]): r["ttft"] for r in res if "ttft" in r}
    return df, ttft


# ====================================================================== E2
def run_e2(traces, speeds=REPLAY_SPEEDS, seeds=SEEDS, base=SimConfig(), n_jobs=None,
           out_dir=RESULTS_DIR):
    """E2 load sweep: replay 1x..3x faster, every policy."""
    tasks = [(name, base.replace(policy=p, seed=s, replay_speed=sp), {}, ())
             for name in traces for sp in speeds for p in POLICIES for s in seeds]
    res = run_tasks(traces, tasks, n_jobs, "E2")
    return _save(pd.DataFrame([r["row"] for r in res]), "E2_load_sweep", out_dir)


# ====================================================================== E3
def run_e3(traces, speed=1.0, mult=3, seeds=SEEDS, base=SimConfig(),
           policies=("LeastLoaded", "Affinity", "BoundedCH", "CALB"), n_jobs=None, out_dir=RESULTS_DIR):
    """E3 hot-prefix burst: requests of the most popular prefix repeated x3 for
    10 minutes (minutes 20-30 of the trace). Also runs without the burst."""
    tasks = []
    for name in traces:
        for p in policies:
            for s in seeds:
                for m in (1, mult):
                    cfg = base.replace(policy=p, seed=s, replay_speed=speed, hot_prefix_mult=m)
                    extras = ("timeseries", "samples", "servers") if s == seeds[0] else ()
                    tasks.append((name, cfg, {"burst": m > 1}, extras))
    res = run_tasks(traces, tasks, n_jobs, "E3")
    df = _save(pd.DataFrame([r["row"] for r in res]), "E3_hot_prefix", out_dir)
    ts = {(r["row"]["trace"], r["row"]["policy"], r["row"]["burst"]): r for r in res if "timeseries" in r}
    info = {name: most_popular_prefix(tr, base.affinity_key_blocks) for name, tr in traces.items()}
    return df, ts, info


# ====================================================================== E4
def run_e4(traces, speeds=REPLAY_SPEEDS, fixed=(0.1, 0.25, 0.5, 1.0), seeds=SEEDS, base=SimConfig(),
           n_jobs=None, out_dir=RESULTS_DIR):
    """E4 adaptive vs fixed load bound for CALB across the E2 loads."""
    variants = [("adaptive", None)] + [(f"fixed {e}", e) for e in fixed]
    tasks = [(name, base.replace(policy="CALB", seed=s, replay_speed=sp, fixed_eps=e), {"bound": lab}, ())
             for name in traces for sp in speeds for lab, e in variants for s in seeds]
    res = run_tasks(traces, tasks, n_jobs, "E4")
    return _save(pd.DataFrame([r["row"] for r in res]), "E4_adaptive_vs_fixed", out_dir)


# ====================================================================== E5
def run_e5(traces, sizes=(160, 320, 640, 1280), speed=1.0, seeds=SEEDS, base=SimConfig(),
           n_jobs=None, out_dir=RESULTS_DIR):
    """E5 cache size: hit rate (and TTFT) vs KV-cache capacity per server."""
    tasks = [(name, base.replace(policy=p, seed=s, replay_speed=speed, cache_blocks=c), {}, ())
             for name in traces for c in sizes for p in POLICIES for s in seeds]
    res = run_tasks(traces, tasks, n_jobs, "E5")
    return _save(pd.DataFrame([r["row"] for r in res]), "E5_cache_size", out_dir)


# ====================================================================== E6
def remap_fraction(keys: Iterable, n_servers: int = 8, failed: int = 3, vnodes: int = 100,
                   seed: int = 1) -> dict:
    """Share of distinct routing keys whose server changes when `failed` is
    removed: consistent hashing (ring) vs plain hash(key) mod N."""
    keys = list(keys)
    ring = HashRing(n_servers, vnodes, seed)
    alive = [True] * n_servers
    alive_after = alive.copy()
    alive_after[failed] = False
    ring_moved = sum(ring.owner(k, alive) != ring.owner(k, alive_after) for k in keys)
    survivors = [i for i in range(n_servers) if i != failed]
    mod_moved = 0
    for k in keys:
        h = stable_hash(seed, ("key", k))
        before = h % n_servers
        after = survivors[h % (n_servers - 1)]
        mod_moved += before != after
    owned = sum(ring.owner(k, alive) == failed for k in keys)
    return {"keys": len(keys), "ring_remapped": ring_moved / len(keys),
            "mod_n_remapped": mod_moved / len(keys), "ring_keys_owned_by_failed": owned / len(keys)}


def run_e6(traces, speed=1.5, fail_server=3, fail_minute=30, seeds=SEEDS, base=SimConfig(),
           n_jobs=None, out_dir=RESULTS_DIR):
    """E6 server failure: server `fail_server` removed at minute 30 (its cache lost)."""
    tasks = []
    for name in traces:
        for p in POLICIES:
            for s in seeds:
                for failed in (False, True):
                    cfg = base.replace(policy=p, seed=s, replay_speed=speed,
                                       fail_server=fail_server if failed else None,
                                       fail_time_s=fail_minute * 60.0)
                    tasks.append((name, cfg, {"failure": failed},
                                  ("timeseries",) if s == seeds[0] else ()))
    res = run_tasks(traces, tasks, n_jobs, "E6")
    df = _save(pd.DataFrame([r["row"] for r in res]), "E6_failure", out_dir)
    ts = {(r["row"]["trace"], r["row"]["policy"], r["row"]["failure"]): r["timeseries"]
          for r in res if "timeseries" in r}
    remap = pd.DataFrame([{"trace": name, **remap_fraction(
        set(tuple(h[:base.affinity_key_blocks]) for h in tr["hash_ids"] if len(h)),
        base.n_servers, fail_server, base.virtual_nodes, seeds[0])} for name, tr in traces.items()])
    _save(remap, "E6_remap", out_dir)
    return df, ts, remap


# ====================================================================== E7
def run_e7(traces, sizes=(4, 8, 16), base_speed=2.0, seeds=SEEDS, base=SimConfig(), n_jobs=None,
           out_dir=RESULTS_DIR):
    """E7 cluster size: N = 4, 8, 16 with load scaled (speed = base_speed * N/8)
    so utilisation per server stays constant."""
    tasks = [(name, base.replace(policy=p, seed=s, n_servers=n, replay_speed=base_speed * n / 8), {}, ())
             for name in traces for n in sizes for p in POLICIES for s in seeds]
    res = run_tasks(traces, tasks, n_jobs, "E7")
    return _save(pd.DataFrame([r["row"] for r in res]), "E7_cluster_size", out_dir)


# ====================================================================== E8
def run_e8(traces, speeds=REPLAY_SPEEDS, cache_sizes=(320, 640), seeds=SEEDS, base=SimConfig(),
           n_jobs=None, out_dir=RESULTS_DIR):
    """E8 stale router view: the router remembers where it sent blocks but
    does not see evictions. Compared with the exact view and with BoundedCH."""
    tasks = []
    for name in traces:
        for c in cache_sizes:
            for sp in speeds:
                for s in seeds:
                    for lab, pol, view in (("CALB exact", "CALB", "exact"), ("CALB stale", "CALB", "stale"),
                                           ("BoundedCH", "BoundedCH", "exact")):
                        cfg = base.replace(policy=pol, seed=s, replay_speed=sp, cache_blocks=c, router_view=view)
                        tasks.append((name, cfg, {"variant": lab}, ()))
    res = run_tasks(traces, tasks, n_jobs, "E8")
    return _save(pd.DataFrame([r["row"] for r in res]), "E8_stale_view", out_dir)


# ====================================================================== all
def run_all(traces, n_jobs=None, out_dir=RESULTS_DIR, seeds=SEEDS) -> dict:
    """Run E1-E8 and return everything (also written to out_dir)."""
    t0 = time.time()
    out = {}
    out["E1"] = run_e1(traces, seeds=seeds, n_jobs=n_jobs, out_dir=out_dir)
    out["E2"] = run_e2(traces, seeds=seeds, n_jobs=n_jobs, out_dir=out_dir)
    out["E3"] = run_e3(traces, seeds=seeds, n_jobs=n_jobs, out_dir=out_dir)
    out["E4"] = run_e4(traces, seeds=seeds, n_jobs=n_jobs, out_dir=out_dir)
    out["E5"] = run_e5(traces, seeds=seeds, n_jobs=n_jobs, out_dir=out_dir)
    out["E6"] = run_e6(traces, seeds=seeds, n_jobs=n_jobs, out_dir=out_dir)
    out["E7"] = run_e7(traces, seeds=seeds, n_jobs=n_jobs, out_dir=out_dir)
    out["E8"] = run_e8(traces, seeds=seeds, n_jobs=n_jobs, out_dir=out_dir)
    print(f"all experiments finished in {(time.time()-t0)/60:.1f} min; CSVs in {Path(out_dir).resolve()}")
    return out
