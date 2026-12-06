"""
eda.py - Step 2: exploratory data analysis of a trace (answers RQ1).

    basic_stats(df)              request count, lengths, implied prefill load
    arrival_rate(df, bin_s)      requests per second in fixed bins
    max_reuse(df)                upper bound on the token hit rate (infinite shared cache)
    reuse_distances(df)          time since a reused block was last used
    prefix_popularity(df, k)     frequency of each routing key (first k blocks)
    lru_hit_curve(df, sizes)     hit rate of ONE shared LRU cache of a given size

The maximum-reuse number is the reference line used later: no routing policy
can beat it, because it assumes every server sees every previous block.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, List

import numpy as np
import pandas as pd

from .cache import PrefixCache
from .config import AFFINITY_KEY_BLOCKS, BLOCK_TOKENS, N_SERVERS, PREFILL_RATE


def basic_stats(df: pd.DataFrame, n_servers: int = N_SERVERS, rate: float = PREFILL_RATE) -> dict:
    dur = float(df["t"].max() - df["t"].min())
    tokens_per_s = df["input_length"].sum() / dur
    return {
        "requests": len(df),
        "duration_min": dur / 60,
        "arrival_rate_rps": len(df) / dur,
        "input_mean": df["input_length"].mean(),
        "input_p50": df["input_length"].median(),
        "input_p95": df["input_length"].quantile(0.95),
        "output_mean": df["output_length"].mean(),
        "output_p50": df["output_length"].median(),
        "blocks_mean": df["n_blocks"].mean(),
        "prefill_tokens_per_s_no_cache": tokens_per_s,
        "utilisation_no_cache": tokens_per_s / (n_servers * rate),
        "distinct_blocks": len({b for h in df["hash_ids"] for b in h}),
    }


def arrival_rate(df: pd.DataFrame, bin_s: float = 10.0) -> pd.DataFrame:
    edges = np.arange(0, df["t"].max() + bin_s, bin_s)
    cnt, _ = np.histogram(df["t"], bins=edges)
    return pd.DataFrame({"t": edges[:-1], "rps": cnt / bin_s})


def max_reuse(df: pd.DataFrame) -> dict:
    """Walk requests in time order with an infinite set of seen blocks.
    For each request count the LEADING blocks already seen (contiguous prefix,
    exactly like prefix caching). max hit rate = reusable tokens / input tokens."""
    seen = set()
    reusable = np.zeros(len(df), dtype=np.int64)
    lengths = df["input_length"].to_numpy()
    for i, h in enumerate(df["hash_ids"]):
        m = 0
        for b in h:
            if b not in seen:
                break
            m += 1
        reusable[i] = min(m * BLOCK_TOKENS, lengths[i])
        seen.update(h)
    total = lengths.sum()
    return {
        "max_token_hit_rate": float(reusable.sum() / total) if total else 0.0,
        "share_requests_with_any_reuse": float((reusable > 0).mean()),
        "reusable_tokens": int(reusable.sum()),
        "input_tokens": int(total),
        "per_request_reusable": reusable,
    }


def reuse_distances(df: pd.DataFrame) -> np.ndarray:
    """For every block inside a request's reusable prefix: seconds since the
    block was last used by any request. Tells how long a cache must keep blocks."""
    last = {}
    out = []
    t = df["t"].to_numpy()
    for i, h in enumerate(df["hash_ids"]):
        now = t[i]
        for b in h:
            if b not in last:
                break
            out.append(now - last[b])
        for b in h:
            last[b] = now
    return np.asarray(out, dtype=float)


def prefix_popularity(df: pd.DataFrame, k: int = 1) -> pd.DataFrame:
    """Frequency of each routing key, most popular first, with cumulative share."""
    c = Counter(tuple(h[:k]) for h in df["hash_ids"] if len(h))
    pop = pd.DataFrame(c.most_common(), columns=["key", "count"])
    pop["rank"] = np.arange(1, len(pop) + 1)
    pop["share"] = pop["count"] / pop["count"].sum()
    pop["cum_share"] = pop["share"].cumsum()
    return pop


def popularity_summary(df: pd.DataFrame, ks: Iterable[int] = (1, 2, 4)) -> pd.DataFrame:
    rows = []
    for k in ks:
        p = prefix_popularity(df, k)
        rows.append({"key_blocks": k, "distinct_keys": len(p), "top1_share": p["share"].iloc[0],
                     "top10_share": p["share"].head(10).sum(), "top100_share": p["share"].head(100).sum()})
    return pd.DataFrame(rows)


def lru_hit_curve(df: pd.DataFrame, sizes: Iterable[int]) -> pd.DataFrame:
    """Token hit rate if ALL traffic went to one LRU cache of `size` blocks.
    The aggregate cluster cache is n_servers * cache_blocks; real routers can
    only approach this if they keep each prefix on one server."""
    lengths = df["input_length"].to_numpy()
    rows = []
    for size in sizes:
        c = PrefixCache(size)
        hit = 0
        for i, h in enumerate(df["hash_ids"]):
            hit += min(c.match(h) * BLOCK_TOKENS, lengths[i])
            c.insert(h)
        rows.append({"cache_blocks": size, "token_hit_rate": hit / lengths.sum()})
    return pd.DataFrame(rows)


def run_eda(df: pd.DataFrame, name: str = "trace", k: int = AFFINITY_KEY_BLOCKS) -> dict:
    """Everything above in one call (used by the notebook and experiments)."""
    mr = max_reuse(df)
    rd = reuse_distances(df)
    return {
        "name": name,
        "stats": basic_stats(df),
        "arrivals": arrival_rate(df),
        "input_lengths": df["input_length"].to_numpy(),
        "output_lengths": df["output_length"].to_numpy(),
        "max_reuse": mr,
        "reuse_distances": rd,
        "popularity": prefix_popularity(df, k),
        "key_blocks": k,
        "popularity_summary": popularity_summary(df, (1, 2, 4, 8)),
        "lru_curve": lru_hit_curve(df, [80, 160, 320, 640, 1280, 2560, 5120, 10240]),
    }
