"""
metrics.py - the metrics of Section 11.

    TTFT p50/p95/p99      time from arrival to first token
    SLA attainment        % of requests with TTFT <= 2 s
    token hit rate        cached tokens / input tokens
    prefill tokens saved  tokens not recomputed (= cached tokens)
    load imbalance        max / mean of per-server prefill work
    end-to-end latency    arrival to last token (p50 / p95)
    throughput            requests finished per second
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def summarize(rq: pd.DataFrame, sv: pd.DataFrame, cfg) -> Dict[str, float]:
    ttft = rq["ttft"].to_numpy()
    e2e = rq["e2e"].to_numpy()
    work = sv["prefill_tokens"].to_numpy(dtype=float)
    # imbalance over servers that were in the cluster the whole run (a failed
    # server's truncated work would otherwise inflate it)
    if cfg.fail_server is not None:
        work = np.delete(work, cfg.fail_server)
    mean_work = work.mean() if len(work) else 0.0
    span = np.nanmax(rq["finish"].to_numpy()) - rq["t_arrival"].min()
    total_in = rq["input_len"].sum()
    return {
        "requests": int(len(rq)),
        "ttft_mean": float(np.mean(ttft)),
        "ttft_p50": float(np.percentile(ttft, 50)),
        "ttft_p95": float(np.percentile(ttft, 95)),
        "ttft_p99": float(np.percentile(ttft, 99)),
        "sla_attainment": float(np.mean(ttft <= cfg.sla_ttft_s)),
        "token_hit_rate": float(rq["cached_tokens"].sum() / total_in) if total_in else 0.0,
        "prefill_tokens_saved": int(rq["cached_tokens"].sum()),
        "prefill_tokens_computed": int(rq["new_tokens"].sum()),
        "load_imbalance": float(work.max() / mean_work) if mean_work > 0 else 1.0,
        "e2e_p50": float(np.nanpercentile(e2e, 50)),
        "e2e_p95": float(np.nanpercentile(e2e, 95)),
        "throughput_rps": float(len(rq) / span) if span > 0 else float("nan"),
        "unfinished": int(np.isnan(e2e).sum()),
    }


def rolling_percentile(rq: pd.DataFrame, q: float = 95, window_s: float = 60.0,
                       step_s: float = 10.0, col: str = "ttft") -> pd.DataFrame:
    """TTFT percentile over a sliding window of arrival time (for F8 / demo)."""
    t = rq["t_arrival"].to_numpy()
    v = rq[col].to_numpy()
    order = np.argsort(t)
    t, v = t[order], v[order]
    out = []
    grid = np.arange(window_s, t.max() + step_s, step_s)
    lo_idx = np.searchsorted(t, grid - window_s)
    hi_idx = np.searchsorted(t, grid)
    for g, a, b in zip(grid, lo_idx, hi_idx):
        out.append((g, np.percentile(v[a:b], q) if b > a else np.nan, b - a))
    return pd.DataFrame(out, columns=["t", f"{col}_p{int(q)}", "n"])


def rolling_hit_rate(rq: pd.DataFrame, window_s: float = 60.0, step_s: float = 10.0) -> pd.DataFrame:
    t = rq["t_arrival"].to_numpy()
    c = rq["cached_tokens"].to_numpy(dtype=float)
    i = rq["input_len"].to_numpy(dtype=float)
    order = np.argsort(t)
    t, c, i = t[order], np.cumsum(np.r_[0, c[order]]), np.cumsum(np.r_[0, i[order]])
    grid = np.arange(window_s, t.max() + step_s, step_s)
    a = np.searchsorted(t, grid - window_s)
    b = np.searchsorted(t, grid)
    with np.errstate(invalid="ignore", divide="ignore"):
        hr = (c[b] - c[a]) / (i[b] - i[a])
    return pd.DataFrame({"t": grid, "hit_rate": hr})


def results_table(summaries: pd.DataFrame) -> pd.DataFrame:
    """Format a summary DataFrame (one row per policy) like the F10 template."""
    cols = {"ttft_p50": "TTFT p50 (s)", "ttft_p95": "TTFT p95 (s)", "ttft_p99": "TTFT p99 (s)",
            "sla_attainment": "SLA <= 2 s", "token_hit_rate": "Hit rate", "load_imbalance": "Imbalance"}
    t = summaries[list(cols)].rename(columns=cols).copy()
    t["SLA <= 2 s"] = (t["SLA <= 2 s"] * 100).map("{:.1f}%".format)
    t["Hit rate"] = (t["Hit rate"] * 100).map("{:.1f}%".format)
    for c in ["TTFT p50 (s)", "TTFT p95 (s)", "TTFT p99 (s)", "Imbalance"]:
        t[c] = t[c].map("{:.3f}".format)
    return t
