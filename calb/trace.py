"""
trace.py - load, validate and transform Mooncake (Kimi) request traces.

Real data (use these for every reported result):
    data/conversation_trace.jsonl   12,031 chat requests, 1 hour
    data/toolagent_trace.jsonl      23,608 tool/agent requests, 1 hour
Source: github.com/kvcache-ai/Mooncake, folder FAST25-release/traces/
(download_traces() tries to fetch them for you).

Record format (one JSON object per line):
    {"timestamp": 27482, "input_length": 6955, "output_length": 52,
     "hash_ids": [46, 47, 48, ...]}
    timestamp  - arrival time in ms from the start of the hour
    hash_ids   - one id per 512-token block; identical ids = identical content

A SYNTHETIC look-alike generator (make_synthetic_trace) is also provided. It is
ONLY for unit tests and for checking that the code runs before the real files
are downloaded. Never report synthetic numbers as results.
"""
from __future__ import annotations

import json
import math
import os
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import BLOCK_TOKENS

TRACE_FILES = {
    "conversation": "conversation_trace.jsonl",
    "toolagent": "toolagent_trace.jsonl",
}

# Candidate download locations (tried in order).
_URLS = {
    "conversation": [
        "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl",
        "https://raw.githubusercontent.com/kvcache-ai/Mooncake/refs/heads/main/FAST25-release/traces/conversation_trace.jsonl",
        "https://huggingface.co/datasets/valeriol29/mooncake-traces/resolve/main/conversation_trace.jsonl",
    ],
    "toolagent": [
        "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl",
        "https://raw.githubusercontent.com/kvcache-ai/Mooncake/refs/heads/main/FAST25-release/traces/toolagent_trace.jsonl",
        "https://huggingface.co/datasets/valeriol29/mooncake-traces/resolve/main/toolagent_trace.jsonl",
    ],
}


# ======================================================================
# Download
# ======================================================================
def download_traces(data_dir: str | os.PathLike = "data", names=("conversation", "toolagent"),
                    overwrite: bool = False) -> Dict[str, Path]:
    """Download the real Mooncake traces into data_dir. Returns {name: path}.

    If every URL fails (no internet, repository moved), download the files
    manually from github.com/kvcache-ai/Mooncake -> FAST25-release/traces/ and
    put them in data_dir with the names in TRACE_FILES.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in names:
        dest = data_dir / TRACE_FILES[name]
        if dest.exists() and dest.stat().st_size > 0 and not overwrite:
            print(f"[ok] {dest} already present ({dest.stat().st_size/1e6:.1f} MB)")
            out[name] = dest
            continue
        last_err = None
        for url in _URLS[name]:
            try:
                print(f"downloading {name} from {url} ...")
                tmp = dest.with_suffix(".part")
                urllib.request.urlretrieve(url, tmp)
                # sanity check: first line must be a JSON record with hash_ids
                with open(tmp) as f:
                    rec = json.loads(f.readline())
                assert {"timestamp", "input_length", "output_length", "hash_ids"} <= rec.keys()
                tmp.replace(dest)
                print(f"[ok] saved {dest} ({dest.stat().st_size/1e6:.1f} MB)")
                out[name] = dest
                break
            except Exception as e:  # try the next mirror
                last_err = e
                print(f"   failed: {e}")
        else:
            raise RuntimeError(
                f"Could not download the {name} trace ({last_err}). Download it manually from "
                f"github.com/kvcache-ai/Mooncake (FAST25-release/traces/{TRACE_FILES[name]}) "
                f"and save it as {dest}.")
    return out


# ======================================================================
# Load + validate
# ======================================================================
def load_trace(path: str | os.PathLike) -> pd.DataFrame:
    """Read a Mooncake JSONL trace into a DataFrame sorted by arrival time.

    Adds:  t (seconds), n_blocks, req_id (row number after sorting).
    hash_ids are stored as tuples (hashable, immutable).
    """
    rows = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}: line {line_no} is not valid JSON: {e}") from None
    if not rows:
        raise ValueError(f"{path} is empty")
    df = pd.DataFrame(rows)
    missing = {"timestamp", "input_length", "output_length", "hash_ids"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing fields {missing}")
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["hash_ids"] = df["hash_ids"].apply(lambda x: tuple(int(v) for v in x))
    df["t"] = df["timestamp"].astype(float) / 1000.0
    df["n_blocks"] = df["hash_ids"].apply(len).astype(int)
    df["input_length"] = df["input_length"].astype(int)
    df["output_length"] = df["output_length"].astype(int)
    df["req_id"] = np.arange(len(df))
    return df[["req_id", "timestamp", "t", "input_length", "output_length", "n_blocks", "hash_ids"]]


def timestamp_quantisation(df: pd.DataFrame) -> dict:
    """Detect whether arrival times are rounded to a coarse grid.
    The released Mooncake traces are: timestamps take only ~1,180 distinct values
    3 s apart, so 10-47 requests share each exact timestamp."""
    ts = np.sort(df["timestamp"].to_numpy())
    u = np.unique(ts)
    gaps = np.diff(u)
    return {
        "distinct_timestamps": int(len(u)),
        "share_sharing_timestamp": float(1 - len(u) / len(ts)) if len(ts) else 0.0,
        "grid_ms": float(np.median(gaps)) if len(gaps) else 0.0,
        "max_requests_same_timestamp": int(pd.Series(ts).value_counts().max()) if len(ts) else 0,
    }


def spread_arrivals(df: pd.DataFrame, min_share: float = 0.5) -> pd.DataFrame:
    """Undo timestamp rounding. If more than `min_share` of requests share their
    timestamp with another request, the k requests at each timestamp T are
    spread evenly over [T, T + grid):  t_i = T + (i + 0.5) / k * grid,
    keeping file order. Deterministic (no randomness), so every policy and seed
    sees exactly the same arrivals. Without this, ~20 requests hit the cluster
    at the same instant every 3 s, an artefact of the trace format, which
    creates queues even at very low load. The raw value is kept in
    `timestamp_raw`. Traces with fine-grained timestamps are returned unchanged."""
    q = timestamp_quantisation(df)
    if q["share_sharing_timestamp"] < min_share or q["grid_ms"] <= 0:
        return df
    grid = q["grid_ms"]
    out = df.copy()
    out["timestamp_raw"] = out["timestamp"]
    grp = out.groupby("timestamp_raw", sort=False)
    i = grp.cumcount().to_numpy()
    k = grp["timestamp_raw"].transform("size").to_numpy()
    out["t"] = (out["timestamp_raw"].to_numpy() + (i + 0.5) / k * grid) / 1000.0
    out["timestamp"] = (out["t"] * 1000).round().astype(np.int64)
    out = out.sort_values("t", kind="stable").reset_index(drop=True)
    out["req_id"] = np.arange(len(out))
    out.attrs.update(df.attrs)
    out.attrs["spread_grid_ms"] = grid
    return out


def validate_trace(df: pd.DataFrame, name: str = "trace", verbose: bool = True) -> dict:
    """Step 1 checks. Returns a dict of counts; prints a report if verbose."""
    expected_blocks = np.ceil(df["input_length"] / BLOCK_TOKENS).astype(int)
    report = {
        "requests": len(df),
        "duration_s": float(df["t"].max() - df["t"].min()),
        "block_count_mismatch": int((expected_blocks != df["n_blocks"]).sum()),
        "negative_input": int((df["input_length"] < 0).sum()),
        "negative_output": int((df["output_length"] < 0).sum()),
        "zero_input": int((df["input_length"] == 0).sum()),
        "timestamps_decreasing": int((np.diff(df["timestamp"].values) < 0).sum()),
        "duplicate_ids_within_request": int(df["hash_ids"].apply(lambda h: len(h) != len(set(h))).sum()),
        "mean_input_tokens": float(df["input_length"].mean()),
        "mean_output_tokens": float(df["output_length"].mean()),
        "mean_blocks": float(df["n_blocks"].mean()),
    }
    src = df.rename(columns={"timestamp": "_t", "timestamp_raw": "timestamp"}) if "timestamp_raw" in df else df
    q = timestamp_quantisation(src)
    report["distinct_timestamps"] = q["distinct_timestamps"]
    report["timestamp_grid_ms"] = q["grid_ms"]
    report["max_requests_same_timestamp"] = q["max_requests_same_timestamp"]
    report["arrivals_spread"] = "timestamp_raw" in df
    if verbose:
        print(f"=== validation: {name} ===")
        for k, v in report.items():
            flag = ""
            if k in ("block_count_mismatch", "negative_input", "negative_output", "timestamps_decreasing") and v:
                flag = "   <-- VIOLATION"
            print(f"  {k:32s} {v:,.2f}{flag}" if isinstance(v, float) else f"  {k:32s} {v:,}{flag}")
        if report["arrivals_spread"]:
            print(f"  note: raw timestamps lie on a {report['timestamp_grid_ms']:.0f} ms grid (up to "
                  f"{report['max_requests_same_timestamp']} requests per timestamp); arrivals were spread "
                  f"evenly inside each slot (see spread_arrivals)")
        if report["block_count_mismatch"] == 0 and report["negative_input"] == 0 \
                and report["negative_output"] == 0 and report["timestamps_decreasing"] == 0:
            print("  all checks passed")
    return report


def get_trace(name: str, data_dir: str | os.PathLike = "data", allow_synthetic: bool = False,
              seed: int = 0, spread: bool = True) -> pd.DataFrame:
    """Load the real trace `name` ('conversation' or 'toolagent') from data_dir.

    If the file is missing and allow_synthetic=True, a SYNTHETIC look-alike is
    generated instead and a loud warning is printed. Use only for testing.
    """
    path = Path(data_dir) / TRACE_FILES[name]
    if path.exists():
        df = load_trace(path)
        df.attrs["source"] = "real"
        df.attrs["name"] = name
        return spread_arrivals(df) if spread else df
    if not allow_synthetic:
        raise FileNotFoundError(
            f"{path} not found. Run calb.trace.download_traces('{data_dir}') or download it "
            f"manually from github.com/kvcache-ai/Mooncake (FAST25-release/traces/).")
    print("!" * 78)
    print(f"!! WARNING: {path} not found - using a SYNTHETIC look-alike of the {name} trace.")
    print("!! Numbers produced from it are for code testing only. Download the real traces")
    print("!! (calb.trace.download_traces) before producing any result for the report.")
    print("!" * 78)
    df = make_synthetic_trace(name, seed=seed)
    df.attrs["source"] = "synthetic"
    df.attrs["name"] = name
    return df


# ======================================================================
# Workload transformations (applied before simulation)
# ======================================================================
def routing_key(hash_ids, k: int = 1):
    """The prefix used by hash-based routers: the first k block ids."""
    return tuple(hash_ids[:k])


def most_popular_prefix(df: pd.DataFrame, k: int = 1):
    """Return (key, share_of_requests) of the most frequent routing key."""
    c = Counter(routing_key(h, k) for h in df["hash_ids"] if len(h) > 0)
    key, cnt = c.most_common(1)[0]
    return key, cnt / len(df)


def inject_hot_prefix(df: pd.DataFrame, mult: int = 3, start_s: float = 1200.0,
                      duration_s: float = 600.0, k: int = 1, seed: int = 0,
                      key=None) -> pd.DataFrame:
    """E3 stress test: inside [start_s, start_s+duration_s) every request whose
    routing key equals the most popular key is repeated `mult` times in total
    (mult-1 extra copies, each arriving up to 1 s later). Times are ORIGINAL
    trace seconds. Returns a new, re-sorted DataFrame with an `injected` column."""
    if mult <= 1:
        out = df.copy()
        out["injected"] = False
        return out
    if key is None:
        key, _ = most_popular_prefix(df, k)
    rng = np.random.default_rng(seed)
    in_window = (df["t"] >= start_s) & (df["t"] < start_s + duration_s)
    is_hot = df["hash_ids"].apply(lambda h: routing_key(h, k) == key)
    hot = df[in_window & is_hot]
    copies = []
    for _ in range(mult - 1):
        c = hot.copy()
        c["t"] = c["t"] + rng.uniform(0.0, 1.0, size=len(c))
        copies.append(c)
    out = pd.concat([df.assign(injected=False)] + [c.assign(injected=True) for c in copies],
                    ignore_index=True)
    out = out.sort_values("t", kind="stable").reset_index(drop=True)
    out["timestamp"] = (out["t"] * 1000).round().astype(np.int64)
    out["req_id"] = np.arange(len(out))
    out.attrs.update(df.attrs)
    out.attrs["hot_key"] = key
    return out


def prepare_trace(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Apply the config's workload transformations: hot-prefix injection
    (original time), then replay-speed compression t -> t / speed, and start
    the clock at 0."""
    if cfg.hot_prefix_mult > 1:
        df = inject_hot_prefix(df, cfg.hot_prefix_mult, cfg.hot_start_s, cfg.hot_duration_s,
                               k=cfg.affinity_key_blocks, seed=cfg.seed)
    else:
        df = df.copy()
        if "injected" not in df.columns:
            df["injected"] = False
    t0 = float(df["t"].min())
    df["t_orig"] = df["t"]
    df["t"] = (df["t"] - t0) / cfg.replay_speed
    return df


# ======================================================================
# Synthetic look-alike (testing only)
# ======================================================================
_SYNTH_PROFILES = {
    # n_requests, mean new-session doc blocks, p(continue a session), mean output,
    # number of shared system prompts, max blocks
    "conversation": dict(n=12031, doc_blocks=14, p_cont=0.55, out_mean=343, n_roots=40,
                         root_blocks=(1, 6), turn_blocks=(1, 3), max_blocks=96, zipf=1.15),
    "toolagent": dict(n=23608, doc_blocks=6, p_cont=0.45, out_mean=182, n_roots=25,
                      root_blocks=(4, 12), turn_blocks=(1, 3), max_blocks=64, zipf=1.3),
}


def make_synthetic_trace(kind: str = "conversation", seed: int = 0, n: Optional[int] = None,
                         duration_s: float = 3600.0) -> pd.DataFrame:
    """Generate a Mooncake-format trace with realistic prefix structure:
    a few shared system prompts with Zipf popularity, multi-turn sessions whose
    history grows each turn, bursty (time-varying Poisson) arrivals.
    FOR TESTING ONLY - not a substitute for the real traces."""
    p = _SYNTH_PROFILES[kind]
    n = n or p["n"]
    rng = np.random.default_rng(seed)
    next_id = [0]

    def new_ids(k):
        ids = list(range(next_id[0], next_id[0] + k))
        next_id[0] += k
        return ids

    roots = [new_ids(int(rng.integers(p["root_blocks"][0], p["root_blocks"][1] + 1)))
             for _ in range(p["n_roots"])]
    w = 1.0 / np.arange(1, p["n_roots"] + 1) ** p["zipf"]
    w /= w.sum()

    # bursty arrivals: Poisson with a slowly varying rate, rescaled to n events
    base = rng.exponential(1.0, size=n)
    mod = 1.0 + 0.4 * np.sin(np.linspace(0, 6 * np.pi, n) + rng.uniform(0, 6.28))
    gaps = base / mod
    t = np.cumsum(gaps)
    t = t / t[-1] * (duration_s - 1.0)

    sessions: List[list] = []      # active sessions: current block list
    recs = []
    for i in range(n):
        if sessions and rng.random() < p["p_cont"]:
            j = int(rng.integers(max(0, len(sessions) - 300), len(sessions)))   # recent session
            ids = sessions[j] + new_ids(int(rng.integers(p["turn_blocks"][0], p["turn_blocks"][1] + 1)))
            if len(ids) > p["max_blocks"] or rng.random() < 0.12:
                sessions.pop(j)                                                  # session ends
            else:
                sessions[j] = ids
        else:
            root = roots[int(rng.choice(len(roots), p=w))]
            ids = list(root) + new_ids(max(1, int(rng.geometric(1.0 / p["doc_blocks"]))))
            ids = ids[: p["max_blocks"]]
            sessions.append(ids)
        input_len = (len(ids) - 1) * BLOCK_TOKENS + int(rng.integers(1, BLOCK_TOKENS + 1))
        out_len = max(1, int(rng.lognormal(math.log(p["out_mean"]) - 0.5, 1.0)))
        recs.append({"timestamp": int(round(t[i] * 1000)), "input_length": input_len,
                     "output_length": out_len, "hash_ids": tuple(ids)})
    df = pd.DataFrame(recs).sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["t"] = df["timestamp"] / 1000.0
    df["n_blocks"] = df["hash_ids"].apply(len)
    df["req_id"] = np.arange(len(df))
    return df[["req_id", "timestamp", "t", "input_length", "output_length", "n_blocks", "hash_ids"]]


def save_trace_jsonl(df: pd.DataFrame, path: str | os.PathLike) -> None:
    """Write a DataFrame back to Mooncake JSONL format."""
    with open(path, "w") as f:
        for r in df.itertuples(index=False):
            f.write(json.dumps({"timestamp": int(r.timestamp), "input_length": int(r.input_length),
                                "output_length": int(r.output_length),
                                "hash_ids": list(r.hash_ids)}) + "\n")
