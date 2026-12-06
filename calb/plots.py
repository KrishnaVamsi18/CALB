"""
plots.py - every figure of Section 12 (F1-F10) plus one figure per experiment.

Each function returns a matplotlib Figure and, if `save` is a path, writes a
PNG (200 dpi) there. Colours: one fixed colour per policy everywhere (CALB is
always blue), validated colour-blind-safe categorical palette, thin marks,
recessive grid, legend + direct labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import POLICIES, POLICY_LABELS, SimConfig
from .experiments import aggregate

# fixed colour per entity (never by rank)
POLICY_COLORS = {
    "CALB": "#2a78d6",        # blue   - ours
    "RoundRobin": "#eb6834",  # orange
    "LeastLoaded": "#1baf7a", # aqua
    "Affinity": "#e34948",    # red
    "BoundedCH": "#6250d6",   # violet
}
TRACE_COLORS = {"conversation": "#2a78d6", "toolagent": "#eb6834"}
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
GRAY = "#8a8985"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelcolor": TEXT, "axes.edgecolor": GRAY, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 6, "axes.axisbelow": True,
    })


set_style()


def _save(fig, save):
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save)
    return fig


def _label(p):
    return POLICY_LABELS.get(p, p)


# ============================================================ F1
def fig_cache_hit_miss(save=None, blocks=20, cached=18, rate=10_000, block_tokens=512):
    """F1: the same request, cache miss vs cache hit."""
    total = blocks * block_tokens
    miss = total / rate
    hit_new = (blocks - cached) * block_tokens / rate
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    ax.barh(1, miss, color="#e34948", height=0.5)
    ax.barh(0, hit_new, color="#1baf7a", height=0.5)
    ax.barh(0, miss - hit_new, left=hit_new, color="none", edgecolor="#2a78d6", hatch="//", height=0.5)
    ax.text(miss / 2, 1, f"prefill {total:,} tokens = {miss:.2f} s", ha="center", va="center", color="white",
            fontweight="bold")
    ax.text(hit_new + (miss - hit_new) / 2, 0, f"skipped: {cached} blocks already in KV cache",
            ha="center", va="center", color=TEXT, bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.text(0, 0.33, f"prefill {(blocks-cached)*block_tokens:,} tokens = {hit_new:.2f} s",
            color=TEXT, fontsize=9, va="bottom")
    ax.set_yticks([0, 1], [f"Cache HIT\n({cached}/{blocks} blocks cached)", "Cache MISS"])
    ax.set_xlabel(f"time to first token (s)   [prompt = {blocks} blocks x {block_tokens} tokens, "
                  f"prefill {rate:,} tokens/s]")
    ax.grid(axis="y", visible=False)
    ax.set_title("F1. Why routing matters: same request, with and without its prefix cached", loc="left")
    return _save(fig, save)


# ============================================================ Worked example
def fig_worked_example(save=None):
    """Figure 3 / Section 7: est_TTFT for three servers; CALB picks S3."""
    rows = [("S1: 18 blocks cached,\nlong queue", 1.50, 2), ("S2: nothing cached,\nshort queue", 0.10, 20),
            ("S3: 10 blocks cached,\nshort queue", 0.20, 10)]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for y, (lab, wait, todo) in enumerate(rows[::-1]):
        work = todo * 512 / 10_000
        ax.barh(y, wait, color=GRAY, height=0.55, label="queue wait" if y == 0 else None)
        ax.barh(y, work, left=wait, color="#2a78d6", height=0.55, label="prefill of uncached part" if y == 0 else None)
        txt = f"{wait+work:.2f} s" + ("   <- CALB picks S3" if lab.startswith("S3") else "")
        ax.text(wait + work + 0.03, y, txt, va="center", fontweight="bold" if lab.startswith("S3") else None)
    ax.set_yticks(range(3), [r[0] for r in rows[::-1]])
    ax.set_xlabel("estimated time to first token (s)")
    ax.set_xlim(0, 2.6)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title("Worked example: affinity picks S1, Least-Loaded picks S2, CALB picks S3", loc="left")
    return _save(fig, save)


# ============================================================ F2
def fig_arrivals_lengths(edas: Dict[str, dict], save=None):
    """F2: arrival rate over time and input / output length histograms."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for name, e in edas.items():
        c = TRACE_COLORS.get(name, GRAY)
        a = e["arrivals"]
        axes[0].plot(a["t"] / 60, a["rps"].rolling(6, min_periods=1).mean(), color=c, lw=1.5, label=name)
        df_in = e["input_lengths"]
        axes[1].hist(df_in / 1000, bins=60, color=c, alpha=0.55, label=name)
        axes[2].hist(e["output_lengths"], bins=np.logspace(0, np.log10(max(e["output_lengths"].max(), 10)), 50),
                     color=c, alpha=0.55, label=name)
    axes[0].set(xlabel="minute", ylabel="requests / s (1-min avg)", title="Arrival rate")
    axes[1].set(xlabel="input length (thousand tokens)", ylabel="requests", title="Prompt (input) length")
    axes[2].set(xlabel="output length (tokens, log)", ylabel="requests", title="Output length", xscale="log")
    for ax in axes:
        ax.legend()
    fig.suptitle("F2. Workload: arrivals and request lengths", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


# ============================================================ F3
def fig_reuse_popularity(edas: Dict[str, dict], save=None):
    """F3: maximum possible reuse and prefix popularity (rank-frequency, log-log)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    names = list(edas)
    vals = [edas[n]["max_reuse"]["max_token_hit_rate"] * 100 for n in names]
    bars = axes[0].bar(names, vals, color=[TRACE_COLORS.get(n, GRAY) for n in names], width=0.5)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
    axes[0].set(ylim=(0, 100), ylabel="% of prompt tokens", title="Maximum reusable prompt tokens")
    for n in names:
        p = edas[n]["popularity"]
        top = p["share"].iloc[0] * 100
        axes[1].loglog(p["rank"], p["count"], color=TRACE_COLORS.get(n, GRAY), lw=1.5,
                       label=f"{n} (top prefix = {top:.1f}% of requests)")
    k = next(iter(edas.values())).get("key_blocks", 1)
    axes[1].set(xlabel="prefix rank (log)", ylabel=f"requests with this first-{k}-block key (log)",
                title="Prefix popularity (rank-frequency)")
    axes[1].legend()
    fig.suptitle("F3. The opportunity (RQ1): reusable prompt tokens and prefix popularity",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


# ============================================================ F4
def fig_reuse_distance(edas: Dict[str, dict], save=None, cluster_cache_blocks=8 * 640):
    """F4: reuse-distance CDF and hit rate of one shared LRU cache vs its size."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for n, e in edas.items():
        c = TRACE_COLORS.get(n, GRAY)
        d = np.sort(e["reuse_distances"])
        if len(d):
            d = np.maximum(d, 1e-3)
            axes[0].plot(d, np.arange(1, len(d) + 1) / len(d), color=c, label=n)
        lc = e["lru_curve"]
        axes[1].plot(lc["cache_blocks"], lc["token_hit_rate"] * 100, marker="o", color=c, label=f"{n}: one LRU cache")
        axes[1].axhline(e["max_reuse"]["max_token_hit_rate"] * 100, color=c, ls="--", lw=1)
    axes[0].set(xscale="log", xlabel="seconds since the block was last used (log)", ylabel="fraction of reused blocks",
                title="Reuse distance (CDF)")
    for x, lab in ((60, "1 min"), (600, "10 min")):
        axes[0].axvline(x, color=GRAY, lw=0.8, ls=":")
        axes[0].text(x, 0.03, f" {lab}", color=MUTED, fontsize=8)
    axes[1].axvline(cluster_cache_blocks, color=GRAY, lw=0.8, ls=":")
    axes[1].text(cluster_cache_blocks, 3, "8 servers x 640 ", color=MUTED, fontsize=8, ha="right")
    axes[1].set(xscale="log", xlabel="cache capacity (blocks, log)", ylabel="token hit rate (%)", ylim=(0, 100),
                title="Hit rate of a single shared LRU cache (dashed = infinite)")
    axes[0].legend(); axes[1].legend(loc="upper left")
    fig.suptitle("F4. How much cache memory is needed", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


# ============================================================ F5
def fig_ttft_vs_load(e2: pd.DataFrame, metric="ttft_p95", save=None, sla=2.0):
    """F5 (main result): TTFT p95 vs load, one line per policy, min-max band over seeds."""
    agg = aggregate(e2, ["trace", "policy", "replay_speed"], (metric,))
    traces = list(dict.fromkeys(agg["trace"]))
    fig, axes = plt.subplots(1, len(traces), figsize=(6.5 * len(traces), 4.2), squeeze=False)
    for ax, tr in zip(axes[0], traces):
        sub = agg[agg["trace"] == tr]
        for p in POLICIES:
            s = sub[sub["policy"] == p].sort_values("replay_speed")
            if s.empty:
                continue
            c = POLICY_COLORS[p]
            ax.plot(s["replay_speed"], s[metric], marker="o", color=c, label=_label(p),
                    lw=2.6 if p == "CALB" else 1.8, zorder=3 if p == "CALB" else 2)
            ax.fill_between(s["replay_speed"], s[f"{metric}_min"], s[f"{metric}_max"], color=c, alpha=0.12, lw=0)
        ax.axhline(sla, color=GRAY, ls="--", lw=1)
        ax.text(sub["replay_speed"].max(), sla * 1.08, f"SLA {sla:.0f} s", color=MUTED, fontsize=8, ha="right")
        ax.set(yscale="log", xlabel="replay speed (x real traffic)  ->  higher load",
               ylabel=f"TTFT {metric.split('_')[1]} (s, log)", title=f"{tr} trace")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"F5. TTFT {metric.split('_')[1]} vs load (mean of seeds, band = min-max)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


# ============================================================ F6
def fig_hit_rate(e1: pd.DataFrame, max_hit: Dict[str, float], save=None):
    """F6: token hit rate per policy, with the EDA maximum as a dashed line."""
    agg = aggregate(e1, ["trace", "policy"], ("token_hit_rate",))
    traces = list(dict.fromkeys(agg["trace"]))
    fig, axes = plt.subplots(1, len(traces), figsize=(6.2 * len(traces), 3.8), squeeze=False)
    for ax, tr in zip(axes[0], traces):
        sub = agg[agg["trace"] == tr].set_index("policy").reindex(POLICIES)
        x = np.arange(len(POLICIES))
        ax.bar(x, sub["token_hit_rate"] * 100, color=[POLICY_COLORS[p] for p in POLICIES], width=0.62)
        for xi, v in zip(x, sub["token_hit_rate"] * 100):
            ax.text(xi, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9)
        m = max_hit.get(tr)
        if m is not None:
            ax.axhline(m * 100, color=TEXT, ls="--", lw=1)
            ax.text(len(POLICIES) - 0.5, m * 100 + 1.5, f"EDA maximum {m*100:.1f}%", ha="right", fontsize=8)
        ax.set_xticks(x, [_label(p) for p in POLICIES], rotation=15)
        ax.set(ylim=(0, 100), ylabel="token hit rate (%)", title=f"{tr} trace (replay 1x)")
        ax.grid(axis="x", visible=False)
    fig.suptitle("F6. How close each policy gets to the maximum possible cache reuse", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


# ============================================================ F7
def fig_server_load(server_tables: Dict[str, pd.DataFrame], save=None, title_suffix=""):
    """F7: per-server prefill work (normalised to the mean) for several policies."""
    pols = [p for p in POLICIES if p in server_tables]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    n = len(server_tables[pols[0]])
    w = 0.8 / len(pols)
    for j, p in enumerate(pols):
        sv = server_tables[p]
        work = sv["prefill_tokens"].to_numpy(dtype=float)
        ax.bar(np.arange(n) + (j - (len(pols) - 1) / 2) * w, work / work.mean(), width=w * 0.9,
               color=POLICY_COLORS[p], label=f"{_label(p)} (max/mean {work.max()/work.mean():.2f})")
    ax.axhline(1, color=GRAY, ls="--", lw=1)
    ax.set_xticks(range(n), [f"S{i}" for i in range(n)])
    ax.set(ylabel="prefill work / cluster mean", title=f"F7. Per-server load: hot spots vs balance{title_suffix}")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, ncol=2)
    return _save(fig, save)


# ============================================================ F8
def fig_burst_timeseries(ts: dict, trace: str, save=None, window=(20, 30),
                         policies=("LeastLoaded", "Affinity", "BoundedCH", "CALB")):
    """F8: rolling TTFT p95 over time during the hot-prefix burst (shaded)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for p in policies:
        r = ts.get((trace, p, True))
        if r is None:
            continue
        d = r["timeseries"]
        axes[0].plot(d["minute"], d["ttft_p95"], color=POLICY_COLORS[p], lw=1.6, label=_label(p))
        smp = r["samples"]
        pend_cols = [c for c in smp.columns if c.startswith("pending_")]
        speed = r["row"]["replay_speed"]
        hottest = smp[pend_cols].max(axis=1).rolling(12, min_periods=1).mean() / 1000   # 1-min smoothing
        axes[1].plot(smp["t"] * speed / 60, hottest, color=POLICY_COLORS[p], lw=1.4,
                     label=_label(p))
    for ax in axes:
        ax.axvspan(*window, color="#eda100", alpha=0.12, lw=0)
        ax.text(window[0], 0.98, " hot prefix x3", transform=ax.get_xaxis_transform(), va="top", fontsize=8,
                color=MUTED)
        ax.set_xlabel("minute of trace")
        ax.legend(fontsize=8)
    axes[0].set(yscale="log", ylabel="TTFT p95, 60-s window (s, log)", title=f"{trace}: tail latency")
    axes[1].set(yscale="symlog", ylabel="most-loaded server: pending prefill\n(thousand tokens, 1-min mean)",
                title=f"{trace}: hottest server queue")
    fig.suptitle("F8. Hot-prefix burst (shaded): tail latency and the hottest server's queue", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


# ============================================================ F9
def fig_eps(e4: pd.DataFrame, save=None, metric="ttft_p95"):
    """F9: adaptive vs fixed eps across loads."""
    agg = aggregate(e4, ["trace", "bound", "replay_speed"], (metric,))
    traces = list(dict.fromkeys(agg["trace"]))
    bounds = list(dict.fromkeys(agg["bound"]))
    seq = ["#a8c8f0", "#6fa3e3", "#3b7fd0", "#1f5aa3"]   # fixed eps: one hue light->dark
    fig, axes = plt.subplots(1, len(traces), figsize=(6.5 * len(traces), 4), squeeze=False)
    for ax, tr in zip(axes[0], traces):
        sub = agg[agg["trace"] == tr]
        # normalise by the best variant at each load -> 1.0 = best
        best = sub.groupby("replay_speed")[metric].transform("min")
        sub = sub.assign(rel=sub[metric] / best)
        k = 0
        for b in bounds:
            s = sub[sub["bound"] == b].sort_values("replay_speed")
            if b == "adaptive":
                ax.plot(s["replay_speed"], s["rel"], color="#eb6834", lw=2.8, marker="o", label="adaptive eps (CALB)",
                        zorder=4)
            else:
                ax.plot(s["replay_speed"], s["rel"], color=seq[k % len(seq)], lw=1.6, marker="s", ms=5,
                        label=b.replace("fixed", "fixed eps ="))
                k += 1
        ax.axhline(1, color=GRAY, ls="--", lw=1)
        ax.set(xlabel="replay speed (x real traffic)", ylabel=f"TTFT {metric.split('_')[1]} / best variant at that load",
               title=f"{tr} trace")
        ax.legend(fontsize=8)
    fig.suptitle("F9. Adaptive vs fixed load bound across loads (1.0 = best variant at that load)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


# ============================================================ F10
def results_table(e1: pd.DataFrame) -> pd.DataFrame:
    """F10: results table (mean over seeds) for both traces."""
    agg = aggregate(e1, ["trace", "policy"])
    agg["policy"] = pd.Categorical(agg["policy"], POLICIES, ordered=True)
    agg = agg.sort_values(["trace", "policy"])
    t = pd.DataFrame({
        "Trace": agg["trace"], "Policy": agg["policy"].map(_label),
        "TTFT p50 (s)": agg["ttft_p50"].round(3), "TTFT p95 (s)": agg["ttft_p95"].round(3),
        "TTFT p99 (s)": agg["ttft_p99"].round(3),
        "SLA <= 2 s (%)": (agg["sla_attainment"] * 100).round(1),
        "Hit rate (%)": (agg["token_hit_rate"] * 100).round(1),
        "Imbalance": agg["load_imbalance"].round(2),
    })
    return t.reset_index(drop=True)


def fig_results_table(table: pd.DataFrame, save=None, title="F10. Results (E1, replay 1x, mean of 3 seeds)"):
    fig, ax = plt.subplots(figsize=(11, 0.42 * (len(table) + 2)))
    ax.axis("off")
    tb = ax.table(cellText=table.values, colLabels=table.columns, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.35)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor("#2a78d6"); cell.set_text_props(color="white", fontweight="bold")
        elif "CALB" in str(table.iloc[r - 1]["Policy"]):
            cell.set_facecolor("#e3eefb"); cell.set_text_props(fontweight="bold")
    ax.set_title(title, loc="left", fontweight="bold")
    return _save(fig, save)


# ============================================================ extra figures
def fig_ttft_cdf(ttft: dict, trace: str, save=None):
    """E1 detail: CDF of TTFT per policy (log x)."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for p in POLICIES:
        v = ttft.get((trace, p))
        if v is None:
            continue
        v = np.sort(np.maximum(v, 1e-3))
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=POLICY_COLORS[p], label=_label(p),
                lw=2.6 if p == "CALB" else 1.6)
    ax.axvline(2, color=GRAY, ls="--", lw=1)
    ax.set(xscale="log", xlabel="TTFT (s, log)", ylabel="fraction of requests", ylim=(0, 1.01),
           title=f"E1. TTFT distribution, {trace} trace (seed 1)")
    ax.legend(fontsize=8)
    return _save(fig, save)


def fig_cache_size(e5: pd.DataFrame, max_hit: Dict[str, float], save=None):
    """E5: hit rate and TTFT p95 vs cache size per server."""
    agg = aggregate(e5, ["trace", "policy", "cache_blocks"], ("token_hit_rate", "ttft_p95"))
    traces = list(dict.fromkeys(agg["trace"]))
    fig, axes = plt.subplots(2, len(traces), figsize=(6.5 * len(traces), 7), squeeze=False)
    for j, tr in enumerate(traces):
        sub = agg[agg["trace"] == tr]
        for p in POLICIES:
            s = sub[sub["policy"] == p].sort_values("cache_blocks")
            axes[0, j].plot(s["cache_blocks"], s["token_hit_rate"] * 100, marker="o", color=POLICY_COLORS[p],
                            label=_label(p))
            axes[1, j].plot(s["cache_blocks"], s["ttft_p95"], marker="o", color=POLICY_COLORS[p], label=_label(p))
        if tr in max_hit:
            axes[0, j].axhline(max_hit[tr] * 100, color=TEXT, ls="--", lw=1)
            axes[0, j].text(sub["cache_blocks"].min(), max_hit[tr] * 100 + 1.5, "EDA maximum", fontsize=8)
        axes[0, j].set(xscale="log", ylabel="token hit rate (%)", ylim=(0, 100), title=f"{tr} trace")
        axes[1, j].set(xscale="log", yscale="log", xlabel="KV cache per server (blocks, log)", ylabel="TTFT p95 (s)")
        ticks = sorted(sub["cache_blocks"].unique())
        for a in axes[:, j]:
            a.set_xticks(ticks, [str(int(t)) for t in ticks])
            a.minorticks_off()
        axes[0, j].legend(fontsize=8, loc="lower right")
    fig.suptitle("E5. Cache size: hit rate vs the EDA maximum", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


def fig_failure(ts: dict, trace: str, save=None, fail_minute=30):
    """E6: rolling TTFT p95 and hit rate around a server failure."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for p in POLICIES:
        d = ts.get((trace, p, True))
        if d is None:
            continue
        axes[0].plot(d["minute"], d["ttft_p95"], color=POLICY_COLORS[p], lw=1.5, label=_label(p))
        axes[1].plot(d["minute"], d["hit_rate"] * 100, color=POLICY_COLORS[p], lw=1.5, label=_label(p))
    for ax in axes:
        ax.axvline(fail_minute, color="#e34948", ls="--", lw=1)
        ax.text(fail_minute, 0.98, " server 3 fails", transform=ax.get_xaxis_transform(), va="top", fontsize=8,
                color=MUTED)
        ax.set_xlabel("minute of trace")
        ax.legend(fontsize=8)
    axes[0].set(yscale="log", ylabel="TTFT p95, 60-s window (s, log)", title=f"{trace}: tail latency")
    axes[1].set(ylabel="token hit rate, 60-s window (%)", title=f"{trace}: cache reuse")
    fig.suptitle("E6. Server failure: recovery of TTFT and cache reuse", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


def fig_cluster_size(e7: pd.DataFrame, save=None, metric="ttft_p95"):
    """E7: TTFT p95 vs cluster size at constant per-server utilisation."""
    agg = aggregate(e7, ["trace", "policy", "n_servers"], (metric, "token_hit_rate"))
    traces = list(dict.fromkeys(agg["trace"]))
    fig, axes = plt.subplots(1, len(traces), figsize=(6.5 * len(traces), 4), squeeze=False)
    for ax, tr in zip(axes[0], traces):
        sub = agg[agg["trace"] == tr]
        for p in POLICIES:
            s = sub[sub["policy"] == p].sort_values("n_servers")
            ax.plot(s["n_servers"], s[metric], marker="o", color=POLICY_COLORS[p], label=_label(p),
                    lw=2.6 if p == "CALB" else 1.6)
        ax.set(xscale="log", yscale="log", xlabel="servers N (load scaled with N)", ylabel="TTFT p95 (s, log)",
               title=f"{tr} trace")
        ns = sorted(sub["n_servers"].unique())
        ax.set_xticks(ns, [str(int(n)) for n in ns]); ax.minorticks_off()
        ax.legend(fontsize=8)
    fig.suptitle("E7. Scalability: cluster size at constant utilisation", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)


def fig_stale(e8: pd.DataFrame, save=None, metric="ttft_p95"):
    """E8: CALB with an exact vs stale cache view (and BoundedCH for reference)."""
    agg = aggregate(e8, ["trace", "cache_blocks", "variant", "replay_speed"], (metric, "token_hit_rate"))
    traces = list(dict.fromkeys(agg["trace"]))
    sizes = sorted(agg["cache_blocks"].unique())
    style = {"CALB exact": ("#2a78d6", "-"), "CALB stale": ("#2a78d6", "--"), "BoundedCH": (POLICY_COLORS["BoundedCH"], "-")}
    fig, axes = plt.subplots(len(sizes), len(traces), figsize=(6.5 * len(traces), 3.6 * len(sizes)), squeeze=False)
    for i, c in enumerate(sizes):
        for j, tr in enumerate(traces):
            ax = axes[i, j]
            sub = agg[(agg["trace"] == tr) & (agg["cache_blocks"] == c)]
            for v, (col, ls) in style.items():
                s = sub[sub["variant"] == v].sort_values("replay_speed")
                ax.plot(s["replay_speed"], s[metric], color=col, ls=ls, marker="o", label=v)
            ax.set(yscale="log", xlabel="replay speed", ylabel="TTFT p95 (s, log)",
                   title=f"{tr}, cache {int(c)} blocks/server")
            ax.legend(fontsize=8)
    fig.suptitle("E8. Robustness to a stale router view (evictions not visible)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, save)
