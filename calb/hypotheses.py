"""
hypotheses.py - turn experiment results into a verdict for H1-H4.

Each test states its criterion explicitly, so the verdict is reproducible and
you can defend it in the viva. A hypothesis that is NOT supported by the real
data is a valid, reportable result - do not tune parameters to force a 'yes'.

    from calb.hypotheses import evaluate_all
    evaluate_all(edas, e1, e2, e4)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .experiments import aggregate

BASELINES = ["RoundRobin", "LeastLoaded", "Affinity", "BoundedCH"]


def h1(edas: dict, min_reuse=0.30, min_top10=0.30) -> list:
    """H1: a large share of prompt tokens is reusable (>= 30 %) AND reuse is
    concentrated (top-10 routing-key prefixes carry >= 30 % of requests)."""
    rows = []
    for name, e in edas.items():
        mr = e["max_reuse"]["max_token_hit_rate"]
        top10 = e["popularity"]["share"].head(10).sum()
        ok = mr >= min_reuse and top10 >= min_top10
        rows.append({"hypothesis": "H1", "trace": name, "supported": ok,
                     "evidence": f"max reusable tokens {mr*100:.1f}% (need >= {min_reuse*100:.0f}%), "
                                 f"top-10 prefixes {top10*100:.1f}% of requests (need >= {min_top10*100:.0f}%)"})
    return rows


def h2(e1: pd.DataFrame, hit_frac=0.9, imb_margin=0.15) -> list:
    """H2: CALB hit rate >= 90 % of pure affinity's, imbalance <= Least-Loaded
    + 0.15, and the lowest TTFT p95 of all policies (E1, real speed)."""
    agg = aggregate(e1, ["trace", "policy"]).set_index(["trace", "policy"])
    rows = []
    for tr in agg.index.get_level_values(0).unique():
        a = agg.loc[tr]
        c = a.loc["CALB"]
        hit_ok = c["token_hit_rate"] >= hit_frac * a.loc["Affinity", "token_hit_rate"]
        imb_ok = c["load_imbalance"] <= a.loc["LeastLoaded", "load_imbalance"] + imb_margin
        best = a["ttft_p95"].idxmin()
        rows.append({"hypothesis": "H2", "trace": tr, "supported": bool(hit_ok and imb_ok and best == "CALB"),
                     "evidence": f"hit CALB {c['token_hit_rate']*100:.1f}% vs affinity "
                                 f"{a.loc['Affinity','token_hit_rate']*100:.1f}% ({'ok' if hit_ok else 'no'}); "
                                 f"imbalance CALB {c['load_imbalance']:.2f} vs LL "
                                 f"{a.loc['LeastLoaded','load_imbalance']:.2f} ({'ok' if imb_ok else 'no'}); "
                                 f"lowest p95: {best}"})
    return rows


def h3(e2: pd.DataFrame) -> list:
    """H3: CALB's advantage grows with load. Advantage = best baseline p95 /
    CALB p95 at each replay speed; supported if it is larger at the highest
    load than at 1x and the Spearman correlation with speed is positive."""
    agg = aggregate(e2, ["trace", "policy", "replay_speed"], ("ttft_p95",))
    rows = []
    for tr in agg["trace"].unique():
        a = agg[agg["trace"] == tr].pivot(index="replay_speed", columns="policy", values="ttft_p95")
        adv = a[BASELINES].min(axis=1) / a["CALB"]
        rho = pd.Series(adv.values).rank().corr(pd.Series(adv.index.values).rank())
        ok = adv.iloc[-1] > adv.iloc[0] and rho > 0
        rows.append({"hypothesis": "H3", "trace": tr, "supported": bool(ok),
                     "evidence": "advantage (best baseline p95 / CALB p95) by speed: " +
                                 ", ".join(f"{s:g}x: {v:.2f}" for s, v in adv.items()) +
                                 f"; Spearman rho = {rho:.2f}"})
    return rows


def h4(e4: pd.DataFrame, tol=0.10) -> list:
    """H4: no single fixed eps is the best fixed choice at every load, AND the
    adaptive bound is within 10 % of the best variant's TTFT p95 at every load."""
    agg = aggregate(e4, ["trace", "bound", "replay_speed"], ("ttft_p95",))
    rows = []
    for tr in agg["trace"].unique():
        a = agg[agg["trace"] == tr].pivot(index="replay_speed", columns="bound", values="ttft_p95")
        fixed = [c for c in a.columns if c != "adaptive"]
        best_fixed = a[fixed].idxmin(axis=1)
        no_single = best_fixed.nunique() > 1
        rel = a["adaptive"] / a.min(axis=1)
        close = bool((rel <= 1 + tol).all())
        rows.append({"hypothesis": "H4", "trace": tr, "supported": bool(no_single and close),
                     "evidence": "best fixed eps by speed: " +
                                 ", ".join(f"{s:g}x: {b.replace('fixed ','')}" for s, b in best_fixed.items()) +
                                 f" ({'differs' if no_single else 'same everywhere'}); adaptive / best: " +
                                 ", ".join(f"{v:.2f}" for v in rel.values)})
    return rows


def evaluate_all(edas, e1, e2, e4) -> pd.DataFrame:
    df = pd.DataFrame(h1(edas) + h2(e1) + h3(e2) + h4(e4))
    df["verdict"] = np.where(df["supported"], "supported", "NOT supported")
    return df[["hypothesis", "trace", "verdict", "evidence"]]
