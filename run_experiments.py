"""
Command-line alternative to the notebook: runs checks, EDA figures, E1-E8,
all figures and the hypothesis table.

    python run_experiments.py                 # full run (3 seeds)
    python run_experiments.py --quick         # 1 seed, 3 load levels
    python run_experiments.py --only E2 E4    # selected experiments
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calb import experiments as X, plots, eda                       # noqa: E402
from calb.checks import run_checks                                  # noqa: E402
from calb.hypotheses import evaluate_all                            # noqa: E402
from calb.trace import TRACE_FILES, get_trace, download_traces      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="e.g. E1 E2")
    ap.add_argument("--allow-synthetic", action="store_true", help="TESTING ONLY")
    a = ap.parse_args()

    seeds = [1] if a.quick else [1, 2, 3]
    speeds = [1.0, 2.0, 3.0] if a.quick else [1.0, 1.5, 2.0, 2.5, 3.0]
    fig = lambda n: str(Path(a.figures) / n)
    Path(a.figures).mkdir(exist_ok=True)

    missing = [n for n, f in TRACE_FILES.items() if not (Path(a.data) / f).exists()]
    if missing:
        try:
            download_traces(a.data, names=missing)
        except Exception as e:
            print("download failed:", e)
            if not a.allow_synthetic:
                sys.exit(1)
    traces = {n: get_trace(n, a.data, allow_synthetic=a.allow_synthetic) for n in TRACE_FILES}
    for n, df in traces.items():
        print(f"=== checks: {n} ===")
        if not run_checks(df, 3000)["passed"].all():
            sys.exit("correctness check failed")

    edas = {n: eda.run_eda(df, n) for n, df in traces.items()}
    max_hit = {n: e["max_reuse"]["max_token_hit_rate"] for n, e in edas.items()}
    plots.fig_cache_hit_miss(fig("F1_cache_hit_vs_miss.png"))
    plots.fig_worked_example(fig("Fig3_worked_example.png"))
    plots.fig_arrivals_lengths(edas, fig("F2_arrivals_lengths.png"))
    plots.fig_reuse_popularity(edas, fig("F3_reuse_popularity.png"))
    plots.fig_reuse_distance(edas, fig("F4_reuse_distance.png"))

    want = lambda e: a.only is None or e in a.only
    kw = dict(seeds=seeds, n_jobs=a.jobs, out_dir=a.results)
    t0 = time.time()
    e1 = e2 = e4 = None
    if want("E1"):
        e1, ttft = X.run_e1(traces, **kw)
        t = plots.results_table(e1); print(t.to_string())
        t.to_csv(Path(a.results) / "F10_results_table.csv", index=False)
        plots.fig_results_table(t, fig("F10_results_table.png"))
        plots.fig_hit_rate(e1, max_hit, fig("F6_hit_rate.png"))
        for n in traces:
            plots.fig_ttft_cdf(ttft, n, fig(f"E1_ttft_cdf_{n}.png"))
    if want("E2"):
        e2 = X.run_e2(traces, speeds=speeds, **kw)
        plots.fig_ttft_vs_load(e2, "ttft_p95", fig("F5_ttft_p95_vs_load.png"))
        plots.fig_ttft_vs_load(e2, "ttft_p50", fig("F5b_ttft_p50_vs_load.png"))
    if want("E3"):
        e3, runs, info = X.run_e3(traces, **kw)
        for n in traces:
            plots.fig_server_load({p: runs[(n, p, True)]["servers"] for p in ("LeastLoaded", "Affinity", "BoundedCH", "CALB")},
                                  fig(f"F7_server_load_{n}.png"), f" ({n}, burst run)")
            plots.fig_burst_timeseries(runs, n, fig(f"F8_burst_{n}.png"))
    if want("E4"):
        e4 = X.run_e4(traces, speeds=speeds, **kw)
        plots.fig_eps(e4, fig("F9_adaptive_vs_fixed.png"))
    if want("E5"):
        plots.fig_cache_size(X.run_e5(traces, **kw), max_hit, fig("E5_cache_size.png"))
    if want("E6"):
        e6, ts, remap = X.run_e6(traces, **kw)
        print(remap.to_string())
        for n in traces:
            plots.fig_failure(ts, n, fig(f"E6_failure_{n}.png"))
    if want("E7"):
        plots.fig_cluster_size(X.run_e7(traces, **kw), fig("E7_cluster_size.png"))
    if want("E8"):
        plots.fig_stale(X.run_e8(traces, speeds=speeds, **kw), fig("E8_stale_view.png"))
    if e1 is not None and e2 is not None and e4 is not None:
        v = evaluate_all(edas, e1, e2, e4)
        v.to_csv(Path(a.results) / "hypotheses.csv", index=False)
        print(v.to_string())
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
