"""
app.py - CALB live demo (Streamlit).

Run from the project folder:
    streamlit run app.py

Replays the real Kimi (Mooncake) traffic through the simulated cluster and
plays it back minute by minute. Suggested "wow" sequence for the class:
  1. trace = conversation, speed 2x, policies Round-Robin + CALB -> press Play:
     CALB's rolling TTFT p95 stays low while Round-Robin's climbs.
  2. tick "Hot prefix x3", compare Pure affinity vs CALB -> affinity's hottest
     server bar shoots up during minutes 20-30, CALB spreads the load.
  3. untick "CALB load bound" to see CALB without its bound (cost model only).
  4. tick "Kill server 3" -> its bar disappears at minute 30; watch recovery.
  5. Explain panel: pick a request and show est_TTFT for every server.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from calb.config import POLICIES, POLICY_LABELS, SimConfig          # noqa: E402
from calb.metrics import rolling_hit_rate, rolling_percentile        # noqa: E402
from calb.simulator import simulate                                  # noqa: E402
from calb.trace import TRACE_FILES, get_trace                        # noqa: E402

DATA_DIR = ROOT / "data"
LABEL_TO_POLICY = {v: k for k, v in POLICY_LABELS.items()}

st.set_page_config(page_title="CALB live demo", layout="wide")


# ------------------------------------------------------------------ cached work
@st.cache_data(show_spinner=False)
def load(name: str) -> pd.DataFrame:
    real = (DATA_DIR / TRACE_FILES[name]).exists()
    df = get_trace(name, DATA_DIR, allow_synthetic=True)
    df.attrs["source"] = "real" if real else "synthetic"
    return df


@st.cache_data(show_spinner=False, max_entries=64)
def run(name, policy, speed, n, cache, hot, kill, bound, eps_max):
    df = load(name)
    cfg = SimConfig(policy=policy, replay_speed=speed, n_servers=n, cache_blocks=cache,
                    hot_prefix_mult=3 if hot else 1, fail_server=3 if kill else None,
                    use_load_bound=bound, eps_max=eps_max, record_decisions=(policy == "CALB"))
    res = simulate(df, cfg)
    rq = res.requests
    sm = res.samples.copy()
    sm["minute"] = sm["t"] * speed / 60.0
    ts = rolling_percentile(rq, 95, window_s=60 / speed, step_s=10 / speed)
    ts = ts.merge(rolling_hit_rate(rq, window_s=60 / speed, step_s=10 / speed), on="t", how="left")
    ts["minute"] = ts["t"] * speed / 60.0
    return rq, sm, ts, res.summary, res.decisions


# ------------------------------------------------------------------ sidebar
st.sidebar.title("CALB demo")
trace_name = st.sidebar.selectbox("Trace", ["conversation", "toolagent"])
speed = st.sidebar.slider("Replay speed (x real traffic)", 0.5, 3.0, 2.0, 0.25)
n_servers = st.sidebar.slider("Servers", 4, 16, 8, 1)
cache_blocks = st.sidebar.select_slider("KV cache per server (blocks)", [80, 160, 320, 640, 1280, 2560], 640)
chosen_labels = st.sidebar.multiselect("Policies to compare", [POLICY_LABELS[p] for p in POLICIES],
                                       default=[POLICY_LABELS["RoundRobin"], POLICY_LABELS["CALB"]])
eps_max = st.sidebar.slider("CALB eps_max", 0.0, 2.0, 1.0, 0.1)
st.sidebar.markdown("**Stress buttons**")
hot = st.sidebar.checkbox("Hot prefix x3 (minutes 20-30)")
kill = st.sidebar.checkbox("Kill server 3 (minute 30)")
bound = st.sidebar.checkbox("CALB load bound on", value=True)

policies = [LABEL_TO_POLICY[l] for l in chosen_labels] or ["CALB"]

df = load(trace_name)
st.title("CALB: cache-aware load balancing for LLM serving")
if df.attrs.get("source") != "real":
    st.warning("Real trace file not found in data/ - showing a SYNTHETIC look-alike. "
               "Download the Mooncake traces before presenting (see README).")
st.caption(f"{trace_name} trace: {len(df):,} requests in one hour, replayed at {speed}x on {n_servers} "
           f"servers ({cache_blocks} KV blocks each).")

with st.spinner("Simulating..."):
    runs = {p: run(trace_name, p, speed, n_servers, cache_blocks, hot, kill, bound, eps_max) for p in policies}

# ------------------------------------------------------------------ live view
if "minute" not in st.session_state:
    st.session_state.minute = 60.0
c1, c2 = st.columns([4, 1])
minute = c1.slider("Trace minute", 0.0, 60.0, float(st.session_state.minute), 0.5, key="minute_slider")
play = c2.button("Play")

ph_bars = st.empty()
col_a, col_b = st.columns(2)
ph_ttft = col_a.empty()
ph_hit = col_b.empty()
ph_table = st.empty()


def render(m: float):
    # per-server pending prefill work at minute m
    bars = {}
    for p, (rq, sm, ts, summ, dec) in runs.items():
        row = sm.iloc[(sm["minute"] - m).abs().argmin()]
        bars[POLICY_LABELS[p]] = [row.get(f"pending_{i}", np.nan) / 1000 for i in range(n_servers)]
    bdf = pd.DataFrame(bars, index=[f"S{i}" for i in range(n_servers)]).fillna(0)
    with ph_bars.container():
        st.subheader(f"Pending prefill work per server at minute {m:.1f} (thousand tokens)")
        st.bar_chart(bdf)
    tt = pd.DataFrame({POLICY_LABELS[p]: r[2].set_index("minute")["ttft_p95"] for p, r in runs.items()})
    hr = pd.DataFrame({POLICY_LABELS[p]: r[2].set_index("minute")["hit_rate"] * 100 for p, r in runs.items()})
    with ph_ttft.container():
        st.markdown("**Rolling TTFT p95 (s, 1-min window)**")
        st.line_chart(tt[tt.index <= m])
    with ph_hit.container():
        st.markdown("**Token hit rate (%, 1-min window)**")
        st.line_chart(hr[hr.index <= m])
    rows = []
    for p, (rq, sm, ts, summ, dec) in runs.items():
        sub = rq[rq["t_orig"] / 60 <= m]
        if len(sub) == 0:
            continue
        rows.append({"policy": POLICY_LABELS[p], "requests so far": len(sub),
                     "TTFT p50 (s)": sub["ttft"].quantile(0.5), "TTFT p95 (s)": sub["ttft"].quantile(0.95),
                     "TTFT p99 (s)": sub["ttft"].quantile(0.99),
                     "SLA <= 2 s (%)": (sub["ttft"] <= 2).mean() * 100,
                     "hit rate (%)": sub["cached_tokens"].sum() / sub["input_len"].sum() * 100,
                     "imbalance": (lambda w: w.max() / w.mean() if w.mean() > 0 else 1.0)(
                         sub.groupby("server")["new_tokens"].sum().reindex(range(n_servers), fill_value=0))})
    with ph_table.container():
        st.subheader("Metrics up to this minute")
        if rows:
            st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, use_container_width=True)


if play:
    for m in np.arange(max(minute, 1.0) if minute < 60 else 1.0, 60.01, 1.0):
        render(float(m))
        time.sleep(0.25)
    st.session_state.minute = 60.0
else:
    render(minute)

# ------------------------------------------------------------------ explain panel
st.divider()
st.header("Explain one CALB decision")
if "CALB" not in runs:
    st.info("Add CALB to the compared policies to use this panel.")
else:
    dec = runs["CALB"][4]
    ids = dec["req_id"].unique()
    rid = st.number_input("Request id", min_value=int(ids.min()), max_value=int(ids.max()),
                          value=int(ids[len(ids) // 2]), step=1)
    d = dec[dec["req_id"] == rid].copy()
    if d.empty:
        st.write("No decision recorded for this id.")
    else:
        r0 = d.iloc[0]
        st.markdown(f"Request **{rid}**: {int(r0['input_len']):,} tokens ({int(r0['n_blocks'])} blocks), "
                    f"arrives at {r0['t']:.1f} s.  "
                    + ("eps = %.2f (utilisation u = %.2f)" % (r0["eps"], r0["util"])
                       if r0["util"] is not None and not pd.isna(r0["util"]) else ""))
        show = d[["server", "cached_blocks", "queue_wait_s", "work_s", "est_ttft_s", "allowed", "chosen"]].copy()
        show["server"] = "S" + show["server"].astype(str)
        st.dataframe(show.round(3), hide_index=True, use_container_width=True)
        st.bar_chart(show.set_index("server")[["queue_wait_s", "work_s"]])
        ch = show[show["chosen"]].iloc[0]
        st.success(f"CALB picks {ch['server']}: estimated TTFT {ch['est_ttft_s']:.3f} s "
                   f"= queue wait {ch['queue_wait_s']:.3f} s + prefill of uncached part {ch['work_s']:.3f} s.")

st.divider()
st.subheader("Full-run summary")
st.dataframe(pd.DataFrame({POLICY_LABELS[p]: r[3] for p, r in runs.items()}).T[
    ["ttft_p50", "ttft_p95", "ttft_p99", "sla_attainment", "token_hit_rate", "load_imbalance", "throughput_rps"]
].round(3), use_container_width=True)
