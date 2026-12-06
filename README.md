# CALB: Cache-Aware Load Balancing for LLM Serving

Route chatbot requests to GPU servers that already hold their prompt cache, without overloading any server.
Evaluated by replaying real production traffic from the Kimi chatbot (Mooncake traces, FAST 2025) through an
event-driven cluster simulator, against four baselines, in eight experiments.

---

## 1. Folder layout

```
CALB/
├── calb/                    the Python package
│   ├── config.py            every parameter (Appendix A) in one SimConfig dataclass
│   ├── trace.py             download, load, validate traces; replay speed; hot-prefix injection
│   ├── eda.py               Step 2: max reuse, reuse distance, prefix popularity, LRU curve
│   ├── cache.py             block-level LRU KV cache with longest-prefix match (+ stale view for E8)
│   ├── server.py            FIFO prefill lane, decode batch, utilisation accounting
│   ├── policies.py          Round-Robin, Least-Loaded, Affinity, Bounded-load CH, CALB
│   ├── simulator.py         event loop (heapq) + per-request / per-server results
│   ├── metrics.py           TTFT percentiles, SLA, hit rate, imbalance, rolling series
│   ├── checks.py            correctness checks C1-C7, runnable on the real traces
│   ├── experiments.py       E1-E8 (parallel, 3 seeds, CSV output)
│   ├── plots.py             figures F1-F10 + one figure per experiment
│   └── hypotheses.py        verdicts for H1-H4 with explicit criteria
├── notebook.ipynb           the full walkthrough: data → EDA → simulator → checks → E1-E8 → figures → H1-H4
├── app.py                   Streamlit live demo
├── run_experiments.py       command-line alternative to the notebook
├── tests/test_correctness.py   pytest: C1-C7 + unit tests (24 tests)
├── data/                    put the two trace files here (auto-downloaded by the notebook)
├── results/                 created: one CSV per experiment, results table, hypotheses
├── figures/                 created: every figure as PNG (200 dpi, ready for slides/report)
└── requirements.txt
```

## 2. Setup (once)

Python 3.10 or newer.

```bash
cd CALB
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

If you already use Anaconda: `pip install streamlit` is usually the only missing package.

## 3. Get the real data

The notebook downloads the traces automatically on first run. If that fails (no internet, repo moved):

1. Open https://github.com/kvcache-ai/Mooncake → folder `FAST25-release/traces/`
2. Download `conversation_trace.jsonl` and `toolagent_trace.jsonl`
3. Put both in `CALB/data/`

Each line is one request: `{"timestamp": ms, "input_length": tokens, "output_length": tokens, "hash_ids": [one id per 512-token block]}`.

> The package also contains a **synthetic look-alike generator** (`make_synthetic_trace`). It exists only so the tests run
> without the data. The notebook refuses to use it unless you set `ALLOW_SYNTHETIC = True`, and prints a large warning when it
> does. **Never put synthetic numbers in the report.**

## 4. Run everything (Jupyter)

```bash
cd CALB
jupyter notebook notebook.ipynb        # or: jupyter lab
```

Then **Kernel → Restart & Run All**. Settings are in the first code cell:

| Setting | Default | Meaning |
|---|---|---|
| `QUICK` | `False` | `True` = 1 seed and 3 load levels (~2 min) for a first try. Use `False` for the report. |
| `ALLOW_SYNTHETIC` | `False` | testing only |
| `N_JOBS` | `None` | parallel processes (all cores but one). Set `1` if multiprocessing gives trouble. |

Expected run time for the full notebook: about 5–15 minutes (≈ 830 simulations of 12k–24k requests each).

What you get:

* `figures/` — F1 … F10 plus E1 CDF, E5, E6, E7, E8 figures and the worked-example slide
* `results/E1_main.csv … E8_stale_view.csv` — one row per simulation (trace, policy, seed, load, all metrics)
* `results/F10_results_table.csv` — the report's results table
* `results/hypotheses.csv` — H1–H4 verdicts with the numbers behind them

Command-line alternative (same outputs): `python run_experiments.py` (add `--quick` for a fast pass, `--only E2 E4` for a subset).

## 5. Tests

```bash
cd CALB
python -m pytest -q
```

25 tests: C1–C7 from the guide plus unit tests of the cache, hash ring, failure handling, hot-prefix injection and the
decision log. The notebook also re-runs C1–C7 on the real traces (Section 4) and stops if any check fails.

| Check | What it proves |
|---|---|
| C1 one server | all five policies give identical results |
| C2 one server, infinite cache | simulated hit rate equals the EDA maximum exactly |
| C3 conservation | every request finishes once; computed prefill = input − cached |
| C4 cache size 0 | CALB makes exactly the Least-Loaded choices; hit rate 0 |
| C5 hand example | CALB picks S3 (est. TTFT 1.60 / 1.12 / 0.71 s) |
| C6 very low load | Least-Loaded queues ≈ 0 (TTFT ≈ prefill time); CALB reuse ≥ affinity (CALB may wait briefly *by choice* for a cached server) |
| C7 determinism | same seed → identical results |

## 6. Live demo

```bash
cd CALB
streamlit run app.py
```

A browser tab opens. Sidebar: trace, replay speed, servers, cache size, policies, eps_max, and the three stress switches
(**Hot prefix ×3**, **Kill server 3**, **CALB load bound on/off**). Press **Play** to replay the hour minute by minute
(per-server queue bars, rolling TTFT p95, hit rate, metrics table). The **Explain** panel shows, for any request, every
server's cached blocks, queue wait, prefill work, estimated TTFT, whether it was within the bound, and which one CALB chose.

Suggested sequence for the class:
1. conversation, 2× speed, Round-Robin + CALB → Play: compare the TTFT p95 lines.
2. Add Pure affinity and tick *Hot prefix ×3*: watch the hottest server bar.
3. Tick *Kill server 3*: server 3's bar disappears at minute 30.
4. Explain panel: show one decision (same table as the Section 7 slide, but on real traffic).

The first simulation of each setting takes a few seconds; results are cached afterwards.

## 7. Modelling decisions (say these in the viva)

* **Real workload, modelled hardware.** Arrival times, lengths and prefix structure are 100 % real; GPU speed is a stated,
  configurable assumption (10,000 prefill tokens/s, 25 ms + 0.5 ms × batch per decode token, 640 KV blocks per server).
  Conclusions are relative to the baselines; the load sweep effectively covers faster/slower hardware.
* **Exact queue signal.** A FIFO prefill lane's free time is known at enqueue, so `pending = (lane_free_at − now) × R`
  includes the unfinished part of the current request.
* **Cache blocks inserted at enqueue.** With FIFO, every earlier request on a server finishes prefill before a later one
  starts, so its blocks are resident by then (this is why C2 matches the EDA bound exactly).
* **Tail-first eviction.** A request's blocks are inserted in reverse order so its first block is most recently used
  (vLLM frees blocks the same way); the reusable head of a prompt survives longest.
* **Routing key** = first 2 block ids (`AFFINITY_KEY_BLOCKS = 2`). The guide suggests `blocks[0]`, but in the real traces block 0 is a system prompt shared by every request (1 distinct value in conversation, 4 in tool-agent), so a 1-block key routes all traffic to one server. 2 blocks gives 7,373 / 6,554 distinct keys and keeps the real hot prefix (39 % of tool-agent requests). Affinity and Bounded-CH use a
  consistent-hash ring with 100 virtual nodes and a stable blake2b hash (Python's `hash()` is randomised per process).
* **Bounded-load CH** accepts the first server clockwise with `pending ≤ c × mean pending` (c = 1.25); the least-loaded
  server always qualifies, so a server is always found.
* **CALB** evaluates `est_TTFT = pending/R + max(L − 512·matched, 0)/R` on servers with `pending ≤ (1+ε)·max(mean,1)`,
  `ε = ε_max(1 − u)`, `u` = mean busy fraction of all live prefill lanes in the last 30 s. Ties → fewer pending tokens →
  seeded tie-break shared with Least-Loaded (so C4 holds exactly).
* **CALB tie band.** Servers whose estimated TTFT is within one block's prefill time (512/R = 0.05 s) of the best are
  treated as equal, and the least-loaded of them is chosen (`slack_blocks = 1`). Without it, a strict argmin on the real
  traces sends every new request to servers that already hold the shared 1-block system prompt: at low load only 3 of 8
  servers were used, only their caches filled, and the hit rate fell to less than half of affinity's (correctness check
  C6 caught this). `slack_blocks = 0` restores the strict rule.
* **Decode** uses the batch size at the moment a request joins the batch and runs separately from prefill.
* **Failure (E6)**: the server takes no new requests from minute 30; already-queued requests drain; its cache is lost.
  E6 also reports the share of prefixes remapped by the ring (≈ 1/N) versus `hash mod N` (≈ (N−1)/N).
* **Hot prefix (E3)**: during minutes 20–30 every request with the most popular first block is sent 3 times (copies arrive up
  to 1 s later).
* **Timestamp rounding.** The real traces store arrival times on a 3-second grid (1,180 distinct values, up to 47
  requests per value). `get_trace` spreads the k requests of each slot evenly over its 3 s (`T + (i+0.5)/k × 3 s`, file
  order kept, deterministic). Without this, bursts of ~20 simultaneous arrivals create queues even at 0.1× load.
  `get_trace(..., spread=False)` gives the raw times.
* **Replay speed** divides all arrival times (2× = the same hour compressed into 30 minutes).

## 8. Reading the results honestly

`calb/hypotheses.py` applies fixed, stated criteria to the real results and prints *supported* / *NOT supported* with the
evidence. A hypothesis that is not supported is still a valid finding — report it with the numbers and an explanation
(for example: if a fixed ε = 1.0 beats the adaptive bound at high load, the cost model's queue term is already doing the
balancing, and shrinking ε under load throws away cache hits). Don't tune parameters after seeing the real results to
force a "yes".

## 9. Using the package directly

```python
from calb import get_trace, simulate, SimConfig
df = get_trace("conversation", "data")
res = simulate(df, SimConfig(policy="CALB", replay_speed=2.0))
res.summary      # dict: ttft_p50/p95/p99, sla_attainment, token_hit_rate, load_imbalance, ...
res.requests     # one row per request: server, cached/new tokens, queue wait, ttft, e2e
res.samples      # per-server pending work every 5 s (+ CALB's eps and u)
```

## 10. References

1. Karger et al. (1997). Consistent hashing and random trees. STOC.
2. Mirrokni, Thorup, Zadimoghaddam (2018). Consistent hashing with bounded loads. SODA.
3. Mitzenmacher (2001). The power of two choices in randomized load balancing. IEEE TPDS.
4. Kwon et al. (2023). Efficient memory management for LLM serving with PagedAttention (vLLM). SOSP.
5. Zheng et al. (2024). SGLang: efficient execution of structured language model programs.
6. Srivatsa et al. (2024). Preble: efficient distributed prompt scheduling for LLM serving.
7. Qin et al. (2025). Mooncake: a KVCache-centric disaggregated architecture for LLM serving. FAST.
8. Mooncake trace release: github.com/kvcache-ai/Mooncake (FAST25-release).
