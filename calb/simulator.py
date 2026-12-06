"""
simulator.py - event-driven cluster simulator that replays a trace.

Events (processed in time order with heapq):
    ARRIVAL       router picks a server; cached/new tokens computed; prefill queued
    PREFILL_DONE  TTFT recorded; request joins the decode batch (or waits for a slot)
    DECODE_DONE   end-to-end latency recorded; next waiting request starts decoding
    FAIL          (E6) a server is removed from routing

Per-request timeline on server s (Section 5 of the guide):
    1 match   cached = longest prefix of the request's blocks in s's cache
    2 work    new_tokens = input_length - 512*cached   (>= 0)
    3 queue   wait = pending_prefill_tokens(s) / R
    4 prefill duration = new_tokens / R ; TTFT = wait + duration
    5 cache   all blocks inserted as most recently used, LRU eviction
    6 decode  output_length * (25 ms + 0.5 ms * batch size)
    7 e2e     finish time - arrival time

Decode model: per-token time is fixed when the request joins the batch, using
the batch size at that moment (incl. itself). Decode runs on its own resources
and does not delay prefill (stated simplification; TTFT is the main metric).

Server failure (E6): from fail_time on, the server receives no new requests.
Requests already queued on it are drained (graceful removal). Its cache is
gone for all future routing.

Usage
    from calb.simulator import simulate
    res = simulate(trace_df, SimConfig(policy="CALB", replay_speed=2.0))
    res.summary          # dict of metrics
    res.requests         # per-request DataFrame
    res.samples          # per-server load time series (every sample_dt_s)
"""
from __future__ import annotations

import heapq
import time as _time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import SimConfig
from .metrics import summarize
from .policies import make_policy
from .server import Server
from .trace import prepare_trace

# event priorities at equal times: completions first, then failures, then arrivals
_DECODE_DONE, _PREFILL_DONE, _FAIL = 0, 1, 2


class Request:
    __slots__ = ("idx", "req_id", "t", "t_orig", "input_len", "output_len", "hash_ids", "injected",
                 "server", "cached_blocks", "cached_tokens", "new_tokens", "prefill_start",
                 "prefill_end", "decode_start", "finish")

    def __init__(self, idx, req_id, t, t_orig, input_len, output_len, hash_ids, injected):
        self.idx = idx
        self.req_id = req_id
        self.t = t
        self.t_orig = t_orig
        self.input_len = input_len
        self.output_len = output_len
        self.hash_ids = hash_ids
        self.injected = injected
        self.server = -1
        self.cached_blocks = 0
        self.cached_tokens = 0
        self.new_tokens = 0
        self.prefill_start = np.nan
        self.prefill_end = np.nan
        self.decode_start = np.nan
        self.finish = np.nan


@dataclass
class SimResult:
    cfg: SimConfig
    requests: pd.DataFrame
    samples: pd.DataFrame
    servers: pd.DataFrame
    summary: Dict[str, float]
    decisions: Optional[pd.DataFrame] = None
    wall_time_s: float = 0.0

    def __repr__(self):
        s = self.summary
        return (f"SimResult({self.cfg.policy}, speed={self.cfg.replay_speed}, N={self.cfg.n_servers}: "
                f"TTFT p50={s['ttft_p50']:.3f}s p95={s['ttft_p95']:.3f}s p99={s['ttft_p99']:.3f}s, "
                f"hit={s['token_hit_rate']:.3f}, imbalance={s['load_imbalance']:.2f})")


class Simulator:
    def __init__(self, trace: pd.DataFrame, cfg: SimConfig):
        cfg.validate()
        self.cfg = cfg
        self.trace = prepare_trace(trace, cfg)
        self.servers = [Server(i, cfg.prefill_rate, cfg.cache_blocks, stale_view=(cfg.router_view == "stale"))
                        for i in range(cfg.n_servers)]
        self.live = list(self.servers)
        self.policy = make_policy(cfg)
        self.record_decisions = cfg.record_decisions and cfg.policy == "CALB"
        self._decisions: List[dict] = []
        self.heap: list = []
        self._seq = 0

    # ---------------------------------------------------------- used by CALB
    def utilisation(self, now: float) -> float:
        """Mean busy fraction of all live prefill lanes over the last window."""
        w = self.cfg.util_window_s
        span = min(w, now)
        if span <= 0:
            return 0.0
        busy = sum(s.busy_in_window(now, w) for s in self.live)
        u = busy / (span * len(self.live))
        return 0.0 if u < 0 else (1.0 if u > 1 else u)

    def log_decision(self, req, servers, pend, matched, est, allowed, chosen, eps, util):
        allowed_set = set(allowed)
        for i, s in enumerate(servers):
            self._decisions.append({
                "req_id": req.req_id, "t": req.t, "server": s.sid, "input_len": req.input_len,
                "n_blocks": len(req.hash_ids), "cached_blocks": matched[i],
                "queue_wait_s": pend[i] / self.cfg.prefill_rate,
                "work_s": max(req.input_len - matched[i] * self.cfg.block_tokens, 0) / self.cfg.prefill_rate,
                "est_ttft_s": est[i], "allowed": i in allowed_set, "chosen": s is chosen,
                "eps": eps, "util": util,
            })

    # ---------------------------------------------------------- event helpers
    def _push(self, t, prio, kind_payload):
        self._seq += 1
        heapq.heappush(self.heap, (t, prio, self._seq, kind_payload))

    def _start_decode(self, req: Request, srv: Server, now: float):
        srv.decode_active += 1
        per_tok_s = (self.cfg.decode_base_ms + self.cfg.decode_per_req_ms * srv.decode_active) / 1000.0
        req.decode_start = now
        self._push(now + req.output_len * per_tok_s, _DECODE_DONE, (req, srv))

    def _handle(self, ev):
        t, prio, _, (req, srv) = ev
        if prio == _PREFILL_DONE:
            if srv.decode_active < self.cfg.max_decode_batch:
                self._start_decode(req, srv, t)
            else:
                srv.decode_queue.append(req)
        elif prio == _DECODE_DONE:
            req.finish = t
            srv.decode_active -= 1
            if srv.decode_queue:
                self._start_decode(srv.decode_queue.popleft(), srv, t)
        elif prio == _FAIL:
            srv.alive = False
            srv.cache.clear()
            self.live = [s for s in self.servers if s.alive]

    # ---------------------------------------------------------- main loop
    def run(self) -> SimResult:
        wall0 = _time.perf_counter()
        cfg = self.cfg
        tr = self.trace
        reqs = [Request(i, int(r), float(t), float(to), int(il), int(ol), h, bool(inj))
                for i, (r, t, to, il, ol, h, inj) in enumerate(zip(
                    tr["req_id"], tr["t"], tr["t_orig"], tr["input_length"], tr["output_length"],
                    tr["hash_ids"], tr["injected"]))]

        if cfg.fail_server is not None:
            t0 = float(tr["t_orig"].min())
            t_fail = (cfg.fail_time_s - t0) / cfg.replay_speed
            self._push(t_fail, _FAIL, (None, self.servers[cfg.fail_server]))

        samples = []
        next_sample = 0.0
        dt = cfg.sample_dt_s
        cum_in = cum_cached = 0
        heap = self.heap
        R = cfg.prefill_rate

        for req in reqs:
            now = req.t
            # 1) process every completion / failure that happens before this arrival
            while heap and heap[0][0] <= now:
                self._handle(heapq.heappop(heap))
            # 2) time-series samples up to now (state is exact: no arrival in between)
            while next_sample <= now:
                row = {"t": next_sample, "cum_input_tokens": cum_in, "cum_cached_tokens": cum_cached}
                for s in self.servers:
                    row[f"pending_{s.sid}"] = s.pending_tokens(next_sample) if s.alive else np.nan
                if cfg.policy == "CALB" and self.policy.last_eps is not None:
                    row["eps"] = self.policy.last_eps
                    row["util"] = self.policy.last_util
                samples.append(row)
                next_sample += dt
            # 3) route + queue the prefill
            srv = self.policy.route(req, self.live, now, self)
            m, ctok, new, start, end = srv.enqueue_prefill(now, req.hash_ids, req.input_len, cfg.block_tokens)
            req.server, req.cached_blocks, req.cached_tokens, req.new_tokens = srv.sid, m, ctok, new
            req.prefill_start, req.prefill_end = start, end
            cum_in += req.input_len
            cum_cached += ctok
            self._push(end, _PREFILL_DONE, (req, srv))

        while heap:                       # drain
            self._handle(heapq.heappop(heap))

        rq = pd.DataFrame({
            "req_id": [r.req_id for r in reqs],
            "t_arrival": [r.t for r in reqs],
            "t_orig": [r.t_orig for r in reqs],
            "server": [r.server for r in reqs],
            "input_len": [r.input_len for r in reqs],
            "output_len": [r.output_len for r in reqs],
            "n_blocks": [len(r.hash_ids) for r in reqs],
            "cached_blocks": [r.cached_blocks for r in reqs],
            "cached_tokens": [r.cached_tokens for r in reqs],
            "new_tokens": [r.new_tokens for r in reqs],
            "prefill_start": [r.prefill_start for r in reqs],
            "prefill_end": [r.prefill_end for r in reqs],
            "decode_start": [r.decode_start for r in reqs],
            "finish": [r.finish for r in reqs],
            "injected": [r.injected for r in reqs],
        })
        rq["queue_wait"] = rq["prefill_start"] - rq["t_arrival"]
        rq["ttft"] = rq["prefill_end"] - rq["t_arrival"]
        rq["e2e"] = rq["finish"] - rq["t_arrival"]

        sv = pd.DataFrame([{
            "server": s.sid, "alive_at_end": s.alive, "requests": s.requests_served,
            "prefill_tokens": s.prefill_tokens_done, "cached_tokens": s.cached_tokens,
            "busy_time_s": s.busy_time_total, "evictions": s.cache.evictions,
        } for s in self.servers])
        sm = pd.DataFrame(samples)
        summary = summarize(rq, sv, cfg)
        dec = pd.DataFrame(self._decisions) if self.record_decisions else None
        return SimResult(cfg, rq, sm, sv, summary, dec, _time.perf_counter() - wall0)


def simulate(trace: pd.DataFrame, cfg: SimConfig = SimConfig(), **overrides) -> SimResult:
    """Run one simulation. Keyword overrides are applied to cfg, e.g.
    simulate(df, policy="Affinity", replay_speed=2.0)."""
    if overrides:
        cfg = cfg.replace(**overrides)
    return Simulator(trace, cfg).run()
