"""
policies.py - the five routing policies behind one interface.

    policy.route(req, servers, now, ctx) -> Server

  req      : Request (hash_ids, input_len, req_id, ...)
  servers  : list of LIVE Server objects (dead servers are already removed)
  now      : current simulation time (s)
  ctx      : the Simulator (gives ctx.utilisation(now) and the config)

All policies see the same state: each server's pending prefill tokens and its
cache contents (through server.router_match, which honours the exact/stale
router view of E8).

Tie-breaking is deterministic and seeded: tiebreak(seed, req_id, server_id).
Least-Loaded and CALB share it, so with a zero-size cache CALB makes exactly
the same choices as Least-Loaded (check C4).
"""
from __future__ import annotations

import bisect
import hashlib
from typing import Dict, List, Sequence

from .config import SimConfig

_MASK64 = (1 << 64) - 1


def stable_hash(seed: int, obj) -> int:
    """64-bit hash that is identical across runs and machines (Python's hash()
    is randomised per process, so it must not be used for routing)."""
    h = hashlib.blake2b(f"{seed}|{obj!r}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def tiebreak(seed: int, req_id: int, sid: int) -> int:
    """Cheap deterministic pseudo-random number (splitmix64 finaliser)."""
    z = (seed * 0x9E3779B97F4A7C15 + req_id * 0xBF58476D1CE4E5B9 + sid * 0x94D049BB133111EB) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


# ======================================================================
# Consistent-hash ring (Karger et al. 1997) with virtual nodes
# ======================================================================
class HashRing:
    """Each server owns `vnodes` points on a 64-bit ring. A key is served by the
    first point clockwise from hash(key). Removing a server only remaps the keys
    it owned (about 1/N of them), unlike hash(key) mod N which remaps almost all."""

    def __init__(self, n_servers: int, vnodes: int, seed: int):
        pts = []
        for sid in range(n_servers):
            for v in range(vnodes):
                pts.append((stable_hash(seed, ("server", sid, "vnode", v)), sid))
        pts.sort()
        self.positions = [p for p, _ in pts]
        self.owners = [s for _, s in pts]
        self.seed = seed
        self.n = n_servers

    def key_pos(self, key) -> int:
        return stable_hash(self.seed, ("key", key))

    def walk(self, key):
        """Yield DISTINCT server ids in clockwise order starting at hash(key)."""
        start = bisect.bisect_right(self.positions, self.key_pos(key))
        seen = set()
        L = len(self.owners)
        for i in range(L):
            sid = self.owners[(start + i) % L]
            if sid not in seen:
                seen.add(sid)
                yield sid
                if len(seen) == self.n:
                    return

    def owner(self, key, alive: Sequence[bool] = None) -> int:
        for sid in self.walk(key):
            if alive is None or alive[sid]:
                return sid
        raise RuntimeError("no live server on the ring")


def key_of(req, k: int):
    """Routing key: first k block ids (fall back to the request id if empty)."""
    return tuple(req.hash_ids[:k]) if req.hash_ids else ("req", req.req_id)


# ======================================================================
# Policies
# ======================================================================
class Policy:
    name = "base"

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg

    def route(self, req, servers, now, ctx):
        raise NotImplementedError


class RoundRobin(Policy):
    """P1: next live server in turn."""
    name = "RoundRobin"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.i = cfg.seed % max(cfg.n_servers, 1)   # seed only shifts the starting server

    def route(self, req, servers, now, ctx):
        # walk server ids in turn, skipping dead ones
        alive_ids = {s.sid for s in servers}
        by_id = {s.sid: s for s in servers}
        for _ in range(self.cfg.n_servers):
            sid = self.i % self.cfg.n_servers
            self.i += 1
            if sid in alive_ids:
                return by_id[sid]
        return servers[0]


class LeastLoaded(Policy):
    """P2: server with the fewest pending prefill tokens."""
    name = "LeastLoaded"

    def route(self, req, servers, now, ctx):
        seed, rid = self.cfg.seed, req.req_id
        return min(servers, key=lambda s: (s.pending_tokens(now), tiebreak(seed, rid, s.sid)))


class Affinity(Policy):
    """P3: same prompt root always goes to the same server (consistent hashing,
    no load bound). Gives high reuse but hot prefixes overload one server."""
    name = "Affinity"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.ring = HashRing(cfg.n_servers, cfg.virtual_nodes, cfg.seed)

    def route(self, req, servers, now, ctx):
        by_id = {s.sid: s for s in servers}
        for sid in self.ring.walk(key_of(req, self.cfg.affinity_key_blocks)):
            if sid in by_id:
                return by_id[sid]
        return servers[0]


class BoundedCH(Policy):
    """P4: consistent hashing with bounded loads (Mirrokni, Thorup &
    Zadimoghaddam, SODA 2018). Walk clockwise from hash(key) to the first live
    server whose pending prefill tokens <= c * average. The server with the
    minimum load always satisfies the bound, so a server is always found.
    The bound is fixed and blind to prompt length and cache depth."""
    name = "BoundedCH"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.ring = HashRing(cfg.n_servers, cfg.virtual_nodes, cfg.seed)

    def route(self, req, servers, now, ctx):
        by_id = {s.sid: s for s in servers}
        loads = {s.sid: s.pending_tokens(now) for s in servers}
        avg = sum(loads.values()) / len(loads)
        limit = self.cfg.bounded_c * avg
        for sid in self.ring.walk(key_of(req, self.cfg.affinity_key_blocks)):
            if sid in by_id and loads[sid] <= limit + 1e-9:
                return by_id[sid]
        return min(servers, key=lambda s: loads[s.sid])   # unreachable in theory


class CALB(Policy):
    """P5 (ours): lowest estimated time to first token within an adaptive load bound.

        est_TTFT(s) = pending(s)/R + max(L - 512*matched(s), 0)/R
        eps        = eps_max * (1 - u)        u = mean busy fraction, last 30 s
        allowed    = { s : pending(s) <= (1+eps) * max(mean pending, 1) }
        candidates = allowed servers with est <= min est + slack,
                     slack = slack_blocks * 512 / R  (one block = 0.05 s)
        choose the candidate with the fewest pending tokens (-> seeded tiebreak)

    Why the slack: in the real traces block 0 is a system prompt shared by every
    request. A strict argmin makes every new request prefer a server that already
    holds that one block (saving only 0.05 s), so at low load all traffic piles
    onto a few servers, only those caches are used, and the hit rate collapses.
    Differences smaller than one block are noise; within them CALB balances.
    """
    name = "CALB"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.last_eps = None
        self.last_util = None

    def current_eps(self, now, ctx) -> float:
        if self.cfg.fixed_eps is not None:
            self.last_util = None
            return float(self.cfg.fixed_eps)
        u = ctx.utilisation(now)
        self.last_util = u
        return self.cfg.eps_max * (1.0 - u)

    def route(self, req, servers, now, ctx):
        cfg = self.cfg
        R, B, L = cfg.prefill_rate, cfg.block_tokens, req.input_len
        seed, rid = cfg.seed, req.req_id

        pend = [s.pending_tokens(now) for s in servers]
        if cfg.use_load_bound:
            eps = self.current_eps(now, ctx)
            self.last_eps = eps
            avg = max(sum(pend) / len(pend), 1.0)
            limit = (1.0 + eps) * avg
            allowed = [i for i, p in enumerate(pend) if p <= limit + 1e-9] or list(range(len(servers)))
        else:
            self.last_eps = float("inf")
            allowed = list(range(len(servers)))

        # Evaluate est_TTFT on the allowed servers (on all servers when the demo
        # wants to display every estimate).
        record = ctx.record_decisions
        evaluate = range(len(servers)) if record else allowed
        est = {}
        matched = {}
        for i in evaluate:
            m = servers[i].router_match(req.hash_ids)
            new = L - m * B
            if new < 0:
                new = 0
            est[i] = (pend[i] + new) / R          # = wait(s) + work(s)
            matched[i] = m

        best_est = min(est[i] for i in allowed)
        slack = cfg.slack_blocks * B / R
        cands = [i for i in allowed if est[i] <= best_est + slack + 1e-12]
        best_i = min(cands, key=lambda i: (pend[i], tiebreak(seed, rid, servers[i].sid)))
        if record:
            ctx.log_decision(req, servers, pend,
                             [matched[i] for i in range(len(servers))],
                             [est[i] for i in range(len(servers))],
                             allowed, servers[best_i], self.last_eps, self.last_util)
        return servers[best_i]


POLICY_CLASSES: Dict[str, type] = {
    "RoundRobin": RoundRobin,
    "LeastLoaded": LeastLoaded,
    "Affinity": Affinity,
    "BoundedCH": BoundedCH,
    "CALB": CALB,
}


def make_policy(cfg: SimConfig) -> Policy:
    return POLICY_CLASSES[cfg.policy](cfg)


def estimate_ttft_table(input_len: int, cached_blocks: List[int], queue_wait_s: List[float],
                        rate: float, block_tokens: int = 512):
    """Helper for the worked example (Section 7): est_TTFT per server."""
    rows = []
    for c, w in zip(cached_blocks, queue_wait_s):
        work = max(input_len - block_tokens * c, 0) / rate
        rows.append({"cached_blocks": c, "queue_wait_s": w, "work_s": work, "est_ttft_s": w + work})
    return rows
