"""
server.py - model of one GPU server.

Each server has
  * ONE FIFO prefill lane running at `prefill_rate` tokens/s,
  * a decode batch of at most `max_decode_batch` requests (extra requests wait),
  * a block-level LRU KV cache (PrefixCache).

Load signal. Because the prefill lane is FIFO and deterministic, the time at
which it becomes free (`lane_free_at`) is known the moment a request is
queued. The pending prefill work at time `now` is therefore exact:
    pending_prefill_tokens(now) = max(lane_free_at - now, 0) * prefill_rate
It includes the unfinished part of the request currently being prefilled.
A new request queued now waits exactly pending/R seconds before starting.

Cache timing. A request's blocks are inserted into the cache when it is
QUEUED. With a FIFO lane this is exact: by the time any later request on the
same server starts its prefill, every earlier request has finished its
prefill, so its blocks are resident (unless evicted, which LRU also models).
"""
from __future__ import annotations

from collections import deque
from typing import Optional

from .cache import GhostView, PrefixCache


class Server:
    __slots__ = ("sid", "rate", "cache", "ghost", "alive", "lane_free_at", "busy",
                 "decode_active", "decode_queue", "prefill_tokens_done", "requests_served",
                 "cached_tokens", "busy_time_total")

    def __init__(self, sid: int, prefill_rate: float, cache_blocks: Optional[int],
                 stale_view: bool = False):
        self.sid = sid
        self.rate = float(prefill_rate)
        self.cache = PrefixCache(cache_blocks)
        self.ghost = GhostView() if stale_view else None
        self.alive = True
        self.lane_free_at = 0.0
        self.busy: deque = deque()          # (start, end) prefill intervals, in FIFO order
        self.decode_active = 0
        self.decode_queue: deque = deque()
        self.prefill_tokens_done = 0        # work actually computed (uncached tokens)
        self.requests_served = 0
        self.cached_tokens = 0
        self.busy_time_total = 0.0

    # ------------------------------------------------------------ load
    def pending_tokens(self, now: float) -> float:
        """Prefill tokens still to be processed (queued + remaining of current)."""
        d = self.lane_free_at - now
        return d * self.rate if d > 0 else 0.0

    def router_match(self, hash_ids) -> int:
        """Leading blocks the ROUTER believes are cached (exact or stale view)."""
        if self.ghost is not None:
            return self.ghost.match(hash_ids)
        return self.cache.match(hash_ids)

    # ------------------------------------------------------------ prefill
    def enqueue_prefill(self, now: float, hash_ids, input_len: int, block_tokens: int):
        """Queue a request. Returns (cached_blocks, cached_tokens, new_tokens, start, end)."""
        m = self.cache.match(hash_ids)                     # what is REALLY cached
        cached_tokens = min(m * block_tokens, input_len)
        new_tokens = input_len - cached_tokens
        start = self.lane_free_at if self.lane_free_at > now else now
        end = start + new_tokens / self.rate
        self.lane_free_at = end
        if end > start:
            self.busy.append((start, end))
            self.busy_time_total += end - start
        self.cache.insert(hash_ids)
        if self.ghost is not None:
            self.ghost.insert(hash_ids)
        self.prefill_tokens_done += new_tokens
        self.cached_tokens += cached_tokens
        self.requests_served += 1
        return m, cached_tokens, new_tokens, start, end

    def busy_in_window(self, now: float, window: float) -> float:
        """Seconds the prefill lane was busy during [now - window, now]."""
        lo = now - window
        busy = self.busy
        while busy and busy[0][1] <= lo:      # drop intervals that ended before the window
            busy.popleft()
        total = 0.0
        for s, e in busy:
            if s >= now:                      # FIFO: everything after this is in the future
                break
            a = s if s > lo else lo
            b = e if e < now else now
            if b > a:
                total += b - a
        return total
