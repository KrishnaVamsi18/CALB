"""
cache.py - block-level LRU KV cache with longest-prefix matching.

A server's cache holds block ids (one per 512 prompt tokens). Prefix caching
can only reuse a CONTIGUOUS prefix, so match() stops at the first missing
block. insert() makes a request's blocks most recently used and evicts the
least recently used blocks beyond capacity.

Eviction order inside one request: blocks are inserted in REVERSE order so
that the first block of the prompt ends up the most recently used. When the
cache is full, a prompt's tail blocks are therefore evicted before its head
blocks - this mirrors vLLM, which frees a finished request's blocks in reverse
order "so that the tail blocks are evicted first", and it keeps the prefix
(which is what future requests can reuse) alive the longest.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, Optional, Sequence


class PrefixCache:
    """LRU cache of KV blocks. capacity_blocks=None means unlimited."""

    __slots__ = ("cap", "blocks", "evictions")

    def __init__(self, capacity_blocks: Optional[int]):
        if capacity_blocks is not None and capacity_blocks < 0:
            raise ValueError("capacity must be >= 0 or None")
        self.cap = capacity_blocks
        self.blocks: "OrderedDict[int, None]" = OrderedDict()   # oldest first
        self.evictions = 0

    def __len__(self) -> int:
        return len(self.blocks)

    def __contains__(self, b) -> bool:
        return b in self.blocks

    def match(self, ids: Sequence[int]) -> int:
        """Number of leading blocks of `ids` already cached (contiguous prefix)."""
        blocks = self.blocks
        n = 0
        for b in ids:
            if b not in blocks:
                break
            n += 1
        return n

    def insert(self, ids: Sequence[int]) -> None:
        """Mark all blocks of a request as most recently used; evict LRU blocks."""
        if self.cap == 0:
            return
        blocks = self.blocks
        for b in reversed(ids):            # head of the prompt becomes the MRU block
            if b in blocks:
                blocks.move_to_end(b)
            else:
                blocks[b] = None
        if self.cap is not None:
            while len(blocks) > self.cap:
                blocks.popitem(last=False)  # least recently used
                self.evictions += 1

    def clear(self) -> None:
        self.blocks.clear()


class GhostView:
    """Stale router view used in E8: remembers every block it ever sent to a
    server and never sees evictions (a real router cannot query GPU memory)."""

    __slots__ = ("blocks",)

    def __init__(self):
        self.blocks = set()

    def match(self, ids: Sequence[int]) -> int:
        blocks = self.blocks
        n = 0
        for b in ids:
            if b not in blocks:
                break
            n += 1
        return n

    def insert(self, ids: Iterable[int]) -> None:
        self.blocks.update(ids)
