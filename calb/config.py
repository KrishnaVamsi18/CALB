"""
config.py - every tunable parameter of the CALB project in one place.

Defaults follow Appendix A of the implementation guide. They describe an
~8B-parameter model on one data-centre GPU. All results are reported relative
to the baseline policies, so conclusions do not hinge on the exact speeds.

Use `SimConfig()` for the defaults, or override fields, e.g.
    cfg = SimConfig(n_servers=16, cache_blocks=320)
    cfg = cfg.replace(replay_speed=2.0)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace as _dc_replace, asdict
from typing import Optional, Tuple

# ---------------------------------------------------------------- constants
BLOCK_TOKENS = 512          # fixed by the Mooncake trace (one hash_id per 512 tokens)
N_SERVERS = 8
PREFILL_RATE = 10_000       # tokens / s per server (one prefill lane)
DECODE_BASE_MS = 25.0       # ms per output token ...
DECODE_PER_REQ_MS = 0.5     # ... + 0.5 ms per request currently in the decode batch
MAX_DECODE_BATCH = 32       # requests decoded together; extra requests wait
CACHE_BLOCKS = 640          # ~327k tokens of KV cache per server
SLA_TTFT_S = 2.0            # SLA threshold on time to first token
BOUNDED_CH_C = 1.25         # P4 load factor c
VIRTUAL_NODES = 100         # virtual nodes per server on the hash ring
CALB_EPS_MAX = 1.0          # CALB: eps = eps_max * (1 - u)
CALB_SLACK_BLOCKS = 1.0     # CALB: estimates within this many blocks' prefill time of the best count as a tie
UTIL_WINDOW_S = 30.0        # CALB: utilisation window
AFFINITY_KEY_BLOCKS = 2     # routing key = first k hash_ids. The guide suggests blocks[0], but in the real
                            # traces block 0 is a system prompt shared by ~every request (1 distinct value in
                            # conversation, 4 in toolagent), so a 1-block key sends all traffic to one server.
                            # 2 blocks = 7,373 / 6,554 distinct keys while keeping the real hot prefix.
REPLAY_SPEEDS = [1.0, 1.5, 2.0, 2.5, 3.0]
SEEDS = [1, 2, 3]
SAMPLE_DT_S = 5.0           # how often per-server load is sampled for time-series plots

POLICIES = ["RoundRobin", "LeastLoaded", "Affinity", "BoundedCH", "CALB"]
POLICY_LABELS = {
    "RoundRobin": "Round-Robin",
    "LeastLoaded": "Least-Loaded",
    "Affinity": "Pure affinity",
    "BoundedCH": "Bounded-load CH",
    "CALB": "CALB (ours)",
}


@dataclass(frozen=True)
class SimConfig:
    """All parameters of one simulation run (immutable, hashable, picklable)."""
    # cluster / hardware model
    n_servers: int = N_SERVERS
    prefill_rate: float = PREFILL_RATE
    decode_base_ms: float = DECODE_BASE_MS
    decode_per_req_ms: float = DECODE_PER_REQ_MS
    max_decode_batch: int = MAX_DECODE_BATCH
    cache_blocks: Optional[int] = CACHE_BLOCKS     # None = infinite cache
    block_tokens: int = BLOCK_TOKENS
    sla_ttft_s: float = SLA_TTFT_S

    # workload transformations
    replay_speed: float = 1.0                      # 2.0 = replay twice as fast
    hot_prefix_mult: int = 1                       # 3 = most popular prefix repeated x3
    hot_start_s: float = 1200.0                    # burst window, ORIGINAL trace time
    hot_duration_s: float = 600.0
    fail_server: Optional[int] = None              # server id removed during the run
    fail_time_s: float = 1800.0                    # ORIGINAL trace time of the failure

    # routing policies
    policy: str = "CALB"
    seed: int = 1
    bounded_c: float = BOUNDED_CH_C
    virtual_nodes: int = VIRTUAL_NODES
    affinity_key_blocks: int = AFFINITY_KEY_BLOCKS
    eps_max: float = CALB_EPS_MAX
    slack_blocks: float = CALB_SLACK_BLOCKS        # 0 = strict argmin (original rule)
    fixed_eps: Optional[float] = None              # E4: a fixed eps instead of adaptive
    use_load_bound: bool = True                    # demo / ablation: CALB without its bound
    util_window_s: float = UTIL_WINDOW_S
    router_view: str = "exact"                     # "exact" or "stale" (E8)

    # bookkeeping
    sample_dt_s: float = SAMPLE_DT_S
    record_decisions: bool = False                 # store per-server estimates (demo explain panel)

    def replace(self, **kw) -> "SimConfig":
        return _dc_replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        assert self.n_servers >= 1, "need at least one server"
        assert self.prefill_rate > 0
        assert self.replay_speed > 0
        assert self.cache_blocks is None or self.cache_blocks >= 0
        assert self.policy in POLICIES, f"unknown policy {self.policy!r}; choose from {POLICIES}"
        assert self.router_view in ("exact", "stale")
        assert self.hot_prefix_mult >= 1
        if self.fail_server is not None:
            assert 0 <= self.fail_server < self.n_servers, "fail_server must be a valid server id"
            assert self.n_servers >= 2, "cannot fail the only server"
