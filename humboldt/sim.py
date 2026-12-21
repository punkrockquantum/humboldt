"""Discrete-event simulator of a multi-site GPU inference fleet.

Each backend models a vLLM-style server: a fixed number of concurrent slots,
a prefix KV cache (LRU over prompt blocks), prefill cost proportional to the
*uncached* prompt tokens, and decode cost proportional to output tokens.
Sessions are closed-loop: the next turn is sent only after the previous reply
arrives plus a think time, as with real chat and agent traffic.

The router inside the simulator runs the exact same policy code as the live
gateway (humboldt.policy).
"""
from __future__ import annotations

import heapq
import itertools
import math
from collections import deque
from dataclasses import dataclass, field

from .policy import BackendState, ClusterView, RouteRequest, make_policy
from .prefix import LRUBlockCache, PrefixIndex
from .kvtiers import TieredCache, TierSpec, prefill_seconds
from .workloads import Session, segment_blocks, segment_chunks


@dataclass
class BackendSpec:
    name: str
    site: str
    slots: int = 16
    prefill_tps: float = 4000.0
    decode_tps: float = 50.0
    cache_tokens: int = 400_000
    tier: str = "own"
    cost_per_hour: float = 2.50
    cpu_cache_tokens: int = 0          # CPU-memory KV tier, e.g. LMCache (0 = none)
    cpu_load_tps: float = 380_000.0
    blend: bool = False                # non-prefix chunk reuse, e.g. CacheBlend


@dataclass
class ClusterSpec:
    backends: list
    rtt_ms: dict                 # {(region, site): round-trip ms}
    block_tokens: int = 64
    index_capacity_factor: float = 0.9   # router assumes slightly less cache than real
    site_cache_tokens: int = 0           # KV store shared by all servers in a site (0 = none)
    site_load_tps: float = 95_000.0      # ~100 Gb/s for an 8B model


def default_cluster(partner: bool = False) -> ClusterSpec:
    """Two sites with two GPUs each; optionally one partner GPU for spillover.

    Fair comparisons use partner=False so every policy has identical hardware.
    """
    backends = [
        BackendSpec("lon-1", "london"), BackendSpec("lon-2", "london"),
        BackendSpec("va-1", "virginia"), BackendSpec("va-2", "virginia"),
    ]
    if partner:
        backends.append(BackendSpec("partner-fra", "frankfurt", tier="partner", cost_per_hour=3.50))
    rtt = {
        ("london", "london"): 2, ("frankfurt", "london"): 15, ("virginia", "london"): 75,
        ("london", "virginia"): 75, ("frankfurt", "virginia"): 90, ("virginia", "virginia"): 2,
        ("london", "frankfurt"): 15, ("frankfurt", "frankfurt"): 2, ("virginia", "frankfurt"): 90,
    }
    return ClusterSpec(backends, rtt)


def fleet(sites: dict, partner: bool = False, site_cache_tokens: int = 0, **spec) -> ClusterSpec:
    """A larger fleet, e.g. fleet({"london": 16, "virginia": 16})."""
    base = default_cluster(partner)
    backends = [BackendSpec(f"{site[:3]}-{i + 1:02d}", site, **spec) for site, n in sites.items() for i in range(n)]
    if partner:
        backends.append(BackendSpec("partner-fra", "frankfurt", tier="partner", cost_per_hour=3.50))
    return ClusterSpec(backends, base.rtt_ms, site_cache_tokens=site_cache_tokens)


@dataclass
class Record:
    sid: str
    kind: str
    region: str
    turn: int
    backend: str
    tier: str
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    ttft_s: float
    e2e_s: float
    queue_s: float
    gpu_s: float
    t_sent: float = 0.0
    t_start: float = 0.0
    t_done: float = 0.0
    prefill_s: float = 0.0


@dataclass
class _Job:
    sess: Session
    turn: int
    blocks: list
    prompt_tokens: int
    output_tokens: int
    sent_at: float
    arrive_at: float
    rtt_s: float
    backend: str
    reply_blocks: list
    start_at: float = 0.0
    cached: int = 0
    chunks: tuple = ()
    reply_chunks: tuple = ()


class _Server:
    def __init__(self, spec: BackendSpec, block_tokens: int):
        self.spec = spec
        self.cache = LRUBlockCache(spec.cache_tokens // block_tokens)
        self.busy = 0
        self.queue: deque = deque()


@dataclass
class SimResult:
    policy: str
    records: list = field(default_factory=list)


def simulate(sessions: list[Session], policy_name: str, cluster: ClusterSpec | None = None,
             ttft_slo_s: float = 2.0, policy_kwargs: dict | None = None,
             router_sees_tiers: bool = True) -> SimResult:
    """router_sees_tiers=False models a router that only knows about GPU prefix caches,
    even when the engines also keep context in CPU memory or a shared site store."""
    cluster = cluster or default_cluster()
    bt = cluster.block_tokens
    servers = {b.name: _Server(b, bt) for b in cluster.backends}
    states = [BackendState(b.name, b.site, b.slots, b.prefill_tps, b.decode_tps, bt, b.tier,
                           b.cost_per_hour) for b in cluster.backends]
    specs = {b.name: TierSpec(b.cpu_cache_tokens, b.cpu_load_tps, b.blend, cluster.site_load_tps)
             for b in cluster.backends}
    site_of = {b.name: b.site for b in cluster.backends}
    sites = {b.site for b in cluster.backends}
    site_tokens = {s: cluster.site_cache_tokens for s in sites}
    gpu_tokens = {b.name: b.cache_tokens for b in cluster.backends}
    truth = TieredCache(gpu_tokens, specs, site_of, site_tokens, bt)
    tiered = cluster.site_cache_tokens > 0 or any(b.cpu_cache_tokens or b.blend for b in cluster.backends)
    use_chunks = any(b.blend for b in cluster.backends)
    index = PrefixIndex({b.name: int(b.cache_tokens * cluster.index_capacity_factor) // bt
                         for b in cluster.backends})
    est = TieredCache(gpu_tokens, dict(specs), dict(site_of), site_tokens, bt,
                      cluster.index_capacity_factor) if tiered and router_sees_tiers else None
    view = ClusterView(states, cluster.rtt_ms, index, est)
    kw = {"ttft_slo_s": ttft_slo_s, **(policy_kwargs or {})} if policy_name in ("humboldt", "cache_aware_local") else {}
    policy = make_policy(policy_name, **kw)

    seq = itertools.count()
    ev: list = []
    history: dict[str, list] = {}       # sid -> block keys so far
    chist: dict[str, list] = {}         # sid -> chunk keys so far
    tokens: dict[str, int] = {}
    result = SimResult(policy_name)

    def push(t, kind, payload):
        heapq.heappush(ev, (t, next(seq), kind, payload))

    for s in sessions:
        push(s.start_s, "send", (s, 0))

    def record_route(name, blocks, chunks):
        index.record(name, blocks)
        if est is not None:
            est.store(name, blocks, chunks)

    def start(now, srv: _Server, job: _Job):
        srv.busy += 1
        job.start_at = now
        hit = truth.lookup(srv.spec.name, job.blocks, job.chunks)
        prefill, job.cached = prefill_seconds(job.prompt_tokens, hit, srv.spec.prefill_tps,
                                              specs[srv.spec.name], bt)
        truth.store(srv.spec.name, job.blocks, job.chunks)
        decode = job.output_tokens / srv.spec.decode_tps
        push(now + prefill + decode, "done", (job, prefill, decode))

    while ev:
        now, _, kind, payload = heapq.heappop(ev)

        if kind == "send":
            sess, ti = payload
            turn = sess.turns[ti]
            prev = history.get(sess.sid, [])
            new_blocks = segment_blocks(turn.new_segments, bt, prev[-1] if prev else 0)
            blocks = prev + new_blocks
            chunks = (chist.get(sess.sid, []) + segment_chunks(turn.new_segments, bt)) if use_chunks else ()
            ptoks = tokens.get(sess.sid, 0) + sum(t for _, t in turn.new_segments)
            reply_blocks = segment_blocks([turn.reply_segment], bt, blocks[-1] if blocks else 0)
            reply_chunks = segment_chunks([turn.reply_segment], bt) if use_chunks else ()
            req = RouteRequest(sess.region, ptoks, blocks, sess.sid, turn.output_tokens, chunks)
            d = policy.choose(req, view)
            st = view.by_name[d.backend]
            st.inflight += 1
            record_route(d.backend, blocks, chunks)
            rtt = view.rtt_s(sess.region, st.site)
            job = _Job(sess, ti, blocks, ptoks, turn.output_tokens, now, now + rtt / 2, rtt,
                       d.backend, reply_blocks, chunks=chunks, reply_chunks=reply_chunks)
            history[sess.sid] = blocks + reply_blocks
            if use_chunks:
                chist[sess.sid] = list(chunks) + list(reply_chunks)
            tokens[sess.sid] = ptoks + turn.reply_segment[1]
            push(job.arrive_at, "arrive", job)

        elif kind == "arrive":
            srv = servers[payload.backend]
            if srv.busy < srv.spec.slots:
                start(now, srv, payload)
            else:
                srv.queue.append(payload)

        elif kind == "done":
            job, prefill, decode = payload
            srv = servers[job.backend]
            truth.store(job.backend, job.reply_blocks, job.reply_chunks)
            record_route(job.backend, job.reply_blocks, job.reply_chunks)
            st = view.by_name[job.backend]
            st.inflight -= 1
            st.observe_service(prefill + decode)
            srv.busy -= 1
            if srv.queue:
                start(now, srv, srv.queue.popleft())
            queue_s = job.start_at - job.arrive_at
            result.records.append(Record(
                job.sess.sid, job.sess.kind, job.sess.region, job.turn, job.backend,
                srv.spec.tier, job.prompt_tokens, job.cached, job.output_tokens,
                ttft_s=job.rtt_s + queue_s + prefill,
                e2e_s=job.rtt_s + queue_s + prefill + decode,
                queue_s=queue_s,
                gpu_s=(prefill + decode) / srv.spec.slots,
                t_sent=job.sent_at, t_start=job.start_at, t_done=now, prefill_s=prefill,
            ))
            nxt = job.turn + 1
            if nxt < len(job.sess.turns):
                push(now + job.rtt_s / 2 + job.sess.turns[job.turn].think_s, "send", (job.sess, nxt))

    return result


# ------------------------------------------------------------------ metrics

def pct(values, p):
    if not values:
        return float("nan")
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarise(records: list[Record], ttft_slo_s: float = 2.0) -> dict:
    if not records:
        return {}
    ttft = [r.ttft_s for r in records]
    prompt = sum(r.prompt_tokens for r in records)
    return {
        "requests": len(records),
        "ttft_p50_s": pct(ttft, 50),
        "ttft_p95_s": pct(ttft, 95),
        "ttft_p99_s": pct(ttft, 99),
        "e2e_p50_s": pct([r.e2e_s for r in records], 50),
        "e2e_p95_s": pct([r.e2e_s for r in records], 95),
        "queue_p95_s": pct([r.queue_s for r in records], 95),
        "cache_hit_rate": sum(r.cached_tokens for r in records) / prompt if prompt else 0.0,
        "gpu_s_per_1k_req": 1000 * sum(r.gpu_s for r in records) / len(records),
        "slo_attainment": sum(1 for t in ttft if t <= ttft_slo_s) / len(ttft),
        "partner_share": sum(1 for r in records if r.tier == "partner") / len(records),
    }
