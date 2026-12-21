"""Fleet simulator on the calibrated GPU engine model (humboldt.engine).

Differences from the first simulator (humboldt.sim), made to stand up to review:
  * GPUs are modelled step by step as vLLM serves: continuous batching, chunked
    prefill, decode slowing as batches and contexts grow, KV memory shared between
    running requests and the prefix cache. Calibrated to NVIDIA's published H100
    numbers (results/calibration.json).
  * Routers see what real routers see: queue length and KV usage reported by each
    engine, and their own record of what they routed where.
  * Real traces replay through it (humboldt.traces).
  * Optional data-residency rules limit which sites each caller region may use.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from .engine import EngineParams, GPUEngine
from .kvtiers import BLEND_RECOMPUTE, TieredCache, TierSpec
from .policy import BackendState, ClusterView, RouteRequest, make_policy
from .prefix import PrefixIndex
from .sim import pct
from .workloads import BlockStream, Session, segment_chunks

RTT_MS = {
    ("london", "london"): 2, ("frankfurt", "london"): 15, ("virginia", "london"): 75,
    ("london", "virginia"): 75, ("frankfurt", "virginia"): 90, ("virginia", "virginia"): 2,
    ("london", "frankfurt"): 15, ("frankfurt", "frankfurt"): 2, ("virginia", "frankfurt"): 90,
}
EGRESS_USD_PER_GB = 0.02          # typical inter-region transfer price on the big clouds
BYTES_PER_TOKEN = 4


@dataclass
class Fleet:
    sites: dict                                   # {"london": 16, "virginia": 16}
    engine: EngineParams = field(default_factory=EngineParams)
    rtt_ms: dict = field(default_factory=lambda: dict(RTT_MS))
    # What the router knows about prompt work queued on each GPU. "tracked": its own estimate, as the
    # live gateway keeps it (tokens it believed uncached, held until the first token comes back).
    # "exact": read from the engine, which no real engine reports today.
    backlog_view: str = "tracked"
    block_tokens: int = 256                       # LMCache's default chunk size
    index_capacity_factor: float = 0.9
    cpu_cache_tokens: int = 0                     # per GPU, LMCache-style
    site_cache_tokens: int = 0                    # per site
    blend: bool = False
    allowed_sites: dict | None = None             # {region: {sites}} data-residency rules


@dataclass
class Result:
    policy: str
    records: list = field(default_factory=list)
    prefill_tokens: float = 0.0
    cross_site_bytes: float = 0.0


@dataclass
class _Job:
    sess: Session
    turn: int
    blocks: list
    chunks: list
    prompt_tokens: int
    output_tokens: int
    sent_at: float
    rtt_s: float
    backend: str
    reply_blocks: list
    reply_chunks: list
    cross_site: bool
    arrive_at: float = 0.0
    start_at: float = 0.0
    first_at: float = 0.0
    reused: int = 0
    ticket: object = None


def simulate(sessions: list[Session], policy_name: str, fleet: Fleet, ttft_slo_s: float = 2.0,
             policy_kwargs: dict | None = None) -> Result:
    bt, ep = fleet.block_tokens, fleet.engine
    names, site_of = [], {}
    for site, n in fleet.sites.items():
        for i in range(n):
            nm = f"{site[:3]}-{i + 1:02d}"
            names.append(nm)
            site_of[nm] = site
    engines = {n: GPUEngine(ep) for n in names}
    prefill_tps = 1000.0 / ep.prefill_ms_per_token
    states = [BackendState(n, site_of[n], slots=ep.max_seqs, prefill_tps=prefill_tps, decode_tps=1000 / ep.base_ms,
                           block_tokens=bt) for n in names]
    for s in states:
        s.pending_prefill, s.reported_waiting, s.kv_usage = 0.0, 0, 0.0
    specs = {n: TierSpec(fleet.cpu_cache_tokens, blend=fleet.blend) for n in names}
    site_tokens = {s: fleet.site_cache_tokens for s in fleet.sites}
    gpu_tokens = {n: ep.kv_tokens for n in names}
    truth = TieredCache(gpu_tokens, specs, dict(site_of), site_tokens, bt)
    tiered = fleet.site_cache_tokens > 0 or fleet.cpu_cache_tokens > 0 or fleet.blend
    index = PrefixIndex({n: int(ep.kv_tokens * fleet.index_capacity_factor) // bt for n in names})
    est = TieredCache(gpu_tokens, dict(specs), dict(site_of), site_tokens, bt, fleet.index_capacity_factor) if tiered else None
    view = ClusterView(states, fleet.rtt_ms, index, est)
    view.allowed_sites = fleet.allowed_sites
    kw = {"ttft_slo_s": ttft_slo_s, **(policy_kwargs or {})} if policy_name in ("humboldt", "cache_aware_local") else {}
    policy = make_policy(policy_name, **kw)

    seq = itertools.count()
    ev: list = []
    streams: dict = {}               # sid -> BlockStream of the conversation so far
    chist: dict = {}
    version = {n: 0 for n in names}
    res = Result(policy_name)

    def push(t, kind, payload):
        heapq.heappush(ev, (t, next(seq), kind, payload))

    def refresh(name):
        """Report engine state to the router and resize the GPU prefix cache to the memory left over."""
        e, st = engines[name], view.by_name[name]
        st.reported_waiting = len(e.waiting)
        if fleet.backlog_view == "exact":
            st.pending_prefill = sum(r.prefill_left for r in e.running if r.phase == "prefill") + sum(w[1] for w in e.waiting)
        st.kv_usage = min(1.0, e.active_kv() / ep.kv_tokens)
        free_blocks = max(1, int(ep.kv_tokens - e.active_kv()) // bt)
        truth.gpu[name].resize(max(free_blocks, 1))
        version[name] += 1
        nxt = e.next_event()
        if nxt is not None:
            push(nxt, "gpu", (name, version[name]))

    def handle(name, events):
        for kind, job, t in events:
            if kind == "first_token":
                job.first_at = t
                if fleet.backlog_view == "tracked":
                    view.by_name[name].first_token(job.ticket)
                truth.store(name, job.blocks, job.chunks)
            else:
                truth.store(name, job.reply_blocks, job.reply_chunks)
                index.record(name, job.reply_blocks)
                if est is not None:
                    est.store(name, job.reply_blocks, job.reply_chunks)
                st = view.by_name[name]
                st.inflight -= 1
                st.observe_service(t - job.start_at)
                ttft = job.first_at - job.sent_at + job.rtt_s / 2
                res.records.append((job.sess.kind, job.sess.region, name, job.prompt_tokens, job.reused,
                                    ttft, t - job.sent_at + job.rtt_s / 2, job.start_at - job.arrive_at, job.cross_site,
                                    job.sent_at, job.start_at, job.first_at, t, job.sess.sid))
                nxt = job.turn + 1
                if nxt < len(job.sess.turns):
                    push(t + job.rtt_s / 2 + job.sess.turns[job.turn].think_s, "send", (job.sess, nxt))

    for s in sessions:
        push(s.start_s, "send", (s, 0))

    while ev:
        now, _, kind, payload = heapq.heappop(ev)
        if kind == "send":
            sess, ti = payload
            turn = sess.turns[ti]
            stream = streams.get(sess.sid) or BlockStream(bt)
            pch = chist.get(sess.sid, [])
            if turn.keep_tokens is not None:
                stream = stream.truncated(turn.keep_tokens)
                pch = pch[:turn.keep_tokens // bt]
            stream.extend(turn.new_segments)
            blocks, ptoks = list(stream.keys), stream.tokens
            chunks = (pch + segment_chunks(turn.new_segments, bt)) if fleet.blend else []
            stream.extend([turn.reply_segment])
            reply_blocks = stream.keys[len(blocks):]
            reply_chunks = segment_chunks([turn.reply_segment], bt) if fleet.blend else []
            req = RouteRequest(sess.region, ptoks, blocks, sess.sid, turn.output_tokens, chunks)
            d = policy.choose(req, view)
            st = view.by_name[d.backend]
            st.inflight += 1
            ticket = st.sent(max(1, ptoks - index.match(d.backend, blocks) * bt)) if fleet.backlog_view == "tracked" else None
            index.record(d.backend, blocks)
            if est is not None:
                est.store(d.backend, blocks, chunks)
            rtt = view.rtt_s(sess.region, st.site)
            near = min(view.rtt_s(sess.region, s) for s in fleet.sites)
            cross = rtt > near + 1e-9
            if cross:
                res.cross_site_bytes += (ptoks + turn.output_tokens) * BYTES_PER_TOKEN
            job = _Job(sess, ti, blocks, chunks, ptoks, turn.output_tokens, now, rtt, d.backend,
                       reply_blocks, reply_chunks, cross)
            job.ticket = ticket
            streams[sess.sid] = stream
            if fleet.blend:
                chist[sess.sid] = chunks + reply_chunks
            push(now + rtt / 2, "arrive", job)

        elif kind == "arrive":
            job = payload
            job.arrive_at = now
            name = job.backend
            n1, n2, n3, n4 = truth.lookup(name, job.blocks, job.chunks)
            spec = specs[name]
            reused = min(job.prompt_tokens, (n1 + n2 + n3 + n4) * bt)
            uncached = max(1, job.prompt_tokens - reused)
            load_s = n2 * bt / spec.cpu_load_tps + (n3 + n4) * bt / spec.site_load_tps
            job.reused = reused
            compute = uncached + n4 * bt * BLEND_RECOMPUTE
            res.prefill_tokens += compute
            new_kv = max(0, job.prompt_tokens - n1 * bt)
            if load_s > 0:
                push(now + load_s, "submit", (job, compute, new_kv))
            else:
                handle(name, engines[name].advance(now))
                engines[name].submit(now, job, compute, job.output_tokens, job.prompt_tokens, new_kv)
                refresh(name)

        elif kind == "submit":
            job, compute, new_kv = payload
            name = job.backend
            handle(name, engines[name].advance(now))
            engines[name].submit(now, job, compute, job.output_tokens, job.prompt_tokens, new_kv)
            refresh(name)

        elif kind == "gpu":
            name, v = payload
            if v != version[name]:
                continue
            handle(name, engines[name].advance(now))
            refresh(name)
    return res


def summarise(res: Result, slo_s: float = 2.0, window: tuple | None = None) -> dict:
    recs = res.records
    if not recs:
        return {}
    ttft = [r[5] for r in recs]
    prompt = sum(r[3] for r in recs) or 1
    return {
        "requests": len(recs),
        "ttft_p50_s": pct(ttft, 50), "ttft_p95_s": pct(ttft, 95), "ttft_p99_s": pct(ttft, 99),
        "e2e_p50_s": pct([r[6] for r in recs], 50),
        # all model time in a conversation, waiting and generating; tool and thinking gaps excluded
        "model_s_per_conversation": sum(r[6] for r in recs) / len({r[13] for r in recs}),
        "admission_wait_p95_s": pct([r[7] for r in recs], 95),
        "reuse": sum(r[4] for r in recs) / prompt,
        "prefill_tokens_per_request": res.prefill_tokens / len(recs),
        "slo_attainment": sum(1 for x in ttft if x <= slo_s) / len(ttft),
        "cross_site_share": sum(1 for r in recs if r[8]) / len(recs),
        "egress_usd_per_million_requests": res.cross_site_bytes / 1e9 * EGRESS_USD_PER_GB / len(recs) * 1e6,
    }
