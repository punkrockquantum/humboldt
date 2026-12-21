"""Routing policies.

The same policy code runs in the simulator and in the live gateway. Both build
a `ClusterView` and ask a policy to pick a backend for a `RouteRequest`.

Baselines (how GPU clouds commonly balance inference today):
  round_robin      - rotate across every backend
  least_loaded     - fewest in-flight requests
  geo_round_robin  - nearest site, then rotate within it
  geo_least_loaded - nearest site, then fewest in-flight (Envoy / k8s least-request)

Humboldt:
  humboldt         - minimise *expected time to first token*:
                       network RTT + queue wait + prefill of the uncached part
                     with the cached part estimated from the prefix index, and
                     partner (spillover) capacity only when own capacity would
                     miss the latency SLO.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .prefix import PrefixIndex


@dataclass
class BackendState:
    name: str
    site: str
    slots: int = 16                      # concurrent sequences it serves well
    prefill_tps: float = 4000.0          # prefill tokens/s per slot
    decode_tps: float = 50.0             # output tokens/s per sequence
    block_tokens: int = 64
    tier: str = "own"                    # "own" or "partner"
    cost_per_hour: float = 0.0           # informational, used in reports
    healthy: bool = True
    inflight: int = 0                    # tracked by the router
    reported_waiting: Optional[int] = None   # from backend metrics, if scraped
    avg_service_s: float = 2.0           # EWMA of slot time per request
    kv_usage: Optional[float] = None     # share of GPU KV memory in use (vLLM gpu_cache_usage_perc)
    pending_prefill: Optional[float] = None   # prompt tokens queued ahead on this GPU, if known
    unread: dict = field(default_factory=dict)    # request -> prompt tokens believed uncached, until its first token
    external_ttft_s: Optional[float] = None   # live median TTFT published for an API provider (OpenRouter)

    # ---- prompt work the router has sent and not yet seen a first token for
    def sent(self, uncached: float):
        ticket = object()
        self.unread[ticket] = uncached
        if self.pending_prefill is not None:
            self.pending_prefill = sum(self.unread.values())
        return ticket

    def first_token(self, ticket) -> None:
        """Its prompt has been read (or the request failed). Safe to call twice."""
        if self.unread.pop(ticket, None) is not None and self.pending_prefill is not None:
            self.pending_prefill = float(sum(self.unread.values()))

    def observe_service(self, seconds: float, alpha: float = 0.1) -> None:
        self.avg_service_s = (1 - alpha) * self.avg_service_s + alpha * seconds


@dataclass
class RouteRequest:
    client_region: str
    prompt_tokens: int
    block_hashes: Sequence
    session_key: str = ""
    max_output_tokens: int = 256
    chunk_keys: Sequence = ()       # position-independent block keys, for engines that blend


@dataclass
class Decision:
    backend: str
    policy: str
    est_ttft_s: Optional[float] = None
    est_cached_tokens: int = 0
    reason: str = ""
    scores: dict = field(default_factory=dict)


class ClusterView:
    """What a policy may look at: backends, network RTTs, the prefix index."""

    def __init__(self, backends: Sequence[BackendState], rtt_ms: dict, index: PrefixIndex, tiers=None):
        self.backends = list(backends)
        self.by_name = {b.name: b for b in self.backends}
        self.rtt_ms = rtt_ms      # {(client_region, site): ms}
        self.index = index
        self.tiers = tiers        # optional humboldt.kvtiers.TieredCache: CPU and site-shared tiers
        self.allowed_sites = None # optional {caller region: set of sites its data may go to}

    def rtt_s(self, region: str, site: str) -> float:
        if (region, site) in self.rtt_ms:
            return self.rtt_ms[(region, site)] / 1000.0
        if (site, region) in self.rtt_ms:
            return self.rtt_ms[(site, region)] / 1000.0
        return 0.0 if region == site else 0.1

    def healthy(self, tier: Optional[str] = None, region: Optional[str] = None) -> list[BackendState]:
        """Healthy backends, limited to the sites a caller's data may go to when residency rules apply."""
        allowed = self.allowed_sites.get(region) if (self.allowed_sites and region) else None
        return [b for b in self.backends if b.healthy and (tier is None or b.tier == tier)
                and (allowed is None or b.site in allowed)]


class Policy:
    name = "base"

    def choose(self, req: RouteRequest, view: ClusterView, exclude: set = frozenset()) -> Decision:
        raise NotImplementedError


class RoundRobin(Policy):
    name = "round_robin"

    def __init__(self):
        self._rr = itertools.count()

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own", req.client_region) if b.name not in exclude] or \
               [b for b in view.healthy(None, req.client_region) if b.name not in exclude]
        b = pool[next(self._rr) % len(pool)]
        return Decision(b.name, self.name, reason="rotate")


class LeastLoaded(Policy):
    name = "least_loaded"

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own", req.client_region) if b.name not in exclude] or \
               [b for b in view.healthy(None, req.client_region) if b.name not in exclude]
        b = min(pool, key=lambda b: (b.inflight / b.slots, b.name))
        return Decision(b.name, self.name, reason="fewest in-flight")


class GeoRoundRobin(Policy):
    name = "geo_round_robin"

    def __init__(self):
        self._rr = itertools.count()

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own", req.client_region) if b.name not in exclude] or \
               [b for b in view.healthy(None, req.client_region) if b.name not in exclude]
        nearest = min(view.rtt_s(req.client_region, b.site) for b in pool)
        local = [b for b in pool if view.rtt_s(req.client_region, b.site) <= nearest + 1e-9]
        b = local[next(self._rr) % len(local)]
        return Decision(b.name, self.name, reason=f"nearest site {b.site}")


class GeoLeastLoaded(Policy):
    """Nearest site, then fewest in-flight requests: a typical production setup
    (geo DNS in front of an Envoy / Kubernetes least-request balancer)."""

    name = "geo_least_loaded"

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own", req.client_region) if b.name not in exclude] or \
               [b for b in view.healthy(None, req.client_region) if b.name not in exclude]
        nearest = min(view.rtt_s(req.client_region, b.site) for b in pool)
        local = [b for b in pool if view.rtt_s(req.client_region, b.site) <= nearest + 1e-9]
        b = min(local, key=lambda b: (b.inflight / b.slots, b.name))
        return Decision(b.name, self.name, reason=f"nearest site {b.site}, least loaded")


class Humboldt(Policy):
    """Cache-, load- and network-aware routing on expected TTFT."""

    name = "humboldt"

    def __init__(self, ttft_slo_s: float = 2.0, overload_factor: float = 1.5,
                 load_weight: float = 0.25, cross_site_util: float = 0.85, cross_site_min_s: float = 0.05,
                 delay_weight: float = 1.0, cold_spread_s: float = 0.05):
        self.ttft_slo_s = ttft_slo_s
        self.overload_factor = overload_factor   # never queue beyond slots * factor
        # Penalty for utilisation below saturation. Without it, cache affinity
        # piles sessions onto whichever GPU warmed up first (hot-spotting).
        self.load_weight = load_weight
        # What a request costs everyone else: while a GPU reads new prompt tokens, every request
        # generating there slows down. 1.0 charges that delay at face value (prompt-reading time
        # x requests in flight), which is what makes whole conversations faster, not only first tokens.
        self.delay_weight = delay_weight
        # Conversations with little cached anywhere go, by up to this many seconds of preference, to
        # the server that least recently took one, so cold starts do not pile onto one GPU
        # (llm-d's no-hit scorer applies the same idea within a site).
        self.cold_spread_s = cold_spread_s
        self._last_cold: dict = {}
        self._cold_n = 0
        # Leaving the caller's nearest site: when that site is busy (mean utilisation at or
        # above cross_site_util), balance load across sites on the full score; otherwise move
        # only for a predicted wait at least cross_site_min_s shorter. None disables the rule.
        self.cross_site_util = cross_site_util
        self.cross_site_min_s = cross_site_min_s
        # How many different conversations have used each prompt block. Content many
        # conversations share (documents, common system prompts) is worth caching in
        # every site; following it abroad would leave the caller's site cold for good.
        self._seen: dict = {}
        self.shared_after = 3

    def _note_sharing(self, req: RouteRequest) -> None:
        seen = self._seen
        if len(seen) > 2_000_000:
            seen.clear()
        for h in req.block_hashes:
            last, n = seen.get(h, (None, 0))
            if last != req.session_key:
                seen[h] = (req.session_key, n + 1)

    def _cached_blocks(self, view: ClusterView, name: str, req: RouteRequest) -> int:
        if view.tiers is not None and name in view.tiers.gpu:
            return sum(view.tiers.lookup(name, req.block_hashes)[:3])
        return view.index.match(name, req.block_hashes)

    def _mostly_shared(self, view: ClusterView, req: RouteRequest, local: str, remote: str) -> bool:
        """Is the context the remote GPU has, and the local one lacks, mostly widely shared?"""
        a, b = self._cached_blocks(view, local, req), self._cached_blocks(view, remote, req)
        extra = req.block_hashes[a:b]
        if not extra:
            return False
        shared = sum(1 for h in extra if self._seen.get(h, (None, 0))[1] >= self.shared_after)
        return shared >= 0.5 * len(extra)

    def estimate(self, req: RouteRequest, b: BackendState, view: ClusterView) -> tuple[float, int]:
        if b.external_ttft_s is not None:
            # a managed API: use its live published time to first token rather than a GPU model
            return view.rtt_s(req.client_region, b.site) + b.external_ttft_s, 0
        if b.pending_prefill is not None:
            # engine reports the prompt work queued ahead; admission waits add the old estimate
            queue_s = b.pending_prefill / b.prefill_tps
            if b.reported_waiting:
                queue_s += b.reported_waiting * b.avg_service_s / b.slots
        else:
            # the router's own in-flight count is current; a scraped queue length can be seconds old,
            # so take whichever is larger rather than trusting a stale "empty" reading
            waiting = max(b.reported_waiting or 0, b.inflight - b.slots + 1, 0)
            queue_s = waiting * b.avg_service_s / b.slots
        tiers = view.tiers
        if tiers is not None and b.name in tiers.gpu:
            from .kvtiers import prefill_seconds
            hit = tiers.lookup(b.name, req.block_hashes, req.chunk_keys)
            prefill_s, cached = prefill_seconds(req.prompt_tokens, hit, b.prefill_tps, tiers.specs[b.name], b.block_tokens)
        else:
            cached_blocks = view.index.match(b.name, req.block_hashes)
            cached = min(req.prompt_tokens, cached_blocks * b.block_tokens)
            prefill_s = max(1, req.prompt_tokens - cached) / b.prefill_tps
        return view.rtt_s(req.client_region, b.site) + queue_s + prefill_s, cached

    def _best(self, req, view, pool):
        scored = {}
        for b in pool:
            est, cached = self.estimate(req, b, view)
            util = b.inflight / b.slots
            score = est + self.load_weight * util * b.avg_service_s
            if b.external_ttft_s is None:
                read_s = max(1, req.prompt_tokens - cached) / b.prefill_tps
                score += self.delay_weight * read_s * b.inflight
            if b.inflight >= b.slots * self.overload_factor:
                score += 1000.0   # hard back-pressure: never pile onto a full GPU
            scored[b.name] = (score, cached, util, est)
        if self.cold_spread_s and scored and max(v[1] for v in scored.values()) < 0.5 * req.prompt_tokens:
            order = sorted(scored, key=lambda n: self._last_cold.get(n, -1))
            for i, n in enumerate(order):
                v = scored[n]
                scored[n] = (v[0] + self.cold_spread_s * i / max(1, len(order) - 1), *v[1:])
        # ties (e.g. a brand-new session, nothing cached) go to the least-loaded
        name = min(scored, key=lambda n: (round(scored[n][0], 3), scored[n][2], n))
        self._est = {k: v[3] for k, v in scored.items()}   # predicted TTFT, without the load-spreading term
        return name, {k: v[:2] for k, v in scored.items()}

    def choose(self, req, view, exclude=frozenset()):
        if not exclude:
            self._note_sharing(req)
        own = [b for b in view.healthy("own", req.client_region) if b.name not in exclude]
        partner = [b for b in view.healthy("partner", req.client_region) if b.name not in exclude]
        name, scored = self._best(req, view, own or partner)
        reason = "lowest expected TTFT"
        if own and self.cross_site_util is not None:
            near = min(view.rtt_s(req.client_region, b.site) for b in own)
            local = [b for b in own if view.rtt_s(req.client_region, b.site) <= near + 1e-9]
            if name not in {b.name for b in local}:
                site_util = sum(b.inflight / b.slots for b in local) / len(local)
                ln = min((b.name for b in local), key=lambda n: (round(scored[n][0], 3), n))
                if site_util >= self.cross_site_util:
                    reason = "nearest site busy: balancing across sites"
                elif self._est[name] < self._est[ln] - self.cross_site_min_s and \
                        not self._mostly_shared(view, req, ln, name):
                    reason = "another site holds this conversation and answers sooner"
                else:
                    name, reason = ln, "lowest expected TTFT in nearest site"
        own_est = self._est
        if partner and own and self._est.get(name, scored[name][0]) > self.ttft_slo_s:
            p_name, p_scored = self._best(req, view, partner)
            if p_scored[p_name][0] < scored[name][0]:
                name, scored = p_name, {**scored, **p_scored}
                reason = "spillover: own capacity would miss SLO"
        cached = scored[name][1]
        est = {**self._est, **own_est}[name]       # the plain prediction, without the penalties used to rank
        if cached < 0.5 * req.prompt_tokens:
            self._cold_n += 1
            self._last_cold[name] = self._cold_n
        if cached:
            reason += f", reuses ~{cached} cached tokens"
        return Decision(name, self.name, est_ttft_s=round(est, 4), est_cached_tokens=cached,
                        reason=reason, scores={k: round(v[0], 4) for k, v in scored.items()})


class SessionAffinity(Policy):
    """Sticky sessions: nearest site, then a consistent hash of the session id,
    falling back to the least-loaded GPU when the sticky one is full. A common
    setup (cookie or header affinity at the load balancer)."""

    name = "session_affinity"

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own", req.client_region) if b.name not in exclude] or \
               [b for b in view.healthy(None, req.client_region) if b.name not in exclude]
        nearest = min(view.rtt_s(req.client_region, b.site) for b in pool)
        local = [b for b in pool if view.rtt_s(req.client_region, b.site) <= nearest + 1e-9]
        key = req.session_key or str(req.block_hashes[:1])
        sticky = max(local, key=lambda b: hashlib.blake2b(f"{key}|{b.name}".encode(), digest_size=8).digest())
        if sticky.inflight < sticky.slots:
            return Decision(sticky.name, self.name, reason="sticky session")
        b = min(local, key=lambda b: (b.inflight / b.slots, b.name))
        return Decision(b.name, self.name, reason="sticky GPU full, least loaded")


class CacheAwareLocal(Humboldt):
    """Cache- and load-aware routing inside the nearest site only: roughly what
    open-source KV-aware routers (llm-d, NVIDIA Dynamo, SGLang router) do within
    one cluster. Humboldt without cross-site, network or spillover decisions."""

    name = "cache_aware_local"

    def __init__(self, **kw):
        super().__init__(**{"delay_weight": 0.0, "cold_spread_s": 0.0, **kw})

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own", req.client_region) if b.name not in exclude] or \
               [b for b in view.healthy(None, req.client_region) if b.name not in exclude]
        nearest = min(view.rtt_s(req.client_region, b.site) for b in pool)
        local = [b for b in pool if view.rtt_s(req.client_region, b.site) <= nearest + 1e-9]
        name, scored = self._best(req, view, local)
        est, cached = scored[name]
        return Decision(name, self.name, est_ttft_s=round(est, 4), est_cached_tokens=cached,
                        reason="lowest expected TTFT in nearest site")


class LLMD(Policy):
    """llm-d's default scheduler, ported from the Gateway API Inference Extension v1.0.0 source
    (pkg/epp/scheduling/framework/plugins): weighted sum of
      prefix-cache-scorer  3 x  matched prompt blocks / total blocks (routing-history index)
      queue-scorer         2 x  (max waiting - waiting) / (max - min), 1 when all equal
      kv-cache-utilization 2 x  1 - KV cache usage
      no-hit-lru-scorer    2 x  for requests with no prefix hit anywhere, least recently used
                                 server for a cold request scores 1, most recent 0
    max-score picker. llm-d schedules within one cluster, so each site runs its own and
    callers reach their nearest allowed site (geo DNS)."""

    name = "llmd"
    WEIGHTS = {"prefix": 3.0, "queue": 2.0, "kv": 2.0, "nohit": 2.0}

    def __init__(self):
        self._cold_order: dict = {}     # backend -> last time it took a cold request
        self._n = itertools.count()
        self._rng = random.Random(7)

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own", req.client_region) if b.name not in exclude] or \
               [b for b in view.healthy(None, req.client_region) if b.name not in exclude]
        nearest = min(view.rtt_s(req.client_region, b.site) for b in pool)
        pods = [b for b in pool if view.rtt_s(req.client_region, b.site) <= nearest + 1e-9]
        total = max(1, len(req.block_hashes))
        prefix = {b.name: view.index.match(b.name, req.block_hashes) / total for b in pods}
        q = {b.name: (b.reported_waiting if b.reported_waiting is not None else max(0, b.inflight - b.slots)) for b in pods}
        qmin, qmax = min(q.values()), max(q.values())
        cold = max(prefix.values()) == 0
        order = sorted(pods, key=lambda b: self._cold_order.get(b.name, -1))
        nohit = {b.name: (1 - i / max(1, len(pods) - 1)) if cold else 0.0 for i, b in enumerate(order)}
        w = self.WEIGHTS
        score = {}
        for b in pods:
            qs = 1.0 if qmax == qmin else (qmax - q[b.name]) / (qmax - qmin)
            kv = 1 - (b.kv_usage if b.kv_usage is not None else b.inflight / b.slots)
            score[b.name] = w["prefix"] * prefix[b.name] + w["queue"] * qs + w["kv"] * kv + w["nohit"] * nohit[b.name]
        top = max(score.values())
        name = self._rng.choice(sorted(n for n, v in score.items() if v >= top - 1e-9))   # random tie-break, as llm-d
        if cold:
            self._cold_order[name] = next(self._n)
        return Decision(name, self.name, reason=f"llm-d score {score[name]:.2f}",
                        est_cached_tokens=int(prefix[name] * req.prompt_tokens),
                        scores={k: round(v, 3) for k, v in score.items()})


POLICIES = {
    "round_robin": RoundRobin,
    "least_loaded": LeastLoaded,
    "geo_round_robin": GeoRoundRobin,
    "geo_least_loaded": GeoLeastLoaded,
    "session_affinity": SessionAffinity,
    "cache_aware_local": CacheAwareLocal,
    "llmd": LLMD,
    "humboldt": Humboldt,
}


def make_policy(name: str, **kw) -> Policy:
    cls = POLICIES[name]
    if not issubclass(cls, Humboldt):
        return cls()
    # load_weight=None means "use the default"; for the cross-site rule None means "off"
    return cls(**{k: v for k, v in kw.items() if v is not None or k == "cross_site_util"})
