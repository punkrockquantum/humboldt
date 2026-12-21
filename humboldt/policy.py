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

    def observe_service(self, seconds: float, alpha: float = 0.1) -> None:
        self.avg_service_s = (1 - alpha) * self.avg_service_s + alpha * seconds


@dataclass
class RouteRequest:
    client_region: str
    prompt_tokens: int
    block_hashes: Sequence
    session_key: str = ""
    max_output_tokens: int = 256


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

    def __init__(self, backends: Sequence[BackendState], rtt_ms: dict, index: PrefixIndex):
        self.backends = list(backends)
        self.by_name = {b.name: b for b in self.backends}
        self.rtt_ms = rtt_ms      # {(client_region, site): ms}
        self.index = index

    def rtt_s(self, region: str, site: str) -> float:
        if (region, site) in self.rtt_ms:
            return self.rtt_ms[(region, site)] / 1000.0
        if (site, region) in self.rtt_ms:
            return self.rtt_ms[(site, region)] / 1000.0
        return 0.0 if region == site else 0.1

    def healthy(self, tier: Optional[str] = None) -> list[BackendState]:
        return [b for b in self.backends if b.healthy and (tier is None or b.tier == tier)]


class Policy:
    name = "base"

    def choose(self, req: RouteRequest, view: ClusterView, exclude: set = frozenset()) -> Decision:
        raise NotImplementedError


class RoundRobin(Policy):
    name = "round_robin"

    def __init__(self):
        self._rr = itertools.count()

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own") if b.name not in exclude] or \
               [b for b in view.healthy() if b.name not in exclude]
        b = pool[next(self._rr) % len(pool)]
        return Decision(b.name, self.name, reason="rotate")


class LeastLoaded(Policy):
    name = "least_loaded"

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own") if b.name not in exclude] or \
               [b for b in view.healthy() if b.name not in exclude]
        b = min(pool, key=lambda b: (b.inflight / b.slots, b.name))
        return Decision(b.name, self.name, reason="fewest in-flight")


class GeoRoundRobin(Policy):
    name = "geo_round_robin"

    def __init__(self):
        self._rr = itertools.count()

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own") if b.name not in exclude] or \
               [b for b in view.healthy() if b.name not in exclude]
        nearest = min(view.rtt_s(req.client_region, b.site) for b in pool)
        local = [b for b in pool if view.rtt_s(req.client_region, b.site) <= nearest + 1e-9]
        b = local[next(self._rr) % len(local)]
        return Decision(b.name, self.name, reason=f"nearest site {b.site}")


class GeoLeastLoaded(Policy):
    """Nearest site, then fewest in-flight requests: a typical production setup
    (geo DNS in front of an Envoy / Kubernetes least-request balancer)."""

    name = "geo_least_loaded"

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own") if b.name not in exclude] or \
               [b for b in view.healthy() if b.name not in exclude]
        nearest = min(view.rtt_s(req.client_region, b.site) for b in pool)
        local = [b for b in pool if view.rtt_s(req.client_region, b.site) <= nearest + 1e-9]
        b = min(local, key=lambda b: (b.inflight / b.slots, b.name))
        return Decision(b.name, self.name, reason=f"nearest site {b.site}, least loaded")


class Humboldt(Policy):
    """Cache-, load- and network-aware routing on expected TTFT."""

    name = "humboldt"

    def __init__(self, ttft_slo_s: float = 2.0, overload_factor: float = 1.5,
                 load_weight: float = 0.25):
        self.ttft_slo_s = ttft_slo_s
        self.overload_factor = overload_factor   # never queue beyond slots * factor
        # Penalty for utilisation below saturation. Without it, cache affinity
        # piles sessions onto whichever GPU warmed up first (hot-spotting).
        self.load_weight = load_weight

    def estimate(self, req: RouteRequest, b: BackendState, view: ClusterView) -> tuple[float, int]:
        cached_blocks = view.index.match(b.name, req.block_hashes)
        cached = min(req.prompt_tokens, cached_blocks * b.block_tokens)
        uncached = max(1, req.prompt_tokens - cached)
        waiting = b.reported_waiting if b.reported_waiting is not None else max(0, b.inflight - b.slots + 1)
        queue_s = waiting * b.avg_service_s / b.slots
        prefill_s = uncached / b.prefill_tps
        return view.rtt_s(req.client_region, b.site) + queue_s + prefill_s, cached

    def _best(self, req, view, pool):
        scored = {}
        for b in pool:
            est, cached = self.estimate(req, b, view)
            util = b.inflight / b.slots
            score = est + self.load_weight * util * b.avg_service_s
            if b.inflight >= b.slots * self.overload_factor:
                score += 1000.0   # hard back-pressure: never pile onto a full GPU
            scored[b.name] = (score, cached, util)
        # ties (e.g. a brand-new session, nothing cached) go to the least-loaded
        name = min(scored, key=lambda n: (round(scored[n][0], 3), scored[n][2], n))
        return name, {k: v[:2] for k, v in scored.items()}

    def choose(self, req, view, exclude=frozenset()):
        own = [b for b in view.healthy("own") if b.name not in exclude]
        partner = [b for b in view.healthy("partner") if b.name not in exclude]
        name, scored = self._best(req, view, own or partner)
        reason = "lowest expected TTFT"
        if partner and own and scored[name][0] > self.ttft_slo_s:
            p_name, p_scored = self._best(req, view, partner)
            if p_scored[p_name][0] < scored[name][0]:
                name, scored = p_name, {**scored, **p_scored}
                reason = "spillover: own capacity would miss SLO"
        est, cached = scored[name]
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
        pool = [b for b in view.healthy("own") if b.name not in exclude] or \
               [b for b in view.healthy() if b.name not in exclude]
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

    def choose(self, req, view, exclude=frozenset()):
        pool = [b for b in view.healthy("own") if b.name not in exclude] or \
               [b for b in view.healthy() if b.name not in exclude]
        nearest = min(view.rtt_s(req.client_region, b.site) for b in pool)
        local = [b for b in pool if view.rtt_s(req.client_region, b.site) <= nearest + 1e-9]
        name, scored = self._best(req, view, local)
        est, cached = scored[name]
        return Decision(name, self.name, est_ttft_s=round(est, 4), est_cached_tokens=cached,
                        reason="lowest expected TTFT in nearest site")


POLICIES = {
    "round_robin": RoundRobin,
    "least_loaded": LeastLoaded,
    "geo_round_robin": GeoRoundRobin,
    "geo_least_loaded": GeoLeastLoaded,
    "session_affinity": SessionAffinity,
    "cache_aware_local": CacheAwareLocal,
    "humboldt": Humboldt,
}


def make_policy(name: str, **kw) -> Policy:
    cls = POLICIES[name]
    return cls(**{k: v for k, v in kw.items() if v is not None}) if issubclass(cls, Humboldt) else cls()
