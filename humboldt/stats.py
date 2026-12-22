"""Live A/B statistics with bootstrap confidence intervals."""
from __future__ import annotations

import math
import random
from collections import deque


def pct(values, p):
    if not values:
        return float("nan")
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _or_none(values: list, p: float):
    return pct(values, p) if values else None


class ArmStats:
    def __init__(self, maxlen: int = 20_000):
        self.ttft = deque(maxlen=maxlen)
        self.e2e = deque(maxlen=maxlen)
        self.overhead_ms = deque(maxlen=maxlen)
        self.sessions = deque(maxlen=maxlen)   # conversation of each ttft sample, for clustered bootstraps
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.cached_reported = 0
        self.workflows = deque(maxlen=maxlen)  # completed workflows: (seconds, calls, success or None)
        self.errors = 0
        self.requests = 0

    def add(self, ttft_s, e2e_s, overhead_ms, prompt_tokens, cached_tokens, session=None):
        self.requests += 1
        self.ttft.append(ttft_s)
        self.sessions.append(session)
        self.e2e.append(e2e_s)
        self.overhead_ms.append(overhead_ms)
        self.prompt_tokens += prompt_tokens
        if cached_tokens is not None:
            self.cached_reported += 1
            self.cached_tokens += cached_tokens

    def samples(self, kind: str) -> tuple[list, list]:
        """(values, conversations) for ttft or e2e, leaving out replies whose first token could not be seen."""
        pairs = [(v, s) for v, s in zip(getattr(self, kind), self.sessions) if v is not None]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    _SERIES = ("ttft", "e2e", "overhead_ms", "sessions", "workflows")
    _COUNTS = ("prompt_tokens", "cached_tokens", "cached_reported", "errors", "requests")

    def dump(self) -> dict:
        return {**{k: list(getattr(self, k)) for k in self._SERIES}, **{k: getattr(self, k) for k in self._COUNTS}}

    @classmethod
    def load(cls, d: dict) -> "ArmStats":
        a = cls()
        for k in cls._SERIES:
            getattr(a, k).extend(tuple(x) if isinstance(x, list) else x for x in d[k])
        for k in cls._COUNTS:
            setattr(a, k, int(d[k]))
        return a

    def summary(self) -> dict:
        t = self.samples("ttft")[0]
        return {
            "requests": self.requests,
            "errors": self.errors,
            "ttft_p50_s": _or_none(t, 50),
            "ttft_p95_s": _or_none(t, 95),
            "e2e_p50_s": _or_none(list(self.e2e), 50),
            "e2e_mean_s": sum(self.e2e) / len(self.e2e) if self.e2e else None,
            "router_overhead_p50_ms": _or_none(list(self.overhead_ms), 50),
            "router_overhead_p99_ms": _or_none(list(self.overhead_ms), 99),
            "cache_hit_rate": (self.cached_tokens / self.prompt_tokens)
            if self.prompt_tokens and self.cached_reported else None,
        }


def bootstrap_diff(a: list, b: list, p: float = 95, n: int = 400, seed: int = 0, min_n: int = 30) -> dict:
    """CI for (pct_p(b) - pct_p(a)) / pct_p(a): relative change of treatment b vs control a."""
    if len(a) < min_n or len(b) < min_n:
        return {"note": f"need at least {min_n} requests per arm"}
    rng = random.Random(seed)
    base = pct(a, p)
    point = (pct(b, p) - base) / base
    sims = []
    for _ in range(n):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        sims.append((pct(rb, p) - pct(ra, p)) / pct(ra, p))
    sims.sort()
    return {"relative_change": point, "ci95_low": sims[int(0.025 * n)], "ci95_high": sims[int(0.975 * n)]}


def by_session(values, sessions) -> list:
    """Group samples by conversation. Samples without a session count as their own group."""
    groups: dict = {}
    for i, (v, s) in enumerate(zip(values, sessions)):
        groups.setdefault(s if s is not None else ("_", i), []).append(v)
    return list(groups.values())


def cluster_bootstrap_diff(a_groups: list, b_groups: list, p: float | None = 95, n: int = 400,
                           seed: int = 0, level: float = 0.95) -> dict:
    """CI for the relative change in the p-th percentile of b against a, resampling whole
    conversations. Calls within one agent conversation are strongly correlated, so resampling
    single requests would make the range far too narrow. p=None compares means."""
    stat = (lambda v: sum(v) / len(v)) if p is None else (lambda v: pct(v, p))
    rng = random.Random(seed)
    flat = lambda gs: [v for g in gs for v in g]
    base = stat(flat(a_groups))
    point = (stat(flat(b_groups)) - base) / base
    sims = []
    for _ in range(n):
        ra = flat([rng.choice(a_groups) for _ in a_groups])
        rb = flat([rng.choice(b_groups) for _ in b_groups])
        pa = stat(ra)
        if pa > 0:
            sims.append((stat(rb) - pa) / pa)
    sims.sort()
    lo = (1 - level) / 2
    return {"relative_change": point, "ci_low": sims[int(lo * len(sims))],
            "ci_high": sims[min(len(sims) - 1, int((1 - lo) * len(sims)))], "level": level}
