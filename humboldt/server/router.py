"""Live routing state: servers, what each has cached, policies, statistics."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from collections import deque

from fastapi import HTTPException

from .. import rollout
from ..config import GatewayConfig
from ..kvtiers import TieredCache, TierSpec
from ..policy import POLICIES, BackendState, ClusterView, make_policy
from ..prefix import LRUBlockCache, PrefixIndex
from ..stats import ArmStats
from ..workflows import Workflows


class Router:
    def __init__(self, cfg: GatewayConfig):
        self.cfg = cfg
        self.backend_cfg = {b.name: b for b in cfg.backends}
        self.states = [self._state_for(b) for b in cfg.backends]
        self.index = PrefixIndex({b.name: int(b.cache_tokens * cfg.index_capacity_factor) // cfg.block_tokens
                                  for b in cfg.backends})
        self.view = ClusterView(self.states, cfg.rtt_ms, self.index, self.build_tiers())
        self.apply_residency()
        kw = {"ttft_slo_s": cfg.ttft_slo_s, "load_weight": cfg.load_weight}
        self.policies = {n: make_policy(n, **kw) for n in POLICIES}
        self.arms: dict[str, ArmStats] = {}
        self.market: dict = {}
        self.shadow = rollout.Shadow()
        self.workflows = Workflows()
        self.decisions: deque = deque(maxlen=500)

    def arm_for(self, session_key: str, override: str | None) -> str:
        if override:
            if not self.cfg.allow_policy_override:
                raise HTTPException(403, "This gateway does not allow choosing a routing policy per request.")
            if override not in self.policies:
                raise HTTPException(400, f"Unknown policy {override}.")
            return override
        if self.cfg.rollout:
            return rollout.arm(self.cfg, session_key)[0]
        ab = self.cfg.ab_test
        if ab.enabled:
            bucket = int(hashlib.sha1(session_key.encode()).hexdigest(), 16) % 100
            return self.cfg.policy if bucket < ab.treatment_pct else ab.control_policy
        return self.cfg.policy

    def _tiered(self) -> bool:
        return self.cfg.site_cache_tokens > 0 or any(b.cpu_cache_tokens or b.blend for b in self.cfg.backends)

    def build_tiers(self):
        """Router-side view of engine KV tiers (CPU memory, site store), if any are configured."""
        if not self._tiered():
            return None
        cfg = self.cfg
        specs = {b.name: TierSpec(b.cpu_cache_tokens, blend=b.blend, site_load_tps=cfg.site_load_tps) for b in cfg.backends}
        sites = {b.site for b in cfg.backends}
        return TieredCache({b.name: b.cache_tokens for b in cfg.backends}, specs, {b.name: b.site for b in cfg.backends},
                           {s: cfg.site_cache_tokens for s in sites}, cfg.block_tokens, cfg.index_capacity_factor)

    def apply_residency(self) -> None:
        self.view.allowed_sites = {r: set(s) for r, s in self.cfg.data_residency.items()} or None

    def record(self, name: str, hashes, chunks=()) -> None:
        self.index.record(name, hashes)
        if self.view.tiers is not None:
            self.view.tiers.store(name, hashes, chunks)

    # ---- live changes from the console -------------------------------------
    def _state_for(self, b) -> BackendState:
        st = BackendState(b.name, b.site, b.slots, b.prefill_tps, b.decode_tps,
                          self.cfg.block_tokens, b.tier, b.cost_per_hour)
        if b.gpu != "api":
            st.pending_prefill = 0.0      # tracked by the router: prompt tokens sent and not yet processed
        return st

    def upsert_backend(self, b) -> None:
        cap = int(b.cache_tokens * self.cfg.index_capacity_factor) // self.cfg.block_tokens
        old = self.view.by_name.get(b.name)
        st = self._state_for(b)
        if old:
            # update in place: requests in flight hold this object and settle their counts on it
            for f in ("site", "slots", "prefill_tps", "decode_tps", "block_tokens", "tier", "cost_per_hour"):
                setattr(old, f, getattr(st, f))
            old.pending_prefill = None if st.pending_prefill is None else float(sum(old.unread.values()))
            self.cfg.backends = [b if x.name == b.name else x for x in self.cfg.backends]
        else:
            self.states.append(st)
            self.cfg.backends.append(b)
        self.backend_cfg[b.name] = b
        if b.name not in self.index.caches or self.index.caches[b.name].capacity != cap:
            self.index.caches[b.name] = LRUBlockCache(cap)
        self.view.backends = self.states
        self.view.by_name = {s.name: s for s in self.states}
        self.view.tiers = self.build_tiers()   # tier settings may have changed; rebuild the estimate

    def remove_backend(self, name: str) -> None:
        self.states = [s for s in self.states if s.name != name]
        self.cfg.backends = [b for b in self.cfg.backends if b.name != name]
        self.backend_cfg.pop(name, None)
        self.index.caches.pop(name, None)
        self.view.backends = self.states
        self.view.by_name = {s.name: s for s in self.states}
        self.view.tiers = self.build_tiers()

    def rebuild_policies(self) -> None:
        kw = {"ttft_slo_s": self.cfg.ttft_slo_s, "load_weight": self.cfg.load_weight}
        self.policies = {n: make_policy(n, **kw) for n in POLICIES}

    def stats(self, name: str) -> ArmStats:
        return self.arms.setdefault(name, ArmStats())

    def reset(self):
        self.index.clear()
        if self.view.tiers is not None:
            self.view.tiers.clear()
        self.arms.clear()
        self.workflows.reset()
        self.decisions.clear()
        self.shadow = rollout.Shadow()
        if self._results_file():
            self._results_file().unlink(missing_ok=True)
        for s in self.states:
            s.inflight = 0
            s.unread.clear()
            if s.pending_prefill is not None:
                s.pending_prefill = 0.0

    # ---- pilot measurements survive a restart (timings and hashed ids only, never content)
    def _results_file(self) -> Path | None:
        p = Path(self.cfg.config_path) if self.cfg.config_path else None
        return p.with_name(f".{p.stem}.results.json") if p else None

    def save_results(self) -> None:
        f = self._results_file()
        if not f or not self.cfg.rollout or not any(a.requests for a in self.arms.values()):
            return
        tmp = f.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump({name: a.dump() for name, a in self.arms.items()}, fh)
        os.replace(tmp, f)

    def load_results(self) -> None:
        f = self._results_file()
        if f and self.cfg.rollout and f.exists():
            try:
                self.arms.update({name: ArmStats.load(d) for name, d in json.loads(f.read_text()).items()})
            except (ValueError, KeyError, TypeError):
                print(f"  Could not read {f}; starting the measurement again.", flush=True)


def session_key(headers, hashes, text) -> str:
    sk = headers.get("x-session-id")
    if sk:
        return sk
    # Same system prompt + first user turn => same conversation.
    return hashes[min(len(hashes), 4) - 1] if hashes else hashlib.sha1(text[:2048].encode()).hexdigest()


def auth_headers(b, cfg) -> dict:
    cred = cfg.credentials.get(b.credential) if b.credential else None
    key = (cred or {}).get("key") or b.api_key or (os.environ.get(b.api_key_env) if b.api_key_env else None)
    return {"authorization": f"Bearer {key}"} if key else {}
