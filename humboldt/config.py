"""Gateway configuration (YAML)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class BackendConfig:
    name: str
    url: str
    site: str
    slots: int = 16
    prefill_tps: float = 4000.0
    decode_tps: float = 50.0
    cache_tokens: int = 400_000
    tier: str = "own"
    cost_per_hour: float = 0.0
    model: str | None = None          # rewrite the model name for this backend
    api_key_env: str | None = None    # env var holding this backend's API key


@dataclass
class ABConfig:
    enabled: bool = False
    treatment_pct: int = 50
    control_policy: str = "geo_round_robin"


@dataclass
class GatewayConfig:
    backends: list
    policy: str = "humboldt"
    ttft_slo_s: float = 2.0
    load_weight: float | None = None
    default_region: str = "london"
    block_tokens: int = 64
    index_capacity_factor: float = 0.9
    rtt_ms: dict = field(default_factory=dict)      # {(region, site): ms}
    ab_test: ABConfig = field(default_factory=ABConfig)
    allow_policy_override: bool = False             # benchmarking only
    scrape_interval_s: float = 2.0
    request_timeout_s: float = 300.0
    max_retries: int = 2
    time_scale: float = 1.0                         # demos only: mocks running faster than real time


def load_config(path: str | Path) -> GatewayConfig:
    raw = yaml.safe_load(Path(path).read_text())
    backends = [BackendConfig(**b) for b in raw.pop("backends")]
    rtt = {}
    for region, sites in (raw.pop("rtt_ms", {}) or {}).items():
        for site, ms in sites.items():
            rtt[(region, site)] = float(ms)
    ab = ABConfig(**(raw.pop("ab_test", {}) or {}))
    return GatewayConfig(backends=backends, rtt_ms=rtt, ab_test=ab, **raw)
