"""Gateway configuration (YAML)."""
from __future__ import annotations

import json
import os
from dataclasses import fields, asdict, dataclass, field
from pathlib import Path

import yaml

from .catalog import estimate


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
    provider: str = "custom"          # catalogue id, for the console
    gpu: str | None = None            # catalogue id, for the console
    gpu_count: int = 1
    credential: str | None = None     # id of a saved API key (Settings in the console)
    cpu_cache_tokens: int = 0         # engine keeps KV in CPU memory too, e.g. LMCache (0 = no)
    blend: bool = False               # engine reuses cached chunks at any position, e.g. CacheBlend
    api_key: str | None = field(default=None, repr=False)   # legacy inline key; never written to YAML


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
    inference_keys_env: str | None = None           # if set, /v1 calls need one of the comma-separated keys in this variable
    admin_token_env: str | None = None              # if set, console/admin calls need this token
    config_path: str | None = None                  # where console changes are saved
    credentials: dict = field(default_factory=dict, repr=False)   # id -> {name, provider, key, added}
    site_cache_tokens: int = 0                      # KV store shared by each site's servers (0 = none)
    site_load_tps: float = 95_000.0                 # tokens/s loaded from it (~100 Gb/s for an 8B model)
    data_residency: dict = field(default_factory=dict)   # {caller region: [sites its data may go to]}; empty = no limits
    feeds: dict = field(default_factory=dict)       # live public data: see humboldt/feeds.py and the Market page
    rollout: dict = field(default_factory=dict)     # shadow / canary / split / full, with a safety switch
    pilot: dict = field(default_factory=dict)       # agreed success criteria and terms for a paid pilot


class ConfigError(ValueError):
    """Something in the config file the person can fix."""


def load_config(path: str | Path) -> GatewayConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"There is no config file at {path}. Make one with: humboldt check <server address> --write {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}")
    if not isinstance(raw, dict) or not isinstance(raw.get("backends"), list):
        raise ConfigError(f"{path} needs a list called backends, with a name, url and site for each server.")
    rows = raw.pop("backends")
    known = {f.name for f in fields(BackendConfig)} - {"api_key"}
    for i, b in enumerate(rows, 1):
        missing = [k for k in ("name", "url", "site") if not isinstance(b, dict) or not b.get(k)]
        if missing:
            raise ConfigError(f"{path}: server {i} needs {', '.join(missing)}.")
        if set(b) - known:
            raise ConfigError(f"{path}: server {b['name']} has settings that don't exist: {', '.join(sorted(set(b) - known))}.")
    if len({b["name"] for b in rows}) < len(rows):
        raise ConfigError(f"{path}: two servers have the same name.")
    extra = set(raw) - {f.name for f in fields(GatewayConfig)} - {"credentials", "config_path"}
    if extra:
        raise ConfigError(f"{path} has settings that don't exist: {', '.join(sorted(extra))}.")
    backends = [BackendConfig(**b) for b in rows]
    rtt = {}
    for region, sites in (raw.pop("rtt_ms", {}) or {}).items():
        for site, ms in sites.items():
            rtt[(region, site)] = float(ms)
    for given, b in zip(rows, backends):          # numbers left out are estimated from the GPU and model
        if b.gpu != "api" and b.gpu and b.model:
            est = estimate(b.gpu, b.model, b.gpu_count if "gpu_count" in given else None)
            for k in ("slots", "prefill_tps", "decode_tps", "cache_tokens"):
                if k not in given:
                    setattr(b, k, est[k])
    ab = ABConfig(**(raw.pop("ab_test", {}) or {}))
    cfg = GatewayConfig(backends=backends, rtt_ms=rtt, ab_test=ab, config_path=str(path), **raw)
    secrets = _secrets_path(path)
    if secrets.exists():
        data = json.loads(secrets.read_text())
        cfg.credentials = data.get("credentials", {})
        for b in cfg.backends:
            b.api_key = data.get("backend_keys", {}).get(b.name)
    return cfg


def _secrets_path(path) -> Path:
    p = Path(path)
    return p.with_name(f".{p.stem}.secrets.json")


def save_config(cfg: GatewayConfig) -> None:
    """Write console changes back to YAML; API keys go to a separate 0600 file."""
    if not cfg.config_path:
        return
    backends = []
    for b in cfg.backends:
        d = {k: v for k, v in asdict(b).items() if k != "api_key" and v is not None}
        backends.append(d)
    rtt: dict = {}
    for (region, site), ms in cfg.rtt_ms.items():
        rtt.setdefault(region, {})[site] = ms
    out = {k: v for k, v in asdict(cfg).items()
           if k not in ("backends", "rtt_ms", "ab_test", "config_path", "time_scale", "credentials") and v is not None}
    out.update({"ab_test": asdict(cfg.ab_test), "rtt_ms": rtt, "backends": backends})
    p = Path(cfg.config_path)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(yaml.safe_dump(out, sort_keys=False))
    if p.exists():
        os.chmod(tmp, p.stat().st_mode & 0o777)
    os.replace(tmp, p)                      # never leave a half-written config
    save_secrets(cfg)


def save_secrets(cfg: GatewayConfig) -> None:
    """API keys live only in a 0600 file beside the config, never in the YAML."""
    if not cfg.config_path:
        return
    data = {"credentials": cfg.credentials,
            "backend_keys": {b.name: b.api_key for b in cfg.backends if b.api_key}}
    sp = _secrets_path(cfg.config_path)
    if data["credentials"] or data["backend_keys"]:
        fd = os.open(sp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.chmod(sp, 0o600)
    elif sp.exists():
        sp.unlink()
