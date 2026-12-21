"""Live public data that informs routing and the console.

  OpenRouter model endpoints: live per-provider time to first token (p50-p99 over
    the last 30 minutes), throughput and uptime for a model. Latency figures need an
    OpenRouter API key (save one in Settings).
    GET https://openrouter.ai/api/v1/models/{author}/{slug}/endpoints
  Shadeform instance types: live GPU prices and availability by cloud and region,
    across many GPU clouds. No key needed for the listing.
    GET https://api.shadeform.ai/v1/instances/types
  UK grid carbon intensity (National Energy System Operator), by region, CC BY 4.0,
    no key. https://api.carbonintensity.org.uk/regional

Parsers are pure functions over the documented response shapes, so they are tested
without network access. The gateway fetches on a timer (config `feeds:`) and serves
the merged snapshot at /humboldt/market.
"""
from __future__ import annotations

import time

import httpx

OPENROUTER = "https://openrouter.ai/api/v1/models/{model}/endpoints"
SHADEFORM = "https://api.shadeform.ai/v1/instances/types"
CARBON_UK = "https://api.carbonintensity.org.uk/regional"


def parse_openrouter(model: str, payload: dict) -> list[dict]:
    rows = []
    for e in ((payload or {}).get("data") or {}).get("endpoints") or []:
        lat = e.get("latency_last_30m") or {}
        thr = e.get("throughput_last_30m") or {}
        price = e.get("pricing") or {}
        rows.append({
            "model": model, "provider": e.get("provider_name") or e.get("name"),
            "ttft_p50_ms": lat.get("p50"), "ttft_p90_ms": lat.get("p90"), "ttft_p99_ms": lat.get("p99"),
            "throughput_p50": thr.get("p50"), "uptime_30m": e.get("uptime_last_30m"),
            "price_prompt_per_mtok": _per_mtok(price.get("prompt")),
            "price_completion_per_mtok": _per_mtok(price.get("completion")),
            "quantization": e.get("quantization"), "context_length": e.get("context_length"),
            "status": e.get("status"),
        })
    return rows


def _per_mtok(v):
    try:
        return round(float(v) * 1e6, 4)
    except (TypeError, ValueError):
        return None


def parse_shadeform(payload: dict) -> list[dict]:
    """One row per GPU type, cloud and region with an on-demand offer. Prices per GPU-hour in USD."""
    rows = []
    for t in (payload or {}).get("instance_types") or []:
        cfg = t.get("configuration") or {}
        n = t.get("num_gpus") or 1
        cents = t.get("hourly_price")
        for a in t.get("availability") or []:
            if a.get("rental_type", "on_demand") != "on_demand":
                continue
            rows.append({
                "cloud": t.get("cloud"), "region": a.get("region"), "region_name": a.get("display_name"),
                "gpu_type": cfg.get("gpu_type") or t.get("gpu_type"), "num_gpus": n,
                "vram_gb": cfg.get("vram_per_gpu_in_gb"), "interconnect": t.get("interconnect"),
                "usd_per_gpu_hour": round(cents / 100 / n, 3) if isinstance(cents, (int, float)) else None,
                "available": bool(a.get("available")),
            })
    return rows


def cheapest_by_gpu(rows: list[dict], available_only: bool = True) -> list[dict]:
    best = {}
    for r in rows:
        if (available_only and not r["available"]) or r["usd_per_gpu_hour"] is None:
            continue
        k = r["gpu_type"]
        if k not in best or r["usd_per_gpu_hour"] < best[k]["usd_per_gpu_hour"]:
            best[k] = r
    return sorted(best.values(), key=lambda r: r["usd_per_gpu_hour"])


def parse_carbon_uk(payload: dict) -> list[dict]:
    rows = []
    for block in (payload or {}).get("data") or []:
        for r in block.get("regions") or []:
            i = r.get("intensity") or {}
            rows.append({"region": r.get("shortname"), "gco2_per_kwh": i.get("forecast"), "index": i.get("index"),
                         "from": block.get("from"), "to": block.get("to")})
    return rows


async def fetch_all(client: httpx.AsyncClient, models: list[str], openrouter_key: str | None,
                    shadeform_key: str | None, carbon: bool) -> dict:
    """Fetch every enabled feed; a failing feed reports its error instead of breaking the rest."""
    out = {"fetched_at": time.time(), "openrouter": [], "gpus": [], "carbon_uk": [], "errors": {}}
    for m in models:
        try:
            h = {"authorization": f"Bearer {openrouter_key}"} if openrouter_key else {}
            r = await client.get(OPENROUTER.format(model=m), headers=h, timeout=15)
            r.raise_for_status()
            out["openrouter"] += parse_openrouter(m, r.json())
        except (httpx.HTTPError, ValueError) as e:
            out["errors"][f"openrouter:{m}"] = _err(e)
    try:
        h = {"x-api-key": shadeform_key} if shadeform_key else {}
        r = await client.get(SHADEFORM, headers=h, params={"sort": "price"}, timeout=20)
        r.raise_for_status()
        out["gpus"] = parse_shadeform(r.json())
    except (httpx.HTTPError, ValueError) as e:
        out["errors"]["shadeform"] = _err(e)
    if carbon:
        try:
            r = await client.get(CARBON_UK, timeout=15)
            r.raise_for_status()
            out["carbon_uk"] = parse_carbon_uk(r.json())
        except (httpx.HTTPError, ValueError) as e:
            out["errors"]["carbon_uk"] = _err(e)
    return out


def _err(e: Exception) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        code = e.response.status_code
        if code in (401, 403):
            return f"refused ({code}): check the API key in Settings"
        return f"answered {code}"
    return type(e).__name__


def provider_ttft_s(snapshot: dict, provider_label: str, model: str | None) -> float | None:
    """Live median time to first token for a provider (and model, if given), in seconds."""
    if not snapshot:
        return None
    rows = [r for r in snapshot.get("openrouter") or []
            if r["ttft_p50_ms"] is not None and provider_label.lower() in str(r["provider"]).lower()
            and (not model or model.split("/")[-1].lower() in r["model"].lower())]
    if not rows:
        return None
    return min(r["ttft_p50_ms"] for r in rows) / 1000
