"""Loops that run beside the gateway: server metrics and public market data."""
from __future__ import annotations

import asyncio

import httpx

from .. import catalog as cat
from .. import feeds
from .router import Router


def parse_prometheus(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        try:
            name, value = line.rsplit(" ", 1)
            out[name.split("{")[0]] = float(value)
        except ValueError:
            continue
    return out


async def feeds_loop(router: Router, client: httpx.AsyncClient):
    while True:
        fc = router.cfg.feeds or {}
        if fc.get("enabled"):
            def key(cid):
                return (router.cfg.credentials.get(cid) or {}).get("key") if cid else None
            router.market = await feeds.fetch_all(client, fc.get("openrouter_models") or [], key(fc.get("openrouter_credential")),
                                                  key(fc.get("shadeform_credential")), bool(fc.get("carbon", True)))
            for st in router.states:
                b = router.backend_cfg.get(st.name)
                if b is not None and b.gpu == "api":
                    label = cat.PROVIDERS.get(b.provider, {}).get("label", b.provider).split()[0]
                    st.external_ttft_s = feeds.provider_ttft_s(router.market, label, b.model)
        await asyncio.sleep(max(60, float(fc.get("refresh_s", 300))))


async def scrape(router: Router, client: httpx.AsyncClient, st) -> None:
    b = router.backend_cfg.get(st.name)
    if b is None:
        return
    try:
        r = await client.get(b.url.rstrip("/") + "/metrics", timeout=2.0)
        m = parse_prometheus(r.text) if r.status_code == 200 else {}
        if "vllm:num_requests_waiting" in m:
            st.reported_waiting = int(m["vllm:num_requests_waiting"])
        for k in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):   # name varies by vLLM version
            if k in m:
                st.kv_usage = float(m[k])
                break
        st.healthy = True
    except (httpx.HTTPError, ValueError, OverflowError):
        st.healthy = False


async def scrape_loop(router: Router, client: httpx.AsyncClient):
    while True:                                # all at once, so one slow server does not delay the others
        await asyncio.gather(*(scrape(router, client, st) for st in list(router.states)))
        await asyncio.sleep(router.cfg.scrape_interval_s)


async def save_loop(router: Router):
    while True:
        await asyncio.sleep(60)
        router.save_results()
