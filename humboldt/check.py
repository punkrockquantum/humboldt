"""humboldt check: is a server ready for Humboldt? Optionally writes the config for you.

    humboldt check http://10.0.0.11:8000=london http://10.1.0.11:8000=virginia --gpu H100-80G --write fleet.yaml

Sends each server one short question twice (about 1,500 prompt tokens and 16 reply tokens each time) and
reads its model list and metrics. Works with vLLM, SGLang, TGI or any OpenAI-compatible endpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import httpx
import yaml

from .catalog import GPUS, MODELS
from .prefix import approx_tokens

OK, WARN, FAIL = "ok", "note", "FAIL"


def parse_target(text: str) -> tuple[str, str]:
    url, sep, site = text.rpartition("=")
    if not sep or "/" in site:
        url, site = text, "main"
    url = url.rstrip("/")
    return (url[:-3] if url.endswith("/v1") else url), site.lower()


def ask(client: httpx.Client, url: str, model: str, prompt: str) -> dict:
    """One streamed question: time to first token, and what the server says about usage."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16, "stream": True,
            "stream_options": {"include_usage": True}}
    t0, ttft, usage = time.perf_counter(), None, None
    with client.stream("POST", url + "/v1/chat/completions", json=body) as r:
        if r.status_code >= 400:
            return {"error": f"answered {r.status_code}: {r.read().decode(errors='replace')[:200]}"}
        for line in r.iter_lines():
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            try:
                ev = json.loads(line[5:])
            except ValueError:
                continue
            usage = ev.get("usage") or usage
            if ttft is None and ev.get("choices"):
                ttft = time.perf_counter() - t0
    return {"ttft": ttft, "usage": usage} if ttft is not None else {"error": "sent no reply"}


def check_server(url: str, key: str | None = None, model: str | None = None, timeout: float = 60) -> dict:
    """Returns {"ready": bool, "model": ..., "lines": [(level, text)]}."""
    lines: list = []
    say = lambda level, text: lines.append((level, text))
    done = lambda ready: {"ready": ready, "model": model, "lines": lines}
    with httpx.Client(timeout=timeout, headers={"authorization": f"Bearer {key}"} if key else {}) as c:
        try:
            r = c.get(url + "/v1/models")
        except httpx.HTTPError as e:
            say(FAIL, f"can't reach it ({type(e).__name__}). Check the address, the port and any firewall")
            return done(False)
        if r.status_code in (401, 403):
            say(FAIL, "refused the API key" if key else "needs an API key: put it in a variable and pass --key-env NAME")
            return done(False)
        try:
            served = [m["id"] for m in r.json()["data"]]
        except (ValueError, KeyError, TypeError):
            served = []
        if model and served and model not in served:
            say(FAIL, f"does not serve {model}. It serves {', '.join(served[:5])}")
            return done(False)
        model = model or (served[0] if served else None)
        if not model:
            say(FAIL, "does not list its models. Pass the name with --model")
            return done(False)
        say(OK, f"answers, and serves {model}")
        trips = []
        for _ in range(5):
            t0 = time.perf_counter()
            c.get(url + "/v1/models")
            trips.append((time.perf_counter() - t0) * 1000)
        say(OK, f"round trip from here {min(trips):.1f} ms")
        try:
            r = c.get(url + "/metrics", timeout=5)
            metrics = r.text if r.status_code == 200 else ""
        except httpx.HTTPError:
            metrics = ""
        if "vllm:num_requests_waiting" in metrics:
            say(OK, "reports vLLM metrics, so queueing outside Humboldt is visible too")
        else:
            say(WARN, "has no vLLM metrics. Humboldt will rely on its own count of the requests it sends")
        prompt = f"Reference {uuid.uuid4()}. " + "The quick brown fox jumps over the lazy dog. " * 130 + "Reply with one word."
        try:
            first, again = ask(c, url, model, prompt), ask(c, url, model, prompt)
        except httpx.HTTPError as e:
            first = again = {"error": type(e).__name__}
        bad = first.get("error") or again.get("error")
        if bad:
            say(FAIL, f"could not stream a chat reply: {bad}")
            return done(False)
        say(OK, f"streams replies. First token after {first['ttft'] * 1000:.0f} ms, then {again['ttft'] * 1000:.0f} ms for the same prompt again")
        usage = again.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached:
            say(OK, f"reuses context: {cached:,} of {usage.get('prompt_tokens', approx_tokens(prompt)):,} prompt tokens came from cache")
        elif cached == 0:
            say(WARN, "reused nothing from cache. In vLLM, turn on --enable-prefix-caching: most of the gain depends on it")
        else:
            say(WARN, "does not report reused context. In vLLM, add --enable-prompt-tokens-details to see it in the results")
    return done(True)


def config_for(targets: list, model: str | None, gpu: str | None, key_env: str | None) -> dict:
    counts, backends = {}, []
    for url, site in targets:
        counts[site] = counts.get(site, 0) + 1
        b = {"name": f"{site}-{counts[site]}", "url": url, "site": site}
        b.update({k: v for k, v in (("model", model), ("gpu", gpu), ("api_key_env", key_env)) if v})
        backends.append(b)
    sites = list(counts)
    return {"policy": "humboldt", "default_region": sites[0],
            "rtt_ms": {a: {b: 2 if a == b else 50 for b in sites} for a in sites},
            # traffic is routed the current way until you decide otherwise on the Pilot page
            "rollout": {"mode": "shadow", "control_policy": "geo_least_loaded"}, "backends": backends}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="humboldt check", description="Check that inference servers are ready for Humboldt.")
    ap.add_argument("servers", nargs="+", metavar="URL[=SITE]", help="for example http://10.0.0.11:8000=london")
    ap.add_argument("--model", help="which model to test (default: the first one listed)")
    ap.add_argument("--gpu", choices=[g for g in GPUS if g != "api"], help="sets sensible routing figures in the config")
    ap.add_argument("--key-env", metavar="NAME", help="environment variable holding the API key")
    ap.add_argument("--write", metavar="FILE", help="write a ready-to-use config if every server passes")
    a = ap.parse_args(argv)
    key = os.environ.get(a.key_env) if a.key_env else None
    if a.key_env and not key:
        print(f"The variable {a.key_env} is not set.")
        return 2
    targets, ready, model = [parse_target(s) for s in a.servers], True, a.model
    for url, site in targets:
        r = check_server(url, key, a.model)
        print(f"\n{url} ({site})")
        for level, text in r["lines"]:
            print(f"  {level:4}  {text}")
        ready, model = ready and r["ready"], model or r["model"]
    print()
    if not ready:
        print("Not ready yet. Fix the lines marked FAIL and run this again.")
        return 1
    if a.write:
        out = Path(a.write)
        if out.exists():
            print(f"All servers are ready, but {out} already exists, so nothing was written. Choose another name.")
            return 1
        out.write_text(yaml.safe_dump(config_for(targets, model, a.gpu, a.key_env), sort_keys=False))
        print(f"All servers are ready. Wrote {out}, in shadow mode: requests go to the nearest site's least-loaded server, "
              "and Humboldt only records what it would have done.")
        if len({s for _, s in targets}) > 1:
            print("Set the network times between sites (rtt_ms) before relying on cross-site routing; 50 ms is a placeholder.")
        if a.gpu and model not in MODELS:
            print(f"{model} isn't in Humboldt's catalogue, so set prefill_tps and cache_tokens for each server yourself: "
                  "the general defaults suit few real servers.")
        if not a.gpu:
            print("Add gpu: to each server, or run again with --gpu, so prompt-reading speed isn't a general default.")
        print(f"Next: humboldt serve --config {out}")
    else:
        print("All servers are ready. Add --write fleet.yaml to make the config.")
    return 0
