"""End-to-end: real gateway in front of real (mock) OpenAI-compatible servers."""
import json
import os
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from humboldt import gateway, mock
from humboldt.config import BackendConfig, GatewayConfig


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _serve(app, port):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            httpx.get(f"http://127.0.0.1:{port}/healthz" if "Humboldt" in app.title else
                      f"http://127.0.0.1:{port}/health", timeout=0.5)
            return server
        except httpx.HTTPError:
            time.sleep(0.05)
    raise RuntimeError("server did not start")


TOKEN = "test-token-123"
ADMIN = {"x-humboldt-admin": TOKEN}


@pytest.fixture(scope="module")
def stack():
    os.environ["HUMBOLDT_TEST_TOKEN"] = TOKEN
    ports = [_port(), _port()]
    servers = [_serve(mock.create_app(f"m{i}", "london", time_scale=0.05), p) for i, p in enumerate(ports)]
    dead = _port()   # nothing listens here
    cfg = GatewayConfig(
        backends=[BackendConfig(f"m{i}", f"http://127.0.0.1:{p}", "london") for i, p in enumerate(ports)]
        + [BackendConfig("dead", f"http://127.0.0.1:{dead}", "london")],
        allow_policy_override=True, scrape_interval_s=0, admin_token_env="HUMBOLDT_TEST_TOKEN")
    gw_port = _port()
    servers.append(_serve(gateway.create_app(cfg), gw_port))
    yield f"http://127.0.0.1:{gw_port}"
    for s in servers:
        s.should_exit = True


def _chat(gw, messages, session, stream=False):
    body = {"model": "m", "messages": messages, "max_tokens": 16, "stream": stream}
    headers = {"x-session-id": session}
    if not stream:
        r = httpx.post(gw + "/v1/chat/completions", json=body, headers=headers, timeout=30)
        r.raise_for_status()
        return r.headers["x-humboldt-backend"], r.json()
    content, usage = [], None
    with httpx.stream("POST", gw + "/v1/chat/completions", json=body, headers=headers, timeout=30) as r:
        backend = r.headers["x-humboldt-backend"]
        for line in r.iter_lines():
            if line.startswith("data:") and not line.endswith("[DONE]"):
                ev = json.loads(line[5:])
                usage = ev.get("usage") or usage
                for ch in ev.get("choices", []):
                    content.append((ch.get("delta") or {}).get("content") or "")
    return backend, {"choices": [{"message": {"content": "".join(content)}}], "usage": usage}


@pytest.mark.parametrize("stream", [False, True])
def test_conversation_sticks_to_warm_backend(stack, stream):
    msgs = [{"role": "system", "content": "s" * 8000}, {"role": "user", "content": "hello " * 100}]
    b1, r1 = _chat(stack, msgs, f"conv-{stream}", stream)
    msgs += [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
             {"role": "user", "content": "next " * 100}]
    b2, r2 = _chat(stack, msgs, f"conv-{stream}", stream)
    assert b1 == b2 != "dead"
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 2000


def test_failover_skips_dead_backend(stack):
    seen = set()
    for i in range(6):
        b, _ = _chat(stack, [{"role": "user", "content": f"q{i} " * 50}], f"s{i}")
        seen.add(b)
    assert "dead" not in seen


def test_stats_and_decisions_exposed(stack):
    s = httpx.get(stack + "/humboldt/stats", headers=ADMIN).json()
    assert s["arms"]["humboldt"]["requests"] >= 1
    assert s["arms"]["humboldt"]["router_overhead_p50_ms"] < 50
    d = httpx.get(stack + "/humboldt/decisions", headers=ADMIN).json()
    assert d and "reason" in d[-1]


def test_routing_with_memory_tiers_configured():
    ports = [_port(), _port()]
    servers = [_serve(mock.create_app(f"t{i}", "london", time_scale=0.05), p) for i, p in enumerate(ports)]
    cfg = GatewayConfig(
        backends=[BackendConfig(f"t{i}", f"http://127.0.0.1:{p}", "london", cpu_cache_tokens=1_000_000, blend=True)
                  for i, p in enumerate(ports)],
        allow_policy_override=True, scrape_interval_s=0, site_cache_tokens=10_000_000)
    gw_port = _port()
    servers.append(_serve(gateway.create_app(cfg), gw_port))
    gw = f"http://127.0.0.1:{gw_port}"
    try:
        msgs = [{"role": "system", "content": "s" * 8000}, {"role": "user", "content": "doc " * 400}]
        b1, r1 = _chat(gw, msgs, "tier-conv", stream=True)
        msgs += [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}, {"role": "user", "content": "more " * 50}]
        b2, r2 = _chat(gw, msgs, "tier-conv", stream=True)
        assert b1 == b2 and r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 2000
    finally:
        for s in servers:
            s.should_exit = True


def test_shadow_mode_routes_the_current_way_and_records_humboldt(stack):
    r = httpx.put(stack + "/humboldt/rollout", headers=ADMIN, json={"mode": "shadow", "control_policy": "round_robin"})
    assert r.status_code == 200
    for i in range(8):
        _chat(stack, [{"role": "system", "content": "s" * 3000}, {"role": "user", "content": f"shadow {i} " * 40}], f"sh{i % 2}")
    ro = httpx.get(stack + "/humboldt/rollout", headers=ADMIN).json()
    assert ro["shadow"]["requests"] >= 8
    assert ro["arms"]["round_robin"]["requests"] >= 8          # all real traffic went the current way
    httpx.put(stack + "/humboldt/rollout", headers=ADMIN, json={"mode": "full"})


def test_workflows_and_client_keys():
    os.environ["HUMBOLDT_TEST_KEYS"] = "key-a, key-b"
    port, gw_port = _port(), _port()
    servers = [_serve(mock.create_app("w0", "london", time_scale=0.05), port)]
    cfg = GatewayConfig(backends=[BackendConfig("w0", f"http://127.0.0.1:{port}", "london", cost_per_hour=2.0)],
                        scrape_interval_s=0, admin_token_env="HUMBOLDT_TEST_TOKEN", inference_keys_env="HUMBOLDT_TEST_KEYS")
    os.environ["HUMBOLDT_TEST_TOKEN"] = TOKEN
    servers.append(_serve(gateway.create_app(cfg), gw_port))
    gw = f"http://127.0.0.1:{gw_port}"
    body = {"model": "m", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
    try:
        for h in ({}, {"authorization": "Bearer nope"}, {"authorization": "Basic key-a"}):
            assert httpx.post(gw + "/v1/chat/completions", json=body, headers=h).status_code == 401
        assert httpx.get(gw + "/v1/models").status_code == 401
        h = {"authorization": "Bearer key-b", "x-workflow-id": "task-secret-name"}
        for agent in ("planner", "coder"):                    # two agents, one workflow
            assert httpx.post(gw + "/v1/chat/completions", json=body, headers={**h, "x-session-id": agent}).status_code == 200
        assert httpx.post(gw + "/v1/workflows/complete", headers=h, json={"success": "yes"}).status_code == 400
        r = httpx.post(gw + "/v1/workflows/complete", headers=h, json={"success": True})
        assert r.json()["calls"] == 2 and r.json()["seconds"] > 0
        assert httpx.post(gw + "/v1/workflows/complete", headers=h, json={"success": True}).status_code == 404
        st = httpx.get(gw + "/humboldt/stats", headers=ADMIN)
        assert "task-secret-name" not in st.text
        w = st.json()["workflows"]
        assert w["arms"]["humboldt"]["succeeded"] == 1 and w["fleet_usd_per_successful_workflow"] > 0
        os.environ["HUMBOLDT_TEST_KEYS"] = ""                 # misconfigured: refuse, do not open up
        assert httpx.post(gw + "/v1/chat/completions", json=body, headers=h).status_code == 503
    finally:
        for s in servers:
            s.should_exit = True


def test_gateway_sees_a_long_prompt_queued_on_a_server_from_the_config():
    """A short request must not queue behind a huge prompt when another server is free."""
    ports, gw_port = [_port(), _port()], _port()
    servers = [_serve(mock.create_app(f"q{i}", "london", time_scale=1.0), p) for i, p in enumerate(ports)]
    cfg = GatewayConfig(backends=[BackendConfig(f"q{i}", f"http://127.0.0.1:{p}", "london", slots=256, prefill_tps=71_000,
                                                cache_tokens=900_000) for i, p in enumerate(ports)],
                        scrape_interval_s=0, admin_token_env="HUMBOLDT_TEST_TOKEN")
    os.environ["HUMBOLDT_TEST_TOKEN"] = TOKEN
    servers.append(_serve(gateway.create_app(cfg), gw_port))
    gw = f"http://127.0.0.1:{gw_port}"
    unread = lambda: {b["name"]: b["unread_prompt_tokens"] for b in httpx.get(gw + "/humboldt/stats", headers=ADMIN).json()["backends"]}
    try:
        start = "shared start " * 700
        big = [{"role": "user", "content": start + "x" * 800_000}]
        t = threading.Thread(target=_chat, args=(gw, big, "big", True)); t.start()
        time.sleep(0.5)
        busy = max(unread().items(), key=lambda kv: kv[1])
        assert busy[1] > 150_000                                           # about 3 s of reading, visible to the router
        t0 = time.time()                                                   # same start, so the busy server looks warmer
        other, _ = _chat(gw, [{"role": "user", "content": start + "short"}], "short", stream=True)
        assert other != busy[0] and time.time() - t0 < 1.5
        t.join()
        assert set(unread().values()) == {0.0}
    finally:
        for s in servers:
            s.should_exit = True


# ---- a deliberately badly behaved server: what the gateway does when things go wrong

def _bad_server(mode: dict):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat():
        m = mode["m"]
        if m == "500":
            return PlainTextResponse("boom", 500)
        if m == "429":
            return JSONResponse({"error": {"message": "slow down"}}, 429)
        if m == "400":
            return JSONResponse({"error": {"message": "context too long"}}, 400)
        if m == "html":
            return PlainTextResponse("<html>not json</html>")
        if m == "empty-stream":
            return StreamingResponse(iter(()), media_type="text/event-stream")

        async def broken():
            yield b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
            raise RuntimeError("cut off")
        return StreamingResponse(broken(), media_type="text/event-stream")
    return app


def test_bad_answers_never_leak_or_pollute_the_measurements():
    mode, port, gw_port = {"m": "400"}, _port(), _port()
    servers = [_serve(_bad_server(mode), port)]
    cfg = GatewayConfig(backends=[BackendConfig("b0", f"http://127.0.0.1:{port}", "london")], scrape_interval_s=0)
    app = gateway.create_app(cfg)
    servers.append(_serve(app, gw_port))
    url, router = f"http://127.0.0.1:{gw_port}/v1/chat/completions", app.state.router
    body = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
    st = router.states[0]

    def send(m, **extra):
        mode["m"], st.healthy = m, True
        try:
            return httpx.post(url, json={**body, **extra}, timeout=10)
        except httpx.HTTPError:
            return None
    try:
        r = send("400")
        assert r.status_code == 400 and "context too long" in r.text          # the server's own message gets through
        assert send("400", stream=True).status_code == 400
        assert send("429").status_code == 429 and st.healthy                   # busy is not broken
        assert send("html").text.startswith("<html>")
        errors = router.stats("humboldt").errors
        assert send("500").status_code == 502
        assert not st.healthy
        send("empty-stream", stream=True)
        send("broken", stream=True)
        assert router.stats("humboldt").errors == errors + 3
        assert router.stats("humboldt").requests == 0                          # nothing above counts as a timing
        assert st.inflight == 0 and st.pending_prefill == 0 and not st.unread
        for bad in (b"{not json", b"[]", b'{"messages": "hi"}', b'{"messages": []}', b'{"messages": ["hi"]}'):
            assert httpx.post(url, content=bad).status_code == 400
    finally:
        for s in servers:
            s.should_exit = True


def test_safety_switch_trips_when_humboldt_fails_everything():
    port, gw_port = _port(), _port()
    servers = [_serve(_bad_server({"m": "500"}), port)]
    cfg = GatewayConfig(backends=[BackendConfig("b0", f"http://127.0.0.1:{port}", "london")], scrape_interval_s=0,
                        rollout={"mode": "split", "split_pct": 100, "control_policy": "geo_round_robin"})
    app = gateway.create_app(cfg)
    servers.append(_serve(app, gw_port))
    try:
        for i in range(60):
            app.state.router.states[0].healthy = True
            httpx.post(f"http://127.0.0.1:{gw_port}/v1/chat/completions", json={"messages": [{"role": "user", "content": f"q{i}"}]})
        assert cfg.rollout["mode"] == "stopped" and "error rate" in cfg.rollout["stopped"]["reason"]
    finally:
        for s in servers:
            s.should_exit = True


def test_pilot_measurements_survive_a_restart(tmp_path):
    from humboldt.config import save_config, load_config
    from humboldt.server.router import Router
    path = tmp_path / "gw.yaml"
    cfg = GatewayConfig(backends=[BackendConfig("b0", "http://127.0.0.1:1", "london")], config_path=str(path),
                        rollout={"mode": "split"})
    save_config(cfg)
    r = Router(cfg)
    r.stats("humboldt").add(0.4, 1.2, 0.5, 100, 50, "conversation-hash")
    r.stats("humboldt").add(None, 2.0, 0.5, 100, None, "conversation-hash")       # not streamed: no first token
    r.stats("humboldt").workflows.append((12.0, 4, True))
    r.save_results()
    f = tmp_path / ".gw.results.json"
    assert f.stat().st_mode & 0o777 == 0o600
    r2 = Router(load_config(path))
    r2.load_results()
    a = r2.stats("humboldt")
    assert a.summary() == r.stats("humboldt").summary() and a.samples("ttft") == ([0.4], ["conversation-hash"])
    assert a.workflows[0] == (12.0, 4, True)
    r2.reset()
    assert not f.exists()
    f.write_text("{broken")
    Router(load_config(path)).load_results()                                       # a damaged file must not stop the gateway
