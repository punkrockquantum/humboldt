"""The parts someone meets first: the command line, the server check, the config file and the example library."""
import json
import os
import re
import subprocess
import sys
import threading
import time

import httpx
import pytest
import yaml

from humboldt import check, examples as EX, mock
from humboldt.cli import main as cli
from humboldt.config import ConfigError, load_config
from tests.test_gateway import _bad_server, _port, _serve


def test_check_passes_a_good_server_and_writes_a_config_that_serves(tmp_path, capsys):
    port = _port()
    s = _serve(mock.create_app("m", "london", time_scale=0.05), port)
    out = tmp_path / "fleet.yaml"
    try:
        assert cli(["check", f"http://127.0.0.1:{port}/v1=London", "--gpu", "H100-80G", "--write", str(out)]) == 0
        said = capsys.readouterr().out
        assert "streams replies" in said and "reuses context" in said and "vLLM metrics" in said and "FAIL" not in said
        cfg = load_config(out)
        b = cfg.backends[0]
        assert (b.name, b.site, b.url) == ("london-1", "london", f"http://127.0.0.1:{port}")
        assert cfg.rollout["mode"] == "shadow"                         # safe by default
        assert b.slots == 256 and b.prefill_tps > 10_000               # filled in from the GPU, not general defaults
        assert cli(["check", f"http://127.0.0.1:{port}", "--write", str(out)]) == 1      # never overwrites
    finally:
        s.should_exit = True


def test_check_explains_what_is_wrong(capsys, monkeypatch):
    assert cli(["check", f"http://127.0.0.1:{_port()}"]) == 1
    assert "can't reach it" in capsys.readouterr().out
    port = _port()
    s = _serve(_bad_server({"m": "400"}), port)
    try:
        assert cli(["check", f"http://127.0.0.1:{port}"]) == 1
        assert "--model" in capsys.readouterr().out
        assert cli(["check", f"http://127.0.0.1:{port}", "--model", "x"]) == 1
        assert "context too long" in capsys.readouterr().out           # the server's own reason is shown
    finally:
        s.should_exit = True
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    assert cli(["check", "http://x", "--key-env", "NO_SUCH_KEY"]) == 2


@pytest.mark.parametrize("text,expect", [
    ("backends: [", "not valid YAML"), ("policy: humboldt", "needs a list called backends"),
    ("backends: [{name: a, url: 'http://a'}]", "server 1 needs site"),
    ("backends: [{name: a, url: 'http://a', site: x, slotz: 3}]", "slotz"),
    ("backends: [{name: a, url: 'http://a', site: x}, {name: a, url: 'http://b', site: x}]", "same name"),
    ("polcy: humboldt\nbackends: [{name: a, url: 'http://a', site: x}]", "polcy")])
def test_config_mistakes_are_explained(tmp_path, capsys, text, expect):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    with pytest.raises(ConfigError, match=expect):
        load_config(p)
    assert cli(["serve", "--config", str(p)]) == 2
    assert expect in capsys.readouterr().out


def test_shipped_configs_load():
    for p in ("config/example.yaml", "deploy/gpu_benchmark/fleet.example.yaml"):
        assert load_config(p).backends


def test_example_library_is_complete_and_reproduces():
    lib = EX.library()
    assert set(lib["cases"]) == set(EX.cases())
    # a fresh run of a few must give the published figures exactly
    for case in ("agents.two-small.uneven.20", "chat.three.even.35", "tools.one-site.even.50"):
        r = EX.compare(case)
        assert r["matches"], r


def test_demo_runs_from_start_to_finish_and_leaves_nothing_behind():
    port = _port()
    p = subprocess.Popen([sys.executable, "-m", "humboldt", "demo", "--port", str(port), "--seconds", "14", "--load", "0.1"],
                         stdout=subprocess.PIPE, text=True)
    try:
        said = ""
        for line in p.stdout:
            said += line
            if "Ctrl-C" in line:
                break
        password = re.search(r"Sign in\s+demo\s+(\S+)", said)[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"x-humboldt-console": "1"}) as c:
            assert "Humboldt" in c.get("/ui").text
            assert c.get("/humboldt/stats").status_code == 401
            assert c.post("/humboldt/auth/login", json={"username": "demo", "password": password}).status_code == 200
            time.sleep(8)
            stats = c.get("/humboldt/stats").json()
            assert set(stats["arms"]) == {"humboldt", "geo_least_loaded"}           # both sides are getting traffic
            assert sum(a["requests"] for a in stats["arms"].values()) > 20
            assert all(a["errors"] == 0 for a in stats["arms"].values()) and all(b["healthy"] for b in stats["backends"])
        assert p.wait(40) == 0
        with pytest.raises(httpx.HTTPError):
            httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1)
    finally:
        p.kill()


def test_the_official_openai_client_works_unchanged():
    openai = pytest.importorskip("openai")
    from humboldt import gateway
    from humboldt.config import BackendConfig, GatewayConfig
    port, gw = _port(), _port()
    servers = [_serve(mock.create_app("m", "london", time_scale=0.05), port)]
    servers.append(_serve(gateway.create_app(GatewayConfig(backends=[BackendConfig("m", f"http://127.0.0.1:{port}", "london")])), gw))
    try:
        c = openai.OpenAI(base_url=f"http://127.0.0.1:{gw}/v1", api_key="unused")
        model = c.models.list().data[0].id
        ask = dict(model=model, messages=[{"role": "user", "content": "hello"}], max_tokens=20)
        r = c.chat.completions.create(**ask)
        assert r.choices[0].message.content and r.usage.prompt_tokens > 0
        parts = [ch.choices[0].delta.content or "" for ch in c.chat.completions.create(**ask, stream=True) if ch.choices]
        assert len("".join(parts).split()) > 5
        with pytest.raises(openai.BadRequestError):
            c.chat.completions.create(model=model, messages=[])
    finally:
        for s in servers:
            s.should_exit = True
