"""Console: sign-in, sessions, API key store, connectors and routing."""
import json
import os
import shutil
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from humboldt import gateway
from humboldt.auth import AuthStore, auth_path
from humboldt.config import load_config

from humboldt.server.router import auth_headers

ROOT = Path(__file__).resolve().parent.parent
C = {"x-humboldt-console": "1"}


@pytest.fixture()
def env(tmp_path):
    cfg_path = tmp_path / "gw.yaml"
    shutil.copy(ROOT / "config/example.yaml", cfg_path)
    cfg = load_config(cfg_path)
    cfg.scrape_interval_s = 0
    auth = AuthStore(auth_path(cfg.config_path))
    with TestClient(gateway.create_app(cfg, auth)) as client:
        yield client, auth, cfg_path


def setup(client, auth, user="simon", pw="correct-horse-9"):
    r = client.post("/humboldt/auth/setup", json={"username": user, "password": pw, "setup_code": auth.setup_code}, headers=C)
    assert r.status_code == 200, r.text


def test_console_page_served_with_security_headers(env):
    client, _, _ = env
    r = client.get("/ui")
    assert r.status_code == 200 and "Humboldt" in r.text
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]


def test_everything_locked_before_setup(env):
    client, auth, _ = env
    assert client.get("/humboldt/auth/status").json() == {"configured": False, "signed_in": False, "username": None}
    for path in ("/humboldt/connectors", "/humboldt/routing", "/humboldt/stats", "/humboldt/credentials", "/humboldt/catalog"):
        assert client.get(path).status_code == 401, path


def test_setup_needs_the_code_and_a_good_password(env):
    client, auth, _ = env
    bad = client.post("/humboldt/auth/setup", json={"username": "simon", "password": "correct-horse-9", "setup_code": "0000-0000"}, headers=C)
    assert bad.status_code == 403
    short = client.post("/humboldt/auth/setup", json={"username": "simon", "password": "short", "setup_code": auth.setup_code}, headers=C)
    assert short.status_code == 400
    setup(client, auth)
    assert client.get("/humboldt/auth/status").json()["signed_in"] is True
    again = client.post("/humboldt/auth/setup", json={"username": "x", "password": "another-pass-1", "setup_code": "x"}, headers=C)
    assert again.status_code == 409


def test_password_is_hashed_and_file_private(env):
    client, auth, cfg_path = env
    setup(client, auth)
    f = auth_path(str(cfg_path))
    assert "correct-horse-9" not in f.read_text()
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o600


def test_login_logout_and_throttling(env):
    client, auth, _ = env
    setup(client, auth)
    client.post("/humboldt/auth/logout", headers=C)
    assert client.get("/humboldt/connectors").status_code == 401
    assert client.post("/humboldt/auth/login", json={"username": "simon", "password": "nope-nope-nope"}, headers=C).status_code == 401
    assert client.post("/humboldt/auth/login", json={"username": "simon", "password": "correct-horse-9"}, headers=C).status_code == 200
    assert client.get("/humboldt/connectors").status_code == 200
    for _ in range(6):
        client.post("/humboldt/auth/login", json={"username": "simon", "password": "wrong-wrong-1"}, headers=C)
    assert client.post("/humboldt/auth/login", json={"username": "simon", "password": "correct-horse-9"}, headers=C).status_code == 429


def test_changes_need_the_console_header(env):
    client, auth, _ = env
    setup(client, auth)
    r = client.put("/humboldt/routing", json={"policy": "least_loaded"})   # e.g. a cross-site form post
    assert r.status_code == 403
    assert client.put("/humboldt/routing", json={"policy": "least_loaded"}, headers=C).json()["policy"] == "least_loaded"


def test_api_keys_stay_out_of_yaml_and_are_masked(env):
    client, auth, cfg_path = env
    setup(client, auth)
    k = client.post("/humboldt/credentials", json={"name": "Together prod", "provider": "together", "key": "tk-secret-987654"}, headers=C).json()
    assert k["ending"] == "7654" and "key" not in k
    r = client.put("/humboldt/connectors/spill-1", headers=C, json={
        "url": "https://api.together.xyz", "site": "frankfurt", "tier": "partner", "provider": "together",
        "gpu": "api", "model": "meta-llama/Llama-3.1-8B-Instruct", "credential": k["id"]})
    assert r.status_code == 200 and r.json()["has_key"] is True
    assert "tk-secret" not in cfg_path.read_text()
    secrets = cfg_path.with_name(".gw.secrets.json")
    assert json.loads(secrets.read_text())["credentials"][k["id"]]["key"] == "tk-secret-987654"
    assert stat.S_IMODE(os.stat(secrets).st_mode) == 0o600
    assert client.delete(f"/humboldt/credentials/{k['id']}", headers=C).status_code == 409   # in use
    # reload from disk: connector and key both survive a restart
    cfg2 = load_config(cfg_path)
    b = next(b for b in cfg2.backends if b.name == "spill-1")
    assert auth_headers(b, cfg2) == {"authorization": "Bearer tk-secret-987654"}


def test_connector_add_edit_remove(env):
    client, auth, cfg_path = env
    setup(client, auth)
    body = {"url": "http://10.0.0.9:8000", "site": "amsterdam", "provider": "vllm", "gpu": "H200-141G",
            "model": "meta-llama/Llama-3.1-8B-Instruct", "slots": 16, "prefill_tps": 6000, "decode_tps": 100, "cache_tokens": 800000}
    assert client.put("/humboldt/connectors/ams-1", json=body, headers=C).status_code == 200
    assert client.put("/humboldt/connectors/Bad Name", json=body, headers=C).status_code == 400
    assert client.put("/humboldt/connectors/ams-1", json={"url": "http://10.0.0.9:8000", "slots": 24}, headers=C).json()["gpu"] == "H200-141G"
    names = [c["name"] for c in client.get("/humboldt/connectors").json()]
    assert "ams-1" in names
    assert any(r["site"] == "amsterdam" for r in client.get("/humboldt/routing").json()["rtt_ms"])
    assert client.delete("/humboldt/connectors/ams-1", headers=C).status_code == 200
    assert "ams-1" not in cfg_path.read_text()


def test_estimate_and_catalog(env):
    client, auth, _ = env
    setup(client, auth)
    cat = client.get("/humboldt/catalog").json()
    assert {"gpus", "models", "providers", "policies"} <= cat.keys()
    e = client.get("/humboldt/estimate", params={"gpu": "H100-80G", "model": "meta-llama/Llama-3.3-70B-Instruct"}).json()
    assert e["gpu_count"] == 4 and e["cache_tokens"] > 100_000


def build_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_ui", ROOT / "scripts/build_ui.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_built_console_is_current():
    assert (ROOT / "humboldt/ui/index.html").read_text() == build_module().build(), "run python scripts/build_ui.py"


def test_memory_tier_settings_round_trip(env):
    client, auth, cfg_path = env
    setup(client, auth)
    r = client.put("/humboldt/routing", json={"site_cache_tokens": 50_000_000}, headers=C).json()
    assert r["site_cache_tokens"] == 50_000_000
    c = client.put("/humboldt/connectors/lon-1", headers=C, json={"url": "http://127.0.0.1:9001", "cpu_cache_tokens": 1_500_000, "blend": True}).json()
    assert c["cpu_cache_tokens"] == 1_500_000 and c["blend"] is True
    router = client.app.state.router
    assert router.view.tiers is not None and router.view.tiers.specs["lon-1"].blend
    cfg2 = load_config(cfg_path)
    assert cfg2.site_cache_tokens == 50_000_000 and next(b for b in cfg2.backends if b.name == "lon-1").cpu_cache_tokens == 1_500_000


def test_data_residency_rules(env):
    client, auth, cfg_path = env
    setup(client, auth)
    r = client.put("/humboldt/routing", json={"data_residency": {"frankfurt": ["london"], "london": ["london"]}}, headers=C)
    assert r.status_code == 200 and r.json()["data_residency"]["frankfurt"] == ["london"]
    assert client.put("/humboldt/routing", json={"data_residency": {"london": []}}, headers=C).status_code == 400
    assert client.put("/humboldt/routing", json={"data_residency": {"london": ["mars"]}}, headers=C).status_code == 400
    view = client.app.state.router.view
    assert {b.site for b in view.healthy("own", "frankfurt")} == {"london"}
    assert {b.site for b in view.healthy("own", "virginia")} == {"london", "virginia"}   # no rule: anywhere
    assert load_config(cfg_path).data_residency == {"frankfurt": ["london"], "london": ["london"]}


def test_rollout_pilot_trust_endpoints(env):
    client, auth, cfg_path = env
    setup(client, auth)
    r = client.put("/humboldt/rollout", json={"mode": "shadow", "control_policy": "geo_round_robin"}, headers=C).json()
    assert r["mode"] == "shadow" and r["shadow"]["requests"] == 0
    assert client.put("/humboldt/rollout", json={"mode": "sideways"}, headers=C).status_code == 400
    stopped = client.post("/humboldt/rollout/stop", headers=C).json()
    assert stopped["mode"] == "stopped" and "by hand" in stopped["stopped"]["reason"]
    p = client.put("/humboldt/pilot", headers=C, json={"customer": "Example Cloud", "metric": "ttft_p99", "target_improvement_pct": 25,
                                                      "min_requests": 1000, "pilot_fee": "$50,000", "conversion": "Annual licence"}).json()
    assert p["plan"]["metric"] == "ttft_p99" and p["verdict"]["status"] == "collecting"
    page = client.get("/humboldt/pilot/report")
    assert page.status_code == 200 and "Example Cloud" in page.text and "Agreed before the pilot started" in page.text
    t = client.get("/humboldt/trust").json()
    assert t["prompt_content_stored"] is False and t["api_keys"]["in_config_file"] is False
    assert load_config(cfg_path).pilot["customer"] == "Example Cloud"


def test_bad_input_gets_a_clear_400_and_changes_nothing(env):
    client, auth, _ = env
    setup(client, auth)
    before = client.get("/humboldt/routing").json(), client.get("/humboldt/rollout").json()
    for method, path, body in (("PUT", "routing", {"ttft_slo_s": "fast"}), ("PUT", "routing", {"rtt_ms": [{"region": "x"}]}),
                               ("PUT", "routing", {"data_residency": ["london"]}), ("PUT", "rollout", {"split_pct": None}),
                               ("PUT", "rollout", {"guardrail": {"min_requests": "lots"}}), ("PUT", "pilot", {"metric": "vibes"}),
                               ("PUT", "connectors/a-1", {"url": "http://x", "site": "london", "slots": "many"}),
                               ("PUT", "connectors/a-1", {"url": "http://x", "site": "london", "tier": "gold"}),
                               ("POST", "credentials", {"name": ""}), ("POST", "examples/run", {"case": "../../etc"})):
        r = client.request(method, f"/humboldt/{path}", json=body, headers=C)
        assert r.status_code in (400, 404) and r.json()["detail"], (path, body, r.status_code)
    r = client.put("/humboldt/routing", content=b"{oops", headers=C)
    assert r.status_code == 400
    assert (client.get("/humboldt/routing").json(), client.get("/humboldt/rollout").json()) == before


def test_every_console_endpoint_needs_sign_in(env):
    client, auth, _ = env
    open_paths = {"/", "/ui", "/healthz", "/humboldt/auth/status", "/humboldt/auth/setup", "/humboldt/auth/login", "/humboldt/auth/logout"}
    checked = 0
    for route in client.app.routes:
        path = getattr(route, "path", "")
        if path in open_paths or path.startswith("/v1/") or not getattr(route, "methods", None):
            continue
        for m in route.methods - {"HEAD"}:
            r = client.request(m, path.replace("{name}", "x").replace("{cid}", "x"), json={}, headers=C)
            assert r.status_code == 401, (m, path, r.status_code)
            checked += 1
    assert checked >= 20
