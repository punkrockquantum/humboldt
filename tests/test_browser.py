"""Drives the console in a real browser. Skipped where Playwright or its browser is not installed."""
import re

import pytest

from humboldt import examples as EX, gateway, mock
from humboldt.auth import AuthStore
from humboldt.config import BackendConfig, GatewayConfig, save_config
from tests.test_console import ROOT, build_module
from tests.test_gateway import _port, _serve

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except pw.Error:
            pytest.skip("no browser installed")
        yield b
        b.close()


def _open(browser, url, **kw):
    page = browser.new_page(**kw)
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    page.goto(url)
    return page


def _no_sideways_scroll(page):
    return page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")


@pytest.mark.parametrize("hosted", [False, True])
def test_every_view_works_without_a_gateway(browser, tmp_path, hosted):
    f = tmp_path / "page.html"
    f.write_text(build_module().build(hosted=hosted))
    page = _open(browser, f.as_uri(), viewport={"width": 1280, "height": 900})
    page.wait_for_selector(".ex-table")
    views = page.eval_on_selector_all(".nav button", "bs => bs.map(b => b.dataset.view)")
    assert ("settings" in views) is not hosted
    if hosted:                                             # a hosted copy must never ask for a password or a key
        assert page.locator("input[type=password]").count() == 0
    for v in views:
        page.click(f'.nav button[data-view="{v}"]')
        page.wait_for_timeout(250)
        assert page.locator(f"#view-{v}").is_visible() and len(page.inner_text(f"#view-{v}")) > 80, v
        assert _no_sideways_scroll(page), v
    assert page.problems == []


def test_examples_controls_and_verdicts(browser):
    page = _open(browser, (ROOT / "humboldt/ui/index.html").as_uri() + "#ex-agents-two-large-uneven-50")
    page.wait_for_selector(".ex-table")
    code = lambda: page.inner_text(".ex-check code").split()[-1]
    assert code() == "agents.two-large.uneven.50"          # a link opens the right example
    page.click('#ex-controls [data-k="traffic"][data-v="chat"]')
    page.click('#ex-controls [data-k="load"][data-v="80"]')
    assert code() == "chat.two-large.uneven.80"
    page.click('#ex-controls [data-k="layout"][data-v="one-site"]')
    assert code() == "chat.one-site.even.80"               # one site has no regional demand
    lib = EX.library()["cases"]
    shown = page.inner_text(".ex-table")
    for r in EX.ROUTERS:                                   # the table shows the library's own numbers
        v = lib["chat.one-site.even.80"][r]["p99"]
        assert (f"{v:.2f} s" if v < 10 else f"{v:.1f} s") in shown
    # the page's verdicts agree with the published rule on every example
    theirs = page.evaluate("""() => Object.fromEntries(Object.entries(EXAMPLES.cases).map(([id, c]) =>
        [id, ["typical", "llmd"].flatMap(a => ["p99", "conversation"].map(m => examples.verdict(c, a, m)[0]))]))""")
    assert theirs == {k: [EX.verdict(c, a, m) for a in ("typical", "llmd") for m in ("p99", "conversation")] for k, c in lib.items()}
    assert page.problems == []


def test_phone_layout(browser):
    page = _open(browser, (ROOT / "humboldt/ui/index.html").as_uri(), viewport={"width": 375, "height": 800})
    page.wait_for_selector(".ex-table")
    for v in ("examples", "fleet", "connectors", "routing", "decisions", "pilot", "market", "settings", "start"):
        page.evaluate(f"show('{v}')")
        page.wait_for_timeout(150)
        assert _no_sideways_scroll(page), v


def test_first_run_through_the_live_console(browser, tmp_path):
    """What a new user does: create the account, add a server, test it, save, change routing, start a pilot, sign out and in."""
    m_port, gw_port = _port(), _port()
    servers = [_serve(mock.create_app("lon-1", "london", time_scale=0.05), m_port)]
    cfg = GatewayConfig(backends=[BackendConfig("lon-1", f"http://127.0.0.1:{m_port}", "london", gpu="H100-80G",
                                                model="meta-llama/Llama-3.1-8B-Instruct")],
                        rtt_ms={("london", "london"): 2.0}, scrape_interval_s=0.2, config_path=str(tmp_path / "gw.yaml"))
    save_config(cfg)
    auth = AuthStore(tmp_path / ".gw.auth.json")
    servers.append(_serve(gateway.create_app(cfg, auth), gw_port))
    try:
        page = _open(browser, f"http://127.0.0.1:{gw_port}/ui", viewport={"width": 1280, "height": 900})
        page.fill("#g-code", auth.setup_code)
        page.fill("#g-user", "simon")
        page.fill("#g-pass", "a-long-password")
        page.fill("#g-pass2", "a-long-password")
        page.click("#gate-submit")
        page.wait_for_selector("#gate", state="hidden")
        page.click('.nav button[data-view="connectors"]')
        page.click("#add-connector")
        page.fill("#c-url", f"http://127.0.0.1:{m_port}")
        page.click("#c-test")
        page.wait_for_selector("#c-test-result.ok")
        page.fill("#c-name", "lon-2")
        page.click("#c-save")
        page.wait_for_selector('[data-edit="lon-2"]')
        assert [b.name for b in cfg.backends] == ["lon-1", "lon-2"]
        page.click('.nav button[data-view="pilot"]')
        page.check('input[name="mode"][value="shadow"]')
        page.click("#rollout-form button[type=submit]")
        page.wait_for_selector("#toast:has-text('Rollout saved')")
        assert cfg.rollout["mode"] == "shadow"
        page.click('.nav button[data-view="routing"]')
        page.check('input[name="policy"][value="geo_least_loaded"]')
        page.click("#routing-form button[type=submit]")
        page.wait_for_selector("#toast:has-text('Routing saved')")
        assert cfg.policy == "geo_least_loaded"
        for v in ("settings", "decisions", "market", "fleet"):
            page.click(f'.nav button[data-view="{v}"]')
            page.wait_for_timeout(300)
        page.click("#signout")
        page.wait_for_selector("#gate-form")
        page.fill("#g-user", "simon")
        page.fill("#g-pass", "a-long-password")
        page.click("#gate-submit")
        page.wait_for_selector("#gate", state="hidden")
        # re-running an example from the console gives the published figures
        page.evaluate("show('examples'); examples.choose('agents.two-small.even.20')")
        page.click("#ex-run")
        page.wait_for_selector("#ex-ran:has-text('Matches')", timeout=90_000)
        assert page.problems == []
    finally:
        for s in servers:
            s.should_exit = True
