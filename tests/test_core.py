from humboldt.policy import BackendState, ClusterView, Humboldt, GeoRoundRobin, RouteRequest
from humboldt.prefix import LRUBlockCache, PrefixIndex, chain_hashes
from humboldt.examples import engine
from humboldt.fleetsim import Fleet, simulate, summarise
from humboldt.workloads import generate


def test_chain_hashes_share_exactly_the_common_prefix():
    a = "x" * 1024 + "A" * 1024
    b = "x" * 1024 + "B" * 1024
    ha, hb = chain_hashes(a, 64), chain_hashes(b, 64)
    assert len(ha) == len(hb) == 8
    assert ha[:4] == hb[:4] and ha[4] != hb[4]
    # a later difference never makes earlier blocks differ, and vice versa
    c = "y" + a[1:]
    assert chain_hashes(c, 64)[0] != ha[0] and chain_hashes(c, 64)[-1] != ha[-1]


def test_lru_evicts_oldest_and_match_is_leading_only():
    c = LRUBlockCache(3)
    c.touch([1, 2, 3])
    assert c.match([1, 2, 3, 4]) == 3
    c.touch([4])                    # evicts 1
    assert c.match([1, 2, 3]) == 0  # prefix broken at block 1
    assert c.match([2, 3, 4]) == 3


def _view(backends, rtt=None):
    idx = PrefixIndex({b.name: 10_000 for b in backends})
    return ClusterView(backends, rtt or {}, idx), idx


def test_humboldt_follows_the_cache():
    bs = [BackendState("a", "london"), BackendState("b", "london")]
    view, idx = _view(bs)
    hashes = list(range(100))       # 6,400 tokens
    idx.record("b", hashes)
    d = Humboldt().choose(RouteRequest("london", 6400, hashes), view)
    assert d.backend == "b" and d.est_cached_tokens == 6400


def test_new_session_ties_go_to_least_loaded():
    bs = [BackendState("a", "london", inflight=5), BackendState("b", "london", inflight=1)]
    view, _ = _view(bs)
    assert Humboldt(load_weight=0).choose(RouteRequest("london", 500, [1, 2]), view).backend == "b"


def test_back_pressure_overrides_cache_affinity():
    bs = [BackendState("a", "london", slots=4, inflight=6), BackendState("b", "london", slots=4)]
    view, idx = _view(bs)
    idx.record("a", list(range(50)))
    assert Humboldt().choose(RouteRequest("london", 3200, list(range(50))), view).backend == "b"


def test_spillover_only_when_own_capacity_misses_slo():
    own = BackendState("own", "london", slots=4, inflight=5, avg_service_s=8.0)
    partner = BackendState("p", "frankfurt", tier="partner")
    view, _ = _view([own, partner], {("london", "frankfurt"): 15})
    req = RouteRequest("london", 500, [])
    assert Humboldt(ttft_slo_s=2.0).choose(req, view).backend == "p"
    own.inflight = 0
    assert Humboldt(ttft_slo_s=2.0).choose(req, view).backend == "own"


def test_geo_round_robin_stays_in_nearest_site():
    bs = [BackendState("l1", "london"), BackendState("v1", "virginia")]
    view, _ = _view(bs, {("london", "london"): 2, ("london", "virginia"): 75})
    p = GeoRoundRobin()
    assert {p.choose(RouteRequest("london", 10, []), view).backend for _ in range(4)} == {"l1"}


def _run(policy, mix, rate=2.0, sites=None, seed=3):
    return summarise(simulate(generate(mix, rate, 120, seed=seed), policy, Fleet(sites or {"london": 2, "virginia": 2}, engine=engine())))


def test_simulation_rewards_reuse_only_where_there_is_context_to_reuse():
    h, g = _run("humboldt", "agent"), _run("geo_round_robin", "agent")
    assert h["reuse"] > g["reuse"] and h["ttft_p95_s"] < g["ttft_p95_s"]
    h, g = _run("humboldt", "single"), _run("geo_round_robin", "single")      # nothing shared: no gain to be had
    assert h["reuse"] == g["reuse"] == 0
    assert abs(h["ttft_p50_s"] - g["ttft_p50_s"]) < 0.05


def test_simulation_is_deterministic():
    assert _run("humboldt", "chat") == _run("humboldt", "chat")


def test_one_gpu_leaves_nothing_to_route():
    one = {"london": 1}
    a, b = _run("humboldt", "agent", 1.0, one), _run("geo_least_loaded", "agent", 1.0, one)
    assert a == b


def test_kv_tiers_serve_context_beyond_gpu_memory():
    from humboldt.kvtiers import TieredCache, TierSpec, prefill_seconds
    specs = {"a": TierSpec(cpu_cache_tokens=10_000), "b": TierSpec(cpu_cache_tokens=10_000, blend=True)}
    tc = TieredCache({"a": 640, "b": 640}, specs, {"a": "x", "b": "x"}, {"x": 100_000}, block_tokens=64)
    blocks = list(range(50))                       # 3,200 tokens: more than the GPU tier holds
    tc.store("a", blocks, chunks=[("c", i) for i in range(50)])
    n1, n2, n3, n4 = tc.lookup("a", blocks)
    assert n1 == 0 and n2 == 50                    # GPU tier evicted the start; CPU tier has it all
    assert tc.lookup("b", blocks)[2] == 50         # another GPU in the site loads it from the site store
    assert tc.lookup("b", [999] + blocks[1:], chunks=[("z", 0)] + [("c", i) for i in range(1, 50)])[3] == 49
    t_cpu, reused = prefill_seconds(3200, (0, 50, 0, 0), 6000, specs["a"], 64)
    t_none, _ = prefill_seconds(3200, (0, 0, 0, 0), 6000, specs["a"], 64)
    assert reused == 3200 and t_cpu < t_none / 10


def test_residency_keeps_eu_callers_in_eu_sites():
    s = generate("mixed", 3.0, 40, seed=4)
    f = Fleet({"london": 2, "virginia": 2}, allowed_sites={"london": {"london"}, "frankfurt": {"london"}})
    res = simulate(s, "humboldt", f)
    assert res.records and all(r[2].startswith("lon") for r in res.records if r[1] in ("london", "frankfurt"))


def test_engine_matches_published_h100_throughput():
    import json
    from pathlib import Path
    cal = json.loads((Path(__file__).resolve().parent.parent / "results/calibration.json").read_text())
    assert cal["mean_abs_error_pct"] < 15
    assert all(abs(p["error_pct"]) < 30 for p in cal["points"])


def test_block_stream_shares_exact_prefixes():
    from humboldt.workloads import BlockStream
    a = BlockStream(4).extend([("sys", 6), ("u1", 3)])
    b = BlockStream(4).extend([("sys", 6), ("u2", 3)])
    assert a.keys[0] == b.keys[0] and a.keys[1] != b.keys[1]   # second block mixes sys and the user turn
    c = a.copy().extend([("r", 5)])
    assert c.keys[:2] == a.keys and len(c.keys) == 3
    assert a.truncated(6).keys == BlockStream(4).extend([("sys", 6)]).keys


def _arm(ttfts, errors=0):
    from humboldt.stats import ArmStats
    a = ArmStats()
    for t in ttfts:
        a.add(t, t, 0.5, 1000, None)
    a.errors = errors
    return a


def test_rollout_modes_and_safety_switch():
    from humboldt.config import GatewayConfig
    from humboldt import rollout as RO
    cfg = GatewayConfig(backends=[], rollout={"mode": "shadow", "control_policy": "geo_round_robin"})
    assert RO.arm(cfg, "s1") == ("geo_round_robin", True)
    cfg.rollout["mode"], cfg.rollout["canary_pct"] = "canary", 5
    share = sum(RO.arm(cfg, f"s{i}")[0] == "humboldt" for i in range(2000)) / 2000
    assert 0.03 < share < 0.07
    import random
    rng = random.Random(0)
    good = _arm([rng.uniform(0.2, 1.0) for _ in range(300)])
    slow = _arm([rng.uniform(0.6, 3.0) for _ in range(300)])
    assert RO.check_guardrail(cfg, {"humboldt": good, "geo_round_robin": slow}) is None
    reason = RO.check_guardrail(cfg, {"humboldt": slow, "geo_round_robin": good})
    assert reason and "worse" in reason
    RO.trip(cfg, reason)
    assert cfg.rollout["mode"] == "stopped" and RO.arm(cfg, "s1") == ("geo_round_robin", False)


def test_pilot_verdict():
    from humboldt.config import GatewayConfig
    from humboldt import rollout as RO
    import random
    rng = random.Random(1)
    cfg = GatewayConfig(backends=[], rollout={"mode": "split", "control_policy": "geo_round_robin"},
                        pilot={"metric": "ttft_p95", "target_improvement_pct": 20, "min_requests": 500})
    control = _arm([rng.uniform(0.2, 2.0) for _ in range(3000)])
    assert RO.pilot_verdict(cfg, {"humboldt": _arm([0.1] * 100), "geo_round_robin": control})["status"] == "collecting"
    better = _arm([rng.uniform(0.1, 1.2) for _ in range(3000)])
    v = RO.pilot_verdict(cfg, {"humboldt": better, "geo_round_robin": control})
    assert v["status"] == "met" and v["ci95"][1] < 0
    same = _arm([rng.uniform(0.2, 2.0) for _ in range(3000)])
    assert RO.pilot_verdict(cfg, {"humboldt": same, "geo_round_robin": control})["status"] == "not met"


def _conv_arm(convs):
    """An arm built from conversations: a list of lists of TTFTs, one list per conversation."""
    from humboldt.stats import ArmStats
    a = ArmStats()
    for i, c in enumerate(convs):
        for v in c:
            a.add(v, v, 0.5, 100, 0, f"c{i}")
    return a


def test_safety_switch_ignores_a_few_unlucky_conversations_but_trips_on_a_real_regression():
    from humboldt.config import GatewayConfig
    from humboldt import rollout as RO
    import random
    rng = random.Random(3)
    cfg = GatewayConfig(backends=[], rollout={"mode": "split", "control_policy": "geo_round_robin"})
    conv = lambda scale: [rng.uniform(0.1, 0.6) * scale for _ in range(32)]   # agent conversations, ~32 calls
    # 7 conversations a side, one long cold conversation on Humboldt's side: too little evidence to act on
    few_h = _conv_arm([conv(1) for _ in range(6)] + [[6.0] * 32])
    few_c = _conv_arm([conv(1) for _ in range(7)])
    assert RO.check_guardrail(cfg, {"humboldt": few_h, "geo_round_robin": few_c}) is None
    # 40 conversations a side, Humboldt consistently three times slower: trips
    slow = _conv_arm([conv(3) for _ in range(40)])
    ok = _conv_arm([conv(1) for _ in range(40)])
    reason = RO.check_guardrail(cfg, {"humboldt": slow, "geo_round_robin": ok})
    assert reason and "90% range" in reason


def test_pilot_range_accounts_for_conversations():
    """Correlated calls within conversations must widen the range compared with treating each call as independent."""
    from humboldt.stats import by_session, cluster_bootstrap_diff, bootstrap_diff
    import random
    rng = random.Random(5)
    mk = lambda: [[rng.lognormvariate(0, 0.8)] * 30 for _ in range(40)]   # each conversation has its own speed
    a, b = mk(), mk()
    flat = lambda g: [v for x in g for v in x]
    naive = bootstrap_diff(flat(a), flat(b), p=95, n=300)
    clus = cluster_bootstrap_diff(a, b, p=95, n=300)
    assert (clus["ci_high"] - clus["ci_low"]) > 1.5 * (naive["ci95_high"] - naive["ci95_low"])


def _cached_view(states, cached):
    from humboldt.policy import ClusterView
    from humboldt.prefix import PrefixIndex
    idx = PrefixIndex({s.name: 10_000 for s in states})
    for name, blocks in cached.items():
        idx.record(name, blocks)
    return ClusterView(states, {("london", "london"): 1.0}, idx, None)


def test_humboldt_counts_the_delay_it_causes_others():
    from humboldt.policy import BackendState, Humboldt, RouteRequest
    busy, idle = (BackendState(n, "london", slots=256, prefill_tps=50_000, inflight=i) for n, i in (("busy", 40), ("idle", 0)))
    busy.pending_prefill = idle.pending_prefill = 0.0
    blocks = [f"b{i}" for i in range(100)]
    req = RouteRequest("london", 6400, blocks, "s", 100, ())
    # half is cached on the busy server: quickest for this caller, but 40 others would wait while it reads the rest
    cached = {"busy": blocks[:60]}
    assert Humboldt(delay_weight=0, load_weight=0).choose(req, _cached_view([busy, idle], cached)).backend == "busy"
    d = Humboldt().choose(req, _cached_view([busy, idle], cached))
    assert d.backend == "idle" and abs(d.est_ttft_s - (0.001 + 6400 / 50_000)) < 1e-3   # reports the plain estimate


def test_cold_conversations_are_spread():
    from humboldt.policy import BackendState, Humboldt, RouteRequest
    st = [BackendState(f"g{i}", "london", slots=256, prefill_tps=50_000) for i in range(4)]
    p, v = Humboldt(), _cached_view(st, {})
    got = [p.choose(RouteRequest("london", 640, [f"{k}-{i}" for i in range(10)], f"s{k}", 10, ()), v).backend for k in range(8)]
    assert sorted(got[:4]) == sorted(got[4:]) == ["g0", "g1", "g2", "g3"]


def test_pilot_measures_whole_workflows():
    from humboldt.config import GatewayConfig
    from humboldt import rollout as RO
    from humboldt.stats import ArmStats
    import random
    rng, arms = random.Random(2), {}
    for name, k in (("humboldt", 0.6), ("geo_round_robin", 1.0)):
        a = arms[name] = ArmStats()
        for i in range(600):
            a.add(0.1, rng.uniform(1, 3) * k, 0.5, 100, 0, f"c{i // 6}")
    cfg = GatewayConfig(backends=[], rollout={"mode": "split"}, pilot={"metric": "response_mean", "target_improvement_pct": 20, "min_requests": 500})
    assert RO.pilot_verdict(cfg, arms)["status"] == "met"
    cfg.pilot["metric"] = "workflow_p50"
    assert RO.pilot_verdict(cfg, arms)["status"] == "collecting"       # nothing claimed without reported completions
    for name, k in (("humboldt", 0.6), ("geo_round_robin", 1.0)):
        arms[name].workflows.extend((rng.uniform(50, 150) * k, 6, True) for _ in range(200))
    v = RO.pilot_verdict(cfg, arms)
    assert v["status"] == "met" and "workflow" in v["metric_name"]


def test_simulated_server_never_loses_a_reply_that_ends_as_another_request_arrives():
    import asyncio
    from humboldt import mock

    async def go():
        eng = mock._LiveEngine(engine(), 1.0, lambda: None)
        clock = [0.0]

        def now():                       # time moves on between any two readings of the clock
            clock[0] += 0.5
            return clock[0]
        eng.now = now
        jobs = [mock._Job(n) for n in range(100, 2100, 100)]      # so some end inside every gap
        for j in jobs:
            eng.submit(j, 2000, 2000, 2000)
        await asyncio.wait_for(asyncio.gather(*(j.done for j in jobs)), 5)
    asyncio.run(go())
