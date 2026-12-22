"""Real production traces, converted into replayable sessions.

Sources (all public):
  Mooncake (Moonshot AI's Kimi service), FAST'25 release, Apache 2.0
    https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces
    Per request: arrival time, input and output length, and hash ids of each
    512-token block, chained so equal ids mean an equal prefix. This is real
    prefix sharing between requests.
  GitHub Copilot coding-agent traces, June 2026, Azure Public Dataset, CC-BY 4.0
    https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md
    Per agent session: every LLM call with timestamp, duration, prompt, completion
    and cached tokens. Real agent conversations with real timing.
  Azure LLM inference trace 2024, Azure Public Dataset, CC-BY 4.0
    https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md
    A week of request arrivals: the real daily load curve.

The Mooncake and Copilot files used by the evidence ship in humboldt/data/ (licences in its README).
`python scripts/fetch_traces.py` downloads the originals into data/ (not committed).

None of the traces say where callers are. Regions are assigned per session with a
fixed hash, using stated shares: that is an assumption, reported as such.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime
from pathlib import Path

from .workloads import Session, Turn

DATA = Path(__file__).resolve().parent.parent / "data"      # optional: full downloads from scripts/fetch_traces.py
SHIPPED = Path(__file__).resolve().parent / "data"          # the traces used by the evidence, in the package
MOONCAKE_BLOCK = 512


def _open(relative: str):
    """The shipped copy of a trace, or one downloaded into data/."""
    shipped = SHIPPED / (Path(relative).name + ".gz")
    return gzip.open(shipped, "rt", encoding="utf-8") if shipped.exists() else (DATA / relative).open(encoding="utf-8")


def assign_region(key: str, shares: dict) -> str:
    x = int(hashlib.blake2b(key.encode(), digest_size=8).hexdigest(), 16) / 2 ** 64
    acc = 0.0
    for region, share in shares.items():
        acc += share
        if x < acc:
            return region
    return list(shares)[-1]


def mooncake(name: str = "conversation_trace", shares: dict | None = None, start_s: float = 0.0,
             duration_s: float | None = None, speed: float = 1.0) -> list[Session]:
    """Each request becomes a one-turn session whose prompt is its chain of 512-token blocks.

    speed > 1 compresses time, raising the request rate by that factor."""
    shares = shares or {"london": 0.40, "frankfurt": 0.25, "virginia": 0.35}
    out = []
    for i, line in enumerate(_open(f"mooncake/{name}.jsonl")):
        r = json.loads(line)
        t = r["timestamp"] / 1000
        if t < start_s or (duration_s is not None and t >= start_s + duration_s):
            continue
        n = len(r["hash_ids"])
        segs = []
        for j, h in enumerate(r["hash_ids"]):
            tokens = MOONCAKE_BLOCK if j < n - 1 else r["input_length"] - MOONCAKE_BLOCK * (n - 1)
            segs.append((f"mc-{h}", max(1, tokens)))
        sid = f"mc{i}"
        s = Session(sid, "mooncake", assign_region(sid, shares), (t - start_s) / speed)
        s.turns.append(Turn(segs, max(1, r["output_length"]), (f"{sid}-a", 0), 0.0))
        out.append(s)
    return out


def _calls(session: dict):
    for turn in session.get("turns") or []:
        for c in turn.get("llm_calls") or []:
            tk = c.get("tokens") or {}
            if tk.get("prompt") and c.get("result") != "Failure":
                ts = datetime.fromisoformat(c["timestamp"].replace("Z", "")[:26])
                yield ts, (c.get("duration_ms") or 0) / 1000, tk["prompt"], tk.get("completion") or 0, tk.get("cached") or 0


def extract_copilot(day_dir: Path, hour_utc: int, out: Path) -> dict:
    """Keep sessions whose first call falls in one hour of one day; store only the numbers needed."""
    rows, stats = [], {"sessions": 0, "calls": 0, "prompt": 0, "cached": 0}
    for f in sorted(day_dir.glob("*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            s = json.loads(line)
            calls = sorted(_calls(s))
            if not calls or calls[0][0].hour != hour_utc:
                continue
            t0 = calls[0][0].replace(minute=0, second=0, microsecond=0)
            rows.append({"id": s["session_id"][:12],
                         "calls": [[round((ts - t0).total_seconds(), 3), round(d, 3), p, c, k] for ts, d, p, c, k in calls]})
            stats["sessions"] += 1
            stats["calls"] += len(calls)
            stats["prompt"] += sum(c[2] for c in calls)
            stats["cached"] += sum(c[4] for c in calls)
    out.write_text(json.dumps({"hour_utc": hour_utc, "stats": stats, "sessions": rows}))
    return stats


def copilot(path: Path | None = None, shares: dict | None = None, max_prompt: int | None = None,
            sample: float = 1.0, speed: float = 1.0) -> list[Session]:
    """Each agent session becomes a chain of calls. A call that extends the previous context
    reuses it; when the context was rewritten (shorter than before) only the part both share
    counts as a prefix, the most favourable reading for every router alike."""
    shares = shares or {"london": 0.40, "frankfurt": 0.25, "virginia": 0.35}
    data = json.loads(path.read_text() if path else _open("copilot_hour.json").read())
    out = []
    for s in data["sessions"]:
        if sample < 1.0 and int(hashlib.blake2b(s["id"].encode(), digest_size=4).hexdigest(), 16) / 2 ** 32 >= sample:
            continue
        calls = s["calls"]
        if max_prompt:
            calls = [c for c in calls if c[2] <= max_prompt]
        if not calls:
            continue
        sid = f"cp{s['id']}"
        sess = Session(sid, "copilot", assign_region(sid, shares), calls[0][0] / speed)
        context = 0
        for k, (t, dur, prompt, completion, cached) in enumerate(calls):
            keep = None
            if prompt >= context:
                new = prompt - context
            else:
                keep = min(prompt, context)
                keep = int(keep * 0.98)          # assume the tail of the old context was rewritten
                new = prompt - keep
            nxt = calls[k + 1][0] if k + 1 < len(calls) else t + dur
            gap = max(0.0, (nxt - t - dur)) / speed      # tool and user time between calls
            turn = Turn([(f"{sid}-n{k}", max(1, new))], max(1, completion), (f"{sid}-r{k}", completion), gap)
            turn.keep_tokens = keep
            sess.turns.append(turn)
            context = prompt + completion
        out.append(sess)
    return sorted(out, key=lambda x: x.start_s)


def azure_daily_curve(kind: str = "conv") -> dict:
    """Requests per 5 minutes over the week, from the Azure 2024 trace (pre-aggregated by fetch_traces)."""
    return json.loads((DATA / f"azure_{kind}_5min.json").read_text())


# ----------------------------------------------------------------- Hugging Face datasets
# harvardMadsys/freeinference_agentic_trace (CC BY 4.0, 2026): real agent sessions through the
# FreeInference gateway, with each request's start/end, measured time to first token, prompt /
# completion / cached tokens, and chained 16-token block ids for exact prefix replay.
# Raw files: release/<week>/traces/<day>.jsonl.zst, one session per line, requests nested,
# subagents nested under their tool call.
FI_BLOCK = 16


def _fi_sessions(obj: dict, out: list) -> None:
    out.append(obj)
    for req in obj.get("requests") or []:
        for tc in req.get("tool_calls") or []:
            sub = tc.get("subagent")
            if isinstance(sub, dict) and sub.get("requests"):
                _fi_sessions(sub, out)


def freeinference(paths, shares: dict | None = None, max_sessions: int | None = None,
                  speed: float = 1.0) -> tuple[list[Session], dict]:
    """Convert FreeInference agent sessions; returns (sessions, production stats).

    Each request's prompt is rebuilt from its block ids, so prefixes match across requests and
    sessions exactly as recorded. Production stats (measured TTFT, provider-reported cached
    tokens) are returned for comparison with simulated results."""
    import io
    shares = shares or {"london": 0.40, "frankfurt": 0.25, "virginia": 0.35}
    raw = []
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        p = Path(p)
        if p.suffix == ".zst":
            import zstandard
            stream = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(p.open("rb")), encoding="utf-8")
        else:
            stream = p.open()
        for line in stream:
            if line.strip():
                _fi_sessions(json.loads(line), raw)
            if max_sessions and len(raw) >= max_sessions:
                break
    t_min = min((s.get("start_ms") or 0) for s in raw) if raw else 0
    sessions, ttft, prompt, cached = [], [], 0, 0
    for i, s in enumerate(raw):
        reqs = sorted([r for r in s.get("requests") or [] if (r.get("provider_tokens") or {}).get("prompt")],
                      key=lambda r: r.get("start_ms") or 0)
        if not reqs:
            continue
        sid = f"fi{s.get('session_id', i)}"
        sess = Session(sid, "freeinference", assign_region(sid, shares), ((reqs[0]["start_ms"] - t_min) / 1000) / speed)
        for k, r in enumerate(reqs):
            tok = r["provider_tokens"]
            blocks = r.get("block_ids") or []
            segs = [(f"fi-{b}", FI_BLOCK) for b in blocks]
            rest = tok["prompt"] - FI_BLOCK * len(blocks)
            if rest > 0:
                segs.append((f"{sid}-t{k}", rest))
            nxt = reqs[k + 1]["start_ms"] if k + 1 < len(reqs) else r.get("end_ms") or r["start_ms"]
            gap = max(0.0, (nxt - (r.get("end_ms") or r["start_ms"])) / 1000) / speed
            turn = Turn(segs, max(1, tok.get("completion") or 1), (f"{sid}-r{k}", 0), gap)
            turn.keep_tokens = 0          # the block ids describe the whole prompt
            sess.turns.append(turn)
            if r.get("ttft_ms") is not None:
                ttft.append(r["ttft_ms"] / 1000)
            prompt += tok["prompt"]
            cached += tok.get("cached") or 0
        sessions.append(sess)
    from .stats import pct
    stats = {"sessions": len(sessions), "requests": sum(len(s.turns) for s in sessions),
             "production_cached_share": cached / prompt if prompt else None,
             "production_ttft_p50_s": pct(ttft, 50) if ttft else None,
             "production_ttft_p99_s": pct(ttft, 99) if ttft else None}
    return sorted(sessions, key=lambda x: x.start_s), stats


# sammshen/lmcache-agentic-traces (CC BY 4.0): agent runs on SWE-bench Verified, GAIA and WildClaw
# with the full cumulative message list of every call. Real text, so a real GPU benchmark can
# replay exact prompts. Fields: session_id, model, input (OpenAI messages), pre_gap (s), output_length.
def lmcache_agentic(rows) -> list[dict]:
    """Group rows into sessions for bench.live: [{session_id, calls: [{messages, output_length, pre_gap}]}]."""
    by = {}
    for r in rows:
        by.setdefault(r["session_id"], []).append({"messages": r["input"], "output_length": int(r["output_length"]),
                                                   "pre_gap": float(r.get("pre_gap") or 0.0)})
    return [{"session_id": k, "calls": v} for k, v in by.items()]
