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

`python scripts/fetch_traces.py` downloads them into data/ (not committed).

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

DATA = Path(__file__).resolve().parent.parent / "data"
MOONCAKE_BLOCK = 512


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
    for i, line in enumerate(open(DATA / "mooncake" / f"{name}.jsonl")):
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
    path = path or DATA / "copilot_hour.json"
    data = json.loads(path.read_text())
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
