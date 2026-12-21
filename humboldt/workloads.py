"""Synthetic AI workloads with realistic prompt-sharing structure.

A prompt is a list of *segments* (system prompt, documents, each user turn,
each assistant reply). Segments that are shared (the same system prompt across
many sessions, the growing history within one session) are what prefix caching
can reuse. The same segments render to deterministic text for live tests, so
the simulator and the live gateway see identical prefix structure.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

REGIONS = {"london": 0.40, "frankfurt": 0.25, "virginia": 0.35}


@dataclass
class Turn:
    new_segments: list          # [(seg_id, tokens)] appended before this call
    output_tokens: int
    reply_segment: tuple        # (seg_id, tokens) the reply becomes in history
    think_s: float              # gap after the reply before the next turn
    keep_tokens: int | None = None   # if set, history is cut to this many tokens first (context rewritten)


@dataclass
class Session:
    sid: str
    kind: str
    region: str
    start_s: float
    turns: list = field(default_factory=list)


def _region(rng: random.Random) -> str:
    return rng.choices(list(REGIONS), weights=list(REGIONS.values()))[0]


def _chat(rng, sid, region, t0):
    app = rng.randrange(8)
    sys_tokens = 800 + app * 100
    s = Session(sid, "chat", region, t0)
    segs = [(f"sys-chat-{app}", sys_tokens)]
    for i in range(rng.randint(3, 10)):
        segs.append((f"{sid}-u{i}", rng.randint(30, 300)))
        out = rng.randint(100, 400)
        s.turns.append(Turn(segs, out, (f"{sid}-a{i}", out), rng.uniform(3, 15)))
        segs = []
    return s


def _agent(rng, sid, region, t0):
    agent = rng.randrange(3)
    s = Session(sid, "agent", region, t0)
    segs = [(f"sys-agent-{agent}", 4000 + agent * 2000)]
    for i in range(rng.randint(6, 20)):
        segs.append((f"{sid}-tool{i}", rng.randint(300, 2000)))
        out = rng.randint(80, 300)
        s.turns.append(Turn(segs, out, (f"{sid}-a{i}", out), rng.uniform(0.3, 2.0)))
        segs = []
    return s


def _rag(rng, sid, region, t0):
    doc = rng.randrange(30)
    s = Session(sid, "rag", region, t0)
    segs = [("sys-rag", 400), (f"doc-{doc}", 3000 + (doc * 173) % 5000)]
    for i in range(rng.randint(1, 4)):
        segs.append((f"{sid}-u{i}", rng.randint(30, 100)))
        out = rng.randint(150, 400)
        s.turns.append(Turn(segs, out, (f"{sid}-a{i}", out), rng.uniform(5, 20)))
        segs = []
    return s


def _rag_multi(rng, sid, region, t0):
    """RAG as deployed: each question retrieves the top few chunks from a shared corpus,
    in relevance order, so the same chunk appears at different positions in different
    prompts. Popular chunks are retrieved far more often than others."""
    s = Session(sid, "rag_multi", region, t0)
    segs = [("sys-rag", 400)]
    for i in range(rng.randint(1, 4)):
        picks = []
        while len(picks) < 4:
            c = min(299, int(rng.paretovariate(1.2)) - 1)
            if c not in picks:
                picks.append(c)
        segs += [(f"chunk-{c}", 400 + (c * 97) % 900) for c in picks]
        segs.append((f"{sid}-u{i}", rng.randint(30, 100)))
        out = rng.randint(150, 400)
        s.turns.append(Turn(segs, out, (f"{sid}-a{i}", out), rng.uniform(5, 20)))
        segs = []
    return s


def _single(rng, sid, region, t0):
    """Control workload: one-shot, unique prompts. Caching cannot help."""
    s = Session(sid, "single", region, t0)
    s.turns.append(Turn([(f"{sid}-u0", rng.randint(200, 800))], rng.randint(100, 300),
                        (f"{sid}-a0", 0), 0.0))
    return s


KINDS = {"chat": _chat, "agent": _agent, "rag": _rag, "rag_multi": _rag_multi, "single": _single}

MIXES = {
    "chat": {"chat": 1.0},
    "agent": {"agent": 1.0},
    "rag": {"rag": 1.0},
    "single": {"single": 1.0},
    "mixed": {"chat": 0.45, "agent": 0.25, "rag": 0.2, "single": 0.1},
    "rag_multi": {"rag_multi": 1.0},
    "mixed_rag": {"chat": 0.35, "agent": 0.2, "rag_multi": 0.35, "single": 0.1},
}


def generate(mix: str, sessions_per_s: float, duration_s: float, seed: int = 7) -> list[Session]:
    rng = random.Random(seed)
    weights = MIXES[mix]
    out, t, n = [], 0.0, 0
    while True:
        t += rng.expovariate(sessions_per_s)
        if t > duration_s:
            return out
        kind = rng.choices(list(weights), weights=list(weights.values()))[0]
        out.append(KINDS[kind](rng, f"s{n}", _region(rng), t))
        n += 1


# ---------------------------------------------------------------- rendering

def segment_blocks(segments: list, block_tokens: int, prev=0) -> list:
    """Chained block keys for the simulator (hash of tuples, not text)."""
    keys = []
    for seg_id, tokens in segments:
        for i in range(max(0, tokens // block_tokens)):
            prev = hash((prev, seg_id, i))
            keys.append(prev)
    return keys


class BlockStream:
    """Block keys over a prompt's whole token stream, as an engine computes them.

    A block is cached only when full; its key depends on every token before it,
    so equal keys mean an equal prefix. Short segments (a brief user message) share
    blocks with their neighbours instead of being dropped. Appending is incremental;
    rewriting history (keep fewer tokens) recomputes from the kept segments."""

    __slots__ = ("bt", "segments", "keys", "pending", "fill", "tokens")

    def __init__(self, block_tokens: int):
        self.bt = block_tokens
        self.segments: list = []
        self.keys: list = []
        self.pending: list = []      # (seg_id, start, end) pieces of the unfinished block
        self.fill = 0
        self.tokens = 0

    def copy(self) -> "BlockStream":
        b = BlockStream(self.bt)
        b.segments, b.keys, b.pending = list(self.segments), list(self.keys), list(self.pending)
        b.fill, b.tokens = self.fill, self.tokens
        return b

    def extend(self, segments) -> "BlockStream":
        bt = self.bt
        for seg_id, n in segments:
            self.segments.append((seg_id, n))
            self.tokens += n
            pos = 0
            while pos < n:
                take = min(n - pos, bt - self.fill)
                self.pending.append((seg_id, pos, pos + take))
                self.fill += take
                pos += take
                if self.fill == bt:
                    prev = self.keys[-1] if self.keys else 0
                    self.keys.append(hash((prev, tuple(self.pending))))
                    self.pending, self.fill = [], 0
        return self

    def truncated(self, keep_tokens: int) -> "BlockStream":
        b = BlockStream(self.bt)
        left = keep_tokens
        for seg_id, n in self.segments:
            if left <= 0:
                break
            b.extend([(seg_id, min(n, left))])
            left -= n
        return b


def segment_chunks(segments: list, block_tokens: int) -> list:
    """Position-independent keys: the same chunk gets the same keys wherever it appears."""
    keys = []
    for seg_id, tokens in segments:
        for i in range(max(0, tokens // block_tokens)):
            keys.append(hash(("chunk", seg_id, i)))
    return keys


_WORDS = ("route cache token prefill decode fabric region latency queue model "
          "context window shard batch kernel tensor vector stream packet path").split()


def segment_text(seg_id: str, tokens: int) -> str:
    """Deterministic filler text for a segment, ~4 chars per token."""
    rng = random.Random(seg_id)
    target = tokens * 4
    words, n = [], 0
    while n < target:
        w = rng.choice(_WORDS)
        words.append(w)
        n += len(w) + 1
    return (" ".join(words))[:target]
