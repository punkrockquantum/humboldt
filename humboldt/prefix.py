"""Prefix hashing and a per-backend LRU index of cached prompt blocks.

Inference engines with prefix caching (vLLM, SGLang, TGI) reuse the KV cache
for any leading run of identical prompt blocks. The router mirrors that idea:
it chains a hash over fixed-size blocks of the prompt, so two prompts share
leading hashes exactly as long as they share a leading prefix.

Only hashes are kept. No prompt content is stored anywhere.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Iterable, Sequence

CHARS_PER_TOKEN = 4          # rough average for English text / code
DEFAULT_BLOCK_TOKENS = 64


def approx_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def messages_to_text(messages: Sequence[dict]) -> str:
    """Serialise chat messages in a stable way that preserves prefix order."""
    parts = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, list):  # OpenAI multi-part content
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(f"<|{m.get('role', 'user')}|>{content}")
    return "".join(parts)


def chain_hashes(text: str, block_tokens: int = DEFAULT_BLOCK_TOKENS) -> list[str]:
    """Chained hashes of each *full* block of the text.

    hash_i depends on every block before it, so equal hash_i means equal prefix.
    """
    block_chars = block_tokens * CHARS_PER_TOKEN
    out: list[str] = []
    prev = b""
    for start in range(0, len(text) - block_chars + 1, block_chars):
        h = hashlib.blake2b(prev + text[start:start + block_chars].encode(), digest_size=12)
        prev = h.digest()
        out.append(h.hexdigest())
    return out


class LRUBlockCache:
    """LRU set of block hashes with a fixed capacity, modelling one KV cache."""

    def __init__(self, capacity_blocks: int):
        self.capacity = max(1, int(capacity_blocks))
        self._d: OrderedDict = OrderedDict()

    def match(self, hashes: Sequence) -> int:
        """Number of leading blocks present (the reusable prefix)."""
        n = 0
        for h in hashes:
            if h in self._d:
                n += 1
            else:
                break
        return n

    def touch(self, hashes: Iterable) -> None:
        d = self._d
        for h in hashes:
            if h in d:
                d.move_to_end(h)
            else:
                d[h] = None
        while len(d) > self.capacity:
            d.popitem(last=False)

    def clear(self) -> None:
        self._d.clear()

    def resize(self, capacity_blocks: int) -> None:
        """Change capacity, evicting the least recently used blocks if needed."""
        self.capacity = max(1, int(capacity_blocks))
        d = self._d
        while len(d) > self.capacity:
            d.popitem(last=False)

    def __len__(self) -> int:
        return len(self._d)


class PrefixIndex:
    """The router's *estimate* of what each backend has cached.

    It is updated optimistically when a request is routed. Real backends may
    evict earlier, so the capacity estimate should be conservative.
    """

    def __init__(self, capacity_blocks: dict[str, int]):
        self.caches = {name: LRUBlockCache(c) for name, c in capacity_blocks.items()}

    def match(self, backend: str, hashes: Sequence) -> int:
        return self.caches[backend].match(hashes)

    def record(self, backend: str, hashes: Sequence) -> None:
        self.caches[backend].touch(hashes)

    def clear(self) -> None:
        for c in self.caches.values():
            c.clear()
