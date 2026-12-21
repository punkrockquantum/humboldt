"""KV-cache tiers beyond GPU memory, and what it costs to use each one.

Serving engines can keep a conversation's KV cache in more places than GPU
memory. LMCache (Apache 2.0), for example, writes it through to CPU memory, local
disk and stores shared across servers, and can reuse cached document chunks at
any position in the prompt (CacheBlend). That runs inside the serving engine,
not in Humboldt. Humboldt's job is to know where context lives and price it:

    GPU memory          free
    CPU memory          load over PCIe          (~380k tokens/s for an 8B model)
    shared site store   load over the network   (~95k tokens/s at 100 Gb/s)
    chunk reuse         load, plus recompute ~15% of the reused tokens to blend
    nothing             prefill from scratch    (a few thousand tokens/s per request)

The same class models the real caches in the simulator and the router's estimate
of them. Only hashes are held, never content.
"""
from __future__ import annotations

from dataclasses import dataclass

from .prefix import LRUBlockCache

BLEND_RECOMPUTE = 0.15      # share of reused chunk tokens recomputed when blending (CacheBlend paper)


@dataclass
class TierSpec:
    """What one server's engine can do beyond GPU prefix caching."""
    cpu_cache_tokens: int = 0          # CPU-memory tier (0 = none)
    cpu_load_tps: float = 380_000.0    # tokens/s loaded back from CPU memory
    blend: bool = False                # reuses cached chunks at any position
    site_load_tps: float = 95_000.0    # tokens/s loaded from the site's shared store


def _lru(blocks: int) -> LRUBlockCache | None:
    return LRUBlockCache(blocks) if blocks > 0 else None


class TieredCache:
    def __init__(self, gpu_tokens: dict, specs: dict, site_of: dict, site_tokens: dict,
                 block_tokens: int = 64, factor: float = 1.0):
        bt = block_tokens
        self.bt, self.specs, self.site_of = bt, specs, site_of
        self.gpu = {n: LRUBlockCache(int(t * factor) // bt) for n, t in gpu_tokens.items()}
        self.cpu = {n: _lru(int(specs[n].cpu_cache_tokens * factor) // bt) for n in gpu_tokens}
        self.site = {s: _lru(int(t * factor) // bt) for s, t in site_tokens.items()}
        # position-independent chunk keys, for engines that blend
        self.gpu_c = {n: LRUBlockCache(int(t * factor) // bt) for n, t in gpu_tokens.items()}
        self.cpu_c = {n: _lru(int(specs[n].cpu_cache_tokens * factor) // bt) for n in gpu_tokens}
        self.site_c = {s: _lru(int(t * factor) // bt) for s, t in site_tokens.items()}

    def add_backend(self, name: str, gpu_tokens: int, spec: TierSpec, site: str) -> None:
        self.specs[name], self.site_of[name] = spec, site
        self.gpu[name] = LRUBlockCache(gpu_tokens // self.bt)
        self.gpu_c[name] = LRUBlockCache(gpu_tokens // self.bt)
        self.cpu[name] = _lru(spec.cpu_cache_tokens // self.bt)
        self.cpu_c[name] = _lru(spec.cpu_cache_tokens // self.bt)

    def remove_backend(self, name: str) -> None:
        for d in (self.gpu, self.gpu_c, self.cpu, self.cpu_c, self.specs, self.site_of):
            d.pop(name, None)

    def lookup(self, name: str, hashes, chunks=()) -> tuple[int, int, int, int]:
        """Blocks served from (GPU, CPU, site store, chunk reuse), in that order of preference."""
        n1 = self.gpu[name].match(hashes)
        rest = hashes[n1:]
        cpu = self.cpu.get(name)
        n2 = cpu.match(rest) if cpu is not None and rest else 0
        rest = rest[n2:]
        site = self.site.get(self.site_of.get(name))
        n3 = site.match(rest) if site is not None and rest else 0
        n4 = 0
        if self.specs[name].blend and chunks:
            start = n1 + n2 + n3
            stores = [c for c in (self.gpu_c[name], self.cpu_c.get(name), self.site_c.get(self.site_of.get(name))) if c is not None]
            for k in chunks[start:]:
                if any(k in s._d for s in stores):
                    n4 += 1
        return n1, n2, n3, n4

    def store(self, name: str, hashes, chunks=()) -> None:
        """Write-through: the GPU, its CPU tier and the site store all keep the blocks."""
        self.gpu[name].touch(hashes)
        if self.cpu.get(name) is not None:
            self.cpu[name].touch(hashes)
        site = self.site.get(self.site_of.get(name))
        if site is not None:
            site.touch(hashes)
        if chunks:
            self.gpu_c[name].touch(chunks)
            if self.cpu_c.get(name) is not None:
                self.cpu_c[name].touch(chunks)
            sc = self.site_c.get(self.site_of.get(name))
            if sc is not None:
                sc.touch(chunks)

    def clear(self) -> None:
        for group in (self.gpu, self.cpu, self.site, self.gpu_c, self.cpu_c, self.site_c):
            for c in group.values():
                if c is not None:
                    c.clear()


def prefill_seconds(prompt_tokens: int, hit: tuple, prefill_tps: float, spec: TierSpec, bt: int) -> tuple[float, int]:
    """Time before the first token can be produced, and tokens reused from any tier."""
    n1, n2, n3, n4 = hit
    reused = min(prompt_tokens, (n1 + n2 + n3 + n4) * bt)
    uncached = max(1, prompt_tokens - reused)
    t = uncached / prefill_tps
    t += n2 * bt / spec.cpu_load_tps
    t += n3 * bt / spec.site_load_tps
    t += n4 * bt * (BLEND_RECOMPUTE / prefill_tps + 1 / spec.site_load_tps)
    return t, reused
