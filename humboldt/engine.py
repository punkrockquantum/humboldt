"""A step-level model of a GPU serving an LLM with continuous batching (vLLM-style).

Each engine step runs every decoding request one token forward, plus up to a
budget of prompt tokens from waiting prefills (chunked prefill, first come first
served). Step time follows the usual roofline terms:

    step_ms = base_ms                       read the weights once
            + per_seq_ms   * decoding requests
            + kv_ms_per_1k * thousands of KV tokens read by attention
            + prefill_ms_per_token * prompt tokens in the step

GPU memory holds the KV cache of running requests plus the prefix cache of
finished ones; running requests take priority, so a busy GPU keeps less old
context. A request waits if its KV would not fit.

The engine is simulated as a fluid: rates are constant between events (a request
arrives, finishes its prompt, or finishes), which keeps a 32-GPU fleet fast to run.

Calibration (see calibrate() and results/CALIBRATION.md): parameters for an H100
reproduce NVIDIA's published TensorRT-LLM throughput for Llama 3.1 8B.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EngineParams:
    base_ms: float = 6.0              # weights read per step (16 GB BF16 at ~3 TB/s, plus overhead)
    per_seq_ms: float = 0.010         # per decoding request per step
    kv_ms_per_1k: float = 0.040       # per 1,000 KV tokens attended per step (131 KB/token at ~3.3 TB/s)
    prefill_ms_per_token: float = 0.032   # compute-bound prefill (~31k tokens/s for 8B BF16)
    chunk_tokens: int = 2048          # prompt tokens per step (vLLM max_num_batched_tokens)
    max_seqs: int = 256               # max concurrent requests (vLLM max_num_seqs)
    kv_tokens: int = 427_000          # GPU memory for KV, in tokens

    @classmethod
    def h100_llama8b_bf16(cls) -> "EngineParams":
        return cls()

    @classmethod
    def h100_llama8b_calibrated(cls) -> "EngineParams":
        """Fitted to NVIDIA's published H100 FP8 throughput; same values as results/calibration.json."""
        return cls(base_ms=2.4, per_seq_ms=0.004, kv_ms_per_1k=0.016, prefill_ms_per_token=0.014,
                   chunk_tokens=2048, max_seqs=256, kv_tokens=900_000)

    @classmethod
    def h100_llama8b_fp8(cls) -> "EngineParams":
        # FP8 weights and KV halve memory traffic; FP8 tensor cores roughly double prefill.
        return cls(base_ms=3.6, per_seq_ms=0.010, kv_ms_per_1k=0.020, prefill_ms_per_token=0.0165,
                   kv_tokens=900_000)


@dataclass
class _Run:
    job: object
    prefill_left: float          # prompt tokens still to compute
    out_left: float              # output tokens still to produce
    ctx: float                   # tokens of KV this request holds
    new_kv: float                # KV it adds beyond what the prefix cache already held
    phase: str = "prefill"


class GPUEngine:
    def __init__(self, params: EngineParams):
        self.p = params
        self.running: list[_Run] = []
        self.waiting: list = []          # (job, prefill_tokens, output_tokens, ctx, new_kv)
        self.t = 0.0
        self.version = 0
        self._rates = None

    # ---- memory
    def active_kv(self) -> float:
        """KV held by running requests: their whole context plus tokens generated so far."""
        return sum(r.ctx + (r.job.output_tokens - r.out_left if r.phase == "decode" else 0) for r in self.running)

    def free_kv(self) -> float:
        return self.p.kv_tokens - self.active_kv()

    def submit(self, now: float, job, prefill_tokens: float, output_tokens: int, ctx: float, new_kv: float):
        self.advance(now)
        self.waiting.append((job, prefill_tokens, output_tokens, ctx, new_kv))
        self._admit()
        self.version += 1

    def _admit(self):
        while self.waiting and len(self.running) < self.p.max_seqs:
            job, pf, out, ctx, new_kv = self.waiting[0]
            if new_kv + out > self.free_kv() and self.running:
                break
            self.waiting.pop(0)
            job.start_at = self.t
            self.running.append(_Run(job, max(1.0, pf), float(out), ctx, new_kv))

    # ---- rates
    def _compute(self):
        p = self.p
        dec = [r for r in self.running if r.phase == "decode"]
        pre = [r for r in self.running if r.phase == "prefill"]
        budget = p.chunk_tokens
        alloc = {}
        for r in pre:                       # first come, first served
            a = min(budget, r.prefill_left)
            if a <= 0:
                break
            alloc[id(r)] = a
            budget -= a
        ptok = p.chunk_tokens - budget
        kv = sum(r.ctx for r in self.running)
        step_ms = p.base_ms + p.per_seq_ms * len(dec) + p.kv_ms_per_1k * kv / 1000 + p.prefill_ms_per_token * ptok
        step_s = step_ms / 1000
        self._rates = (step_s, alloc)
        return step_s, alloc

    def next_event(self) -> float | None:
        if not self.running:
            return None
        step_s, alloc = self._compute()
        best = None
        for r in self.running:
            if r.phase == "prefill":
                a = alloc.get(id(r))
                if a:
                    dt = r.prefill_left / a * step_s
                else:
                    continue
            else:
                dt = r.out_left * step_s
            best = dt if best is None or dt < best else best
        return None if best is None else self.t + max(best, 1e-6)

    def advance(self, now: float) -> list:
        """Move the engine to time `now`; return [(event, job, time)] for first tokens and completions."""
        events = []
        while self.running and now > self.t + 1e-12:
            step_s, alloc = self._compute()
            nxt = self.next_event()
            until = min(now, nxt) if nxt is not None else now
            dt = until - self.t
            steps = dt / step_s
            for r in self.running:
                if r.phase == "prefill":
                    a = alloc.get(id(r))
                    if a:
                        r.prefill_left -= a * steps
                else:
                    r.out_left -= steps
            self.t = until
            done = []
            for r in self.running:
                if r.phase == "prefill" and r.prefill_left <= 1e-6:
                    r.phase = "decode"
                    events.append(("first_token", r.job, self.t))
                elif r.phase == "decode" and r.out_left <= 1e-6:
                    done.append(r)
                    events.append(("done", r.job, self.t))
            if done:
                self.running = [r for r in self.running if r not in done]
                self._admit()
            if nxt is None or until >= now:
                break
        self.t = max(self.t, now)
        if not self.running:
            self._admit()
        return events


def throughput(params: EngineParams, isl: int, osl: int, n: int = 2000) -> float:
    """Offline throughput (output tokens/s) with every request queued at once: a benchmark-style run."""
    class J:
        def __init__(self, o):
            self.output_tokens = o
            self.start_at = 0.0
    eng = GPUEngine(params)
    for _ in range(n):
        eng.waiting.append((J(osl), isl, osl, isl + osl, isl + osl))
    eng._admit()
    finished, t = 0, 0.0
    while eng.running or eng.waiting:
        nxt = eng.next_event()
        if nxt is None:
            break
        for ev, _, _ in eng.advance(nxt):
            if ev == "done":
                finished += 1
        t = eng.t
    return finished * osl / t if t else 0.0
