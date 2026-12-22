"""The OpenAI-compatible endpoint: choose a server, forward the request, measure the answer."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .. import rollout
from ..config import save_config
from ..policy import BackendState, RouteRequest
from ..prefix import approx_tokens, chain_hashes, messages_to_text
from ..workflows import key_of
from .router import Router, auth_headers, session_key
from .web import body_of, client_guard

RETRY_AFTER_S = 10
SAFETY_CHECK_EVERY = 25      # the check resamples conversations, so it runs every so many requests


@dataclass
class Call:
    """One request on its way through. Settles its counts on the server exactly once, however it ends."""
    router: Router
    server: BackendState
    ticket: object
    arm: str
    group: str               # what stays on one side of a split, and counts as one unit in the statistics
    hashes: list
    text: str
    prompt_tokens: int
    t_in: float
    overhead_ms: float
    settled: bool = field(default=False)

    def first_token(self) -> None:
        self.server.first_token(self.ticket)

    def _settle(self) -> bool:
        if self.settled:
            return False
        self.settled = True
        self.server.first_token(self.ticket)
        self.server.inflight = max(0, self.server.inflight - 1)
        return True

    def failed(self, server_fault: bool = True) -> None:
        """No usable answer. The caller giving up, or sending a bad request, is not counted against anyone."""
        if self._settle() and server_fault:
            self.router.stats(self.arm).errors += 1
            self._safety_check()

    def _safety_check(self) -> None:
        cfg, arms = self.router.cfg, self.router.arms
        if cfg.rollout and sum(a.requests + a.errors for a in arms.values()) % SAFETY_CHECK_EVERY == 0:
            reason = rollout.check_guardrail(cfg, arms)
            if reason:
                rollout.trip(cfg, reason)
                save_config(cfg)

    def finished(self, ttft: float | None, content: str, usage) -> None:
        """ttft is None for a non-streamed reply: its first token cannot be seen from here."""
        if not self._settle():
            return
        r, scale = self.router, self.router.cfg.time_scale          # demos run faster than real time
        e2e = (time.perf_counter() - self.t_in) / scale
        self.server.observe_service(max(0.0, e2e))
        if content:
            r.record(self.server.name, chain_hashes(self.text + f"<|assistant|>{content}", r.cfg.block_tokens))
        details = (usage.get("prompt_tokens_details") or {}) if isinstance(usage, dict) else {}
        r.stats(self.arm).add(None if ttft is None else ttft / scale, e2e, self.overhead_ms, self.prompt_tokens, details.get("cached_tokens"), self.group)
        self._safety_check()


def register(app: FastAPI, router: Router) -> None:
    cfg = router.cfg

    @app.get("/v1/models", dependencies=client_guard)
    async def models(request: Request):
        for st in router.view.healthy():
            b = router.backend_cfg[st.name]
            try:
                r = await request.app.state.client.get(b.url.rstrip("/") + "/v1/models", headers=auth_headers(b, cfg))
                return JSONResponse(r.json(), status_code=r.status_code)
            except (httpx.HTTPError, ValueError):
                continue
        raise HTTPException(503, "No server is answering.")

    @app.post("/v1/workflows/complete", dependencies=client_guard)
    async def complete_workflow(request: Request):
        """The client says a workflow has ended, and optionally whether it succeeded."""
        wid = request.headers.get("x-workflow-id")
        if not wid:
            raise HTTPException(400, "Send the X-Workflow-Id header.")
        success = (await body_of(request)).get("success")
        if success is not None and not isinstance(success, bool):
            raise HTTPException(400, "success must be true or false.")
        done = router.workflows.complete(key_of(wid), success, time.perf_counter(), router.arms, cfg.time_scale)
        if done is None:
            raise HTTPException(404, "No open workflow with this ID.")
        return done

    @app.post("/v1/chat/completions", dependencies=client_guard)
    async def chat(request: Request):
        t_in = time.perf_counter()
        body = await body_of(request)
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise HTTPException(400, "messages must be a list of chat messages.")
        text = messages_to_text(messages)
        hashes = chain_hashes(text, cfg.block_tokens)
        # position-independent keys per message, for engines that reuse chunks anywhere
        chunks = [h for m in messages for h in chain_hashes(messages_to_text([m]), cfg.block_tokens)] \
            if router.view.tiers is not None else ()
        prompt_tokens = approx_tokens(text)
        region = request.headers.get("x-client-region", cfg.default_region)
        session = session_key(request.headers, hashes, text)
        wid, forced = request.headers.get("x-workflow-id"), request.headers.get("x-humboldt-policy")
        group = key_of(wid if wid else "session " + session)
        arm = router.arm_for(group, forced)
        if wid:
            router.workflows.start_call(group, arm, t_in)
        want = body.get("max_tokens") or body.get("max_completion_tokens")
        req = RouteRequest(region, prompt_tokens, hashes, session, want if isinstance(want, int) and want > 0 else 256, chunks)
        shadowing = (cfg.rollout or {}).get("mode") == "shadow" and not forced
        stream = bool(body.get("stream"))
        client: httpx.AsyncClient = request.app.state.client

        tried: set = set()
        why = "no healthy server in the sites this caller's data may go to"
        for _attempt in range(cfg.max_retries + 1):
            try:
                d = router.policies[arm].choose(req, router.view, exclude=tried)
            except (ValueError, ZeroDivisionError):      # nothing left that this caller may use
                break
            if shadowing and not tried:
                record_shadow(router, req, d.backend)
            tried.add(d.backend)
            st, b = router.view.by_name[d.backend], router.backend_cfg[d.backend]
            out = dict(body)
            if b.model:
                out["model"] = b.model
            if stream:
                out.setdefault("stream_options", {"include_usage": True})
            unread = max(1, prompt_tokens - router.view.index.match(d.backend, hashes) * cfg.block_tokens)
            st.inflight += 1
            call = Call(router, st, st.sent(unread), arm, group, hashes, text, prompt_tokens, t_in,
                        (time.perf_counter() - t_in) * 1000)
            router.record(d.backend, hashes, chunks)
            try:
                resp = await client.send(client.build_request(
                    "POST", b.url.rstrip("/") + "/v1/chat/completions", json=out,
                    headers={**auth_headers(b, cfg), "x-client-region": region}), stream=True)
                if resp.status_code >= 500:
                    await resp.aclose()
                    raise httpx.HTTPStatusError(f"answered {resp.status_code}", request=resp.request, response=resp)
                if resp.status_code == 429 and len(tried) < min(len(router.states), cfg.max_retries + 1):
                    await resp.aclose()                  # busy, not broken: try another server
                    call.failed(server_fault=False)
                    why = f"{d.backend} is rate limited"
                    continue
                raw = None if stream and resp.status_code < 400 else await resp.aread()
            except httpx.HTTPError as e:
                call.failed()
                st.healthy, why = False, f"{d.backend} {str(e) or type(e).__name__}"
                if cfg.scrape_interval_s <= 0:           # nothing else would bring it back
                    asyncio.get_running_loop().call_later(RETRY_AFTER_S, setattr, st, "healthy", True)
                continue
            except BaseException:                        # the caller went away while we waited
                call.failed(server_fault=False)
                raise

            router.decisions.append({"t": time.time(), "session": session[:12], "region": region, "arm": arm,
                                     "backend": d.backend, "reason": d.reason, "est_ttft_s": d.est_ttft_s,
                                     "est_cached_tokens": d.est_cached_tokens, "scores": d.scores})
            headers = {"x-humboldt-backend": d.backend, "x-humboldt-policy": arm}
            if raw is None:
                return StreamingResponse(relay(resp, call), status_code=resp.status_code,
                                         media_type="text/event-stream", headers=headers)
            await resp.aclose()
            kind = resp.headers.get("content-type", "application/json")
            try:
                data = json.loads(raw)
            except ValueError:
                data = None
            if resp.status_code >= 400 or not isinstance(data, dict):
                # the caller's request was refused, or the answer is not JSON: pass it on, measure nothing
                call.failed(server_fault=resp.status_code < 400)
            else:
                call.finished(None, reply_text(data), data.get("usage"))
            return Response(raw, status_code=resp.status_code, media_type=kind, headers=headers)

        raise HTTPException(502, f"No server could answer: {why}.")


def reply_text(data: dict) -> str:
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


async def relay(resp: httpx.Response, call: Call):
    """Pass the stream through byte for byte while noting the first token, the text and the usage."""
    ttft, parts, usage, buf = None, [], None, b""
    try:
        async for chunk in resp.aiter_raw():
            if ttft is None:
                ttft = time.perf_counter() - call.t_in
                call.first_token()
            yield chunk
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                try:
                    ev = json.loads(line[5:])
                except ValueError:
                    continue
                usage = ev.get("usage") or usage
                for ch in ev.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        parts.append(piece)
        if ttft is None:
            call.failed()                                # the server closed without sending anything
        else:
            call.finished(ttft, "".join(parts), usage)
    except httpx.HTTPError:
        call.failed()                                    # the server dropped the connection part-way
        raise
    finally:
        call.failed(server_fault=False)                  # the caller left early; does nothing if already settled
        await resp.aclose()


def record_shadow(router: Router, req: RouteRequest, control: str) -> None:
    """Shadow mode: what Humboldt would have chosen, priced on the same estimator. Touches no traffic."""
    try:
        h, view = router.policies[router.cfg.policy], router.view
        chosen = h.choose(req, view)
        now, then = view.by_name[control], view.by_name[chosen.backend]
        near = min(view.rtt_s(req.client_region, b.site) for b in view.backends)
        router.shadow.add(control, chosen.backend, h.estimate(req, now, view)[0], h.estimate(req, then, view)[0],
                          view.rtt_s(req.client_region, then.site) > near + 1e-9)
    except (ValueError, ZeroDivisionError, KeyError, AttributeError):
        pass
