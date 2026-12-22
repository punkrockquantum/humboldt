"""Shared request handling: who may call what, and turning bad input into clear 400s."""
from __future__ import annotations

import hmac
import json
import math
import os

from fastapi import Depends, HTTPException, Request

from ..auth import COOKIE


async def body_of(request: Request) -> dict:
    """The JSON object in the request body."""
    raw = await request.body()
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        raise HTTPException(400, "The request body is not valid JSON.")
    if not isinstance(data, dict):
        raise HTTPException(400, "The request body must be a JSON object.")
    return data


def number(value, name: str, low: float, high: float = math.inf, whole: bool = False):
    """A number limited to [low, high], or a 400 naming the field."""
    try:
        v = float(value)
        if isinstance(value, bool) or not math.isfinite(v):
            raise ValueError
    except (TypeError, ValueError):
        raise HTTPException(400, f"{name} must be a number.")
    v = min(high, max(low, v))
    return int(v) if whole else v


def require_admin(request: Request) -> str:
    """Console session cookie, or the automation token header if one is configured."""
    cfg, auth = request.app.state.router.cfg, request.app.state.auth
    if cfg.admin_token_env:
        want, got = os.environ.get(cfg.admin_token_env), request.headers.get("x-humboldt-admin")
        if want and got and hmac.compare_digest(want.encode(), got.encode()):
            return "token"
    user = auth.check_session(request.cookies.get(COOKIE))
    if not user:
        raise HTTPException(401, "Sign in to continue." if auth.configured else "Create the admin account first.")
    if request.method not in ("GET", "HEAD"):
        console_only(request)
    return user


def console_only(request: Request) -> None:
    if request.headers.get("x-humboldt-console") != "1":
        raise HTTPException(403, "Console requests must come from the console.")   # stops forged cross-site posts


def require_client_key(request: Request) -> None:
    """Optional client authentication for /v1. Fails closed if the variable is named but empty."""
    cfg = request.app.state.router.cfg
    if not cfg.inference_keys_env:
        return
    keys = [k.strip() for k in os.environ.get(cfg.inference_keys_env, "").split(",") if k.strip()]
    if not keys:
        raise HTTPException(503, f"No client keys are set in {cfg.inference_keys_env}.")
    scheme, _, got = request.headers.get("authorization", "").partition(" ")
    got = got.strip().encode() if scheme.lower() == "bearer" else b""
    if not any([hmac.compare_digest(k.encode(), got) for k in keys]):
        raise HTTPException(401, "Missing or unknown API key.", headers={"www-authenticate": "Bearer"})


guard = [Depends(require_admin)]
client_guard = [Depends(require_client_key)]
