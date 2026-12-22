"""Sign-in for the console: one administrator, created with a one-time setup code."""
from __future__ import annotations

import asyncio
import hmac

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from ..auth import COOKIE, SESSION_TTL_S, check_password_rules
from .router import Router
from .web import body_of, console_only, guard


def register(app: FastAPI, router: Router) -> None:
    auth = app.state.auth

    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def set_cookie(resp, request: Request, token: str):
        secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        resp.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=secure, path="/", max_age=SESSION_TTL_S)

    @app.get("/humboldt/auth/status")
    async def auth_status(request: Request):
        user = auth.check_session(request.cookies.get(COOKIE))
        return {"configured": auth.configured, "signed_in": bool(user), "username": user}

    @app.post("/humboldt/auth/setup", dependencies=[Depends(console_only)])
    async def auth_setup(request: Request):
        if auth.configured:
            raise HTTPException(409, "The admin account already exists. Sign in instead.")
        ip = client_ip(request)
        if auth.wait_s(ip):
            raise HTTPException(429, f"Too many attempts. Try again in {int(auth.wait_s(ip)) + 1} seconds.")
        body = await body_of(request)
        if not hmac.compare_digest(str(body.get("setup_code", "")).strip().encode(), (auth.setup_code or "!").encode()):
            auth.record_failure(ip)
            raise HTTPException(403, "That setup code is wrong. It is printed in the gateway log when it starts.")
        username, password = str(body.get("username", "")).strip(), str(body.get("password", ""))
        err = check_password_rules(username, password)
        if err:
            raise HTTPException(400, err)
        auth.set_user(username, password)
        resp = JSONResponse({"ok": True, "username": username})
        set_cookie(resp, request, auth.new_session())
        return resp

    @app.post("/humboldt/auth/login", dependencies=[Depends(console_only)])
    async def auth_login(request: Request):
        ip = client_ip(request)
        if auth.wait_s(ip):
            raise HTTPException(429, f"Too many attempts. Try again in {int(auth.wait_s(ip)) + 1} seconds.")
        body = await body_of(request)
        ok = await asyncio.to_thread(auth.verify, str(body.get("username", "")).strip(), str(body.get("password", "")))
        if not ok:
            auth.record_failure(ip)
            raise HTTPException(401, "That username and password don't match.")
        auth.clear_failures(ip)
        resp = JSONResponse({"ok": True, "username": auth.user["username"]})
        set_cookie(resp, request, auth.new_session())
        return resp

    @app.post("/humboldt/auth/logout", dependencies=[Depends(console_only)])
    async def auth_logout(request: Request):
        auth.end_session(request.cookies.get(COOKIE))
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE, path="/")
        return resp

    @app.post("/humboldt/auth/password", dependencies=guard)
    async def auth_password(request: Request):
        body = await body_of(request)
        ok = await asyncio.to_thread(auth.verify, auth.user["username"], str(body.get("current", "")))
        if not ok:
            raise HTTPException(401, "Your current password is wrong.")
        new = str(body.get("new", ""))
        err = check_password_rules(auth.user["username"], new)
        if err:
            raise HTTPException(400, err)
        auth.set_user(auth.user["username"], new)
        auth.end_all_sessions()
        resp = JSONResponse({"ok": True})
        set_cookie(resp, request, auth.new_session())
        return resp
