"""api-gateway: single entry point. Routing, JWT validation (via auth-service), rate limiting,
correlation IDs. No data store."""
import hashlib
import os
import re
import threading
import time
from collections import defaultdict, deque

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .common import (ApiError, error_body, get_correlation_id, install_common, log_event, setup_logging)

logger = setup_logging()
app = FastAPI(title="api-gateway", version="1.0.0")
install_common(app, logger)

SERVICES = {
    "auth": os.getenv("AUTH_SERVICE_URL", "http://auth-service:8000"),
    "customer": os.getenv("CUSTOMER_SERVICE_URL", "http://customer-service:8000"),
    "account": os.getenv("ACCOUNT_SERVICE_URL", "http://account-service:8000"),
    "transaction": os.getenv("TRANSACTION_SERVICE_URL", "http://transaction-service:8000"),
    "notification": os.getenv("NOTIFICATION_SERVICE_URL", "http://notification-service:8000"),
    "document": os.getenv("DOCUMENT_SERVICE_URL", "http://document-service:8000"),
    "ai": os.getenv("AI_SERVICE_URL", "http://ai-assistant-service:8000"),
}
# Order matters: the statement endpoint lives in transaction-service although it starts with /accounts.
ROUTES = [
    (re.compile(r"^/accounts/[^/]+/statement/?$"), "transaction"),
    (re.compile(r"^/auth(/|$)"), "auth"),
    (re.compile(r"^/customers(/|$)"), "customer"),
    (re.compile(r"^/accounts(/|$)"), "account"),
    (re.compile(r"^/transactions(/|$)"), "transaction"),
    (re.compile(r"^/notifications(/|$)"), "notification"),
    (re.compile(r"^/documents(/|$)"), "document"),
    (re.compile(r"^/ai(/|$)"), "ai"),
]
PUBLIC = {("POST", "/auth/register"), ("POST", "/auth/login")}
RATE_LIMIT = int(os.getenv("GATEWAY_RATE_LIMIT_PER_MINUTE", "120"))
TOKEN_CACHE_SECONDS = 30
HOP_HEADERS = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "x-internal-key"}
PASS_BACK = {"content-type", "content-disposition", "x-correlation-id", "retry-after"}

_hits: dict[str, deque] = defaultdict(deque)
_token_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


def _rate_limited(key: str) -> bool:
    now = time.time()
    with _lock:
        q = _hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return True
        q.append(now)
        return False


async def _validate_token(auth_header: str) -> dict:
    key = hashlib.sha256(auth_header.encode()).hexdigest()
    cached = _token_cache.get(key)
    if cached and cached[0] > time.time():
        return cached[1]
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(f"{SERVICES['auth']}/auth/validate",
                                 headers={"Authorization": auth_header, "X-Correlation-ID": get_correlation_id()})
    except httpx.HTTPError:
        raise ApiError(503, "auth_unavailable", "Authentication service unavailable")
    if r.status_code != 200:
        raise ApiError(401, "unauthorized", "Invalid or expired token")
    claims = r.json()
    _token_cache[key] = (time.time() + TOKEN_CACHE_SECONDS, claims)
    return claims


@app.get("/health")
async def health():
    results = {}
    async with httpx.AsyncClient(timeout=2) as client:
        for name, base in SERVICES.items():
            try:
                r = await client.get(f"{base}/health")
                results[name] = r.json().get("status", "unknown") if r.status_code == 200 else f"http_{r.status_code}"
            except httpx.HTTPError:
                results[name] = "down"
    overall = "ok" if all(v == "ok" for v in results.values()) else "degraded"
    return {"status": "ok", "service": "api-gateway", "downstream_overall": overall, "services": results}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy(path: str, request: Request):
    full_path = "/" + path
    if full_path.startswith("/internal") or "/internal/" in full_path:
        raise ApiError(404, "not_found", "Not found")
    target = next((svc for rx, svc in ROUTES if rx.match(full_path)), None)
    if not target:
        raise ApiError(404, "not_found", f"No route for {full_path}")

    client_key = request.client.host if request.client else "anon"
    if (request.method, full_path.rstrip("/")) not in PUBLIC:
        auth = request.headers.get("authorization")
        if not auth or not auth.lower().startswith("bearer "):
            raise ApiError(401, "unauthorized", "Missing bearer token")
        claims = await _validate_token(auth)
        client_key = f"user:{claims.get('user_id')}"

    if _rate_limited(client_key):
        return JSONResponse(status_code=429, headers={"Retry-After": "60"},
                            content=error_body(429, "rate_limited", "Too many requests, slow down"))

    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    headers["X-Correlation-ID"] = get_correlation_id()
    timeout = 120 if target == "ai" else 15
    url = f"{SERVICES[target]}{full_path}"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            upstream = await client.request(request.method, url, params=request.query_params,
                                            content=await request.body(), headers=headers)
    except httpx.TimeoutException:
        raise ApiError(504, "upstream_timeout", f"{target}-service timed out")
    except httpx.HTTPError:
        raise ApiError(502, "upstream_unavailable", f"{target}-service unavailable")

    log_event(logger, "routed", target=target, path=full_path, status=upstream.status_code)
    out_headers = {k: v for k, v in upstream.headers.items() if k.lower() in PASS_BACK}
    return Response(content=upstream.content, status_code=upstream.status_code, headers=out_headers)
