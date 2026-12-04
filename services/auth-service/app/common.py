"""
Small shared utilities: JSON logging with correlation IDs, structured errors,
JWT verification, internal-call protection and a REST helper with timeouts.

Each service ships its OWN copy of this file (copied at build time by
scripts/sync_common.py) so that services stay independently deployable and
there is no shared runtime library. Source of truth: services/_common/common.py
"""
from __future__ import annotations

import contextvars
import hmac
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
import jwt
from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware

SERVICE_NAME = os.getenv("SERVICE_NAME", "service")
JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = "HS256"
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY", "")
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT_SECONDS", "5"))

correlation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("correlation_id", default="-")


def get_correlation_id() -> str:
    return correlation_id_var.get()


# --------------------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "service": SERVICE_NAME,
            "correlation_id": get_correlation_id(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_data", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging() -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO"))
    for noisy in ("uvicorn.access", "httpx", "httpcore", "pika", "azure", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger(SERVICE_NAME)


def log_event(logger: logging.Logger, message: str, level: int = logging.INFO, **data: Any) -> None:
    logger.log(level, message, extra={"extra_data": data})


# --------------------------------------------------------------------------- errors
class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


def error_body(status: int, code: str, message: str, details: Any = None) -> dict:
    return {
        "error": {
            "status": status,
            "code": code,
            "message": message,
            "details": details,
            "correlation_id": get_correlation_id(),
            "service": SERVICE_NAME,
        }
    }


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Reads X-Correlation-ID (or creates one), logs every request with it, echoes it back."""

    def __init__(self, app, logger: logging.Logger):
        super().__init__(app)
        self.logger = logger

    async def dispatch(self, request: Request, call_next):
        cid = request.headers.get("X-Correlation-ID") or str(uuid.uuid4())
        token = correlation_id_var.set(cid)
        start = time.perf_counter()
        try:
            try:
                response = await call_next(request)
            except Exception:  # unhandled -> structured 500
                self.logger.exception("unhandled_error")
                response = JSONResponse(status_code=500, content=error_body(500, "internal_error", "Unexpected server error"))
            response.headers["X-Correlation-ID"] = cid
            if request.url.path != "/health":
                log_event(
                    self.logger,
                    "http_request",
                    method=request.method,
                    path=request.url.path,
                    status=response.status_code,
                    duration_ms=round((time.perf_counter() - start) * 1000, 1),
                )
            return response
        finally:
            correlation_id_var.reset(token)


def install_common(app: FastAPI, logger: logging.Logger) -> None:
    app.add_middleware(CorrelationIdMiddleware, logger=logger)

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content=error_body(exc.status, exc.code, exc.message, exc.details))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        code = {401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(status_code=exc.status_code, content=error_body(exc.status_code, code, str(exc.detail)))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()]
        return JSONResponse(status_code=422, content=error_body(422, "validation_error", "Request validation failed", details))


# --------------------------------------------------------------------------- auth
class CurrentUser(BaseModel):
    user_id: int
    email: str = ""
    role: str = "CUSTOMER"
    token: str = ""

    @property
    def is_admin(self) -> bool:
        return self.role == "ADMIN"


def decode_token(token: str) -> dict:
    if not JWT_SECRET:
        raise ApiError(500, "config_error", "JWT_SECRET is not configured")
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise ApiError(401, "token_expired", "Token has expired")
    except jwt.InvalidTokenError:
        raise ApiError(401, "invalid_token", "Token is invalid")


def get_current_user(authorization: Optional[str] = Header(default=None)) -> CurrentUser:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise ApiError(401, "unauthorized", "Missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    claims = decode_token(token)
    return CurrentUser(user_id=int(claims["sub"]), email=claims.get("email", ""), role=claims.get("role", "CUSTOMER"), token=token)


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.is_admin:
        raise ApiError(403, "forbidden", "ADMIN role required")
    return user


def require_internal(x_internal_key: Optional[str] = Header(default=None)) -> None:
    if not INTERNAL_API_KEY or not x_internal_key or not hmac.compare_digest(x_internal_key, INTERNAL_API_KEY):
        raise ApiError(403, "forbidden", "Internal endpoint")


# --------------------------------------------------------------------------- service-to-service REST
def _headers(token: Optional[str], internal: bool) -> dict:
    headers = {"X-Correlation-ID": get_correlation_id()}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if internal:
        headers["X-Internal-Key"] = INTERNAL_API_KEY
    return headers


async def call_service(method: str, url: str, *, token: Optional[str] = None, internal: bool = False,
                       json_body: Any = None, params: Optional[dict] = None, timeout: float = HTTP_TIMEOUT) -> httpx.Response:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            return await client.request(method, url, headers=_headers(token, internal), json=json_body, params=params)
    except httpx.TimeoutException:
        raise ApiError(504, "upstream_timeout", f"Timed out calling {url.split('/')[2]}")
    except httpx.HTTPError:
        raise ApiError(502, "upstream_unavailable", f"Could not reach {url.split('/')[2]}")


def call_service_sync(method: str, url: str, *, token: Optional[str] = None, internal: bool = False,
                      json_body: Any = None, params: Optional[dict] = None, timeout: float = HTTP_TIMEOUT) -> httpx.Response:
    try:
        with httpx.Client(timeout=timeout) as client:
            return client.request(method, url, headers=_headers(token, internal), json=json_body, params=params)
    except httpx.TimeoutException:
        raise ApiError(504, "upstream_timeout", f"Timed out calling {url.split('/')[2]}")
    except httpx.HTTPError:
        raise ApiError(502, "upstream_unavailable", f"Could not reach {url.split('/')[2]}")


def upstream_json(resp: httpx.Response) -> Any:
    """Return JSON body, or re-raise the upstream's structured error (4xx kept, 5xx -> 502)."""
    if resp.status_code < 400:
        return resp.json() if resp.content else None
    try:
        err = resp.json().get("error", {})
    except Exception:
        err = {}
    if resp.status_code >= 500:
        raise ApiError(502, "upstream_error", err.get("message", "Upstream service error"))
    raise ApiError(resp.status_code, err.get("code", "upstream_error"), err.get("message", "Upstream request failed"))


# --------------------------------------------------------------------------- DB + events
def init_db_with_retry(engine, metadata, logger: logging.Logger, attempts: int = 30) -> None:
    for i in range(1, attempts + 1):
        try:
            metadata.create_all(engine)
            return
        except Exception as exc:  # DB not ready yet
            log_event(logger, "db_not_ready", level=logging.WARNING, attempt=i, error=str(exc)[:200])
            time.sleep(2)
    raise RuntimeError("Database not reachable")


EVENTS_EXCHANGE = "bank.events"


def publish_event(routing_key: str, payload: dict, logger: logging.Logger) -> bool:
    """Publish a persistent event to RabbitMQ. Returns False (never raises) if the broker is down."""
    url = os.getenv("RABBITMQ_URL")
    if not url:
        return False
    try:
        import pika

        conn = pika.BlockingConnection(pika.URLParameters(url))
        try:
            ch = conn.channel()
            ch.exchange_declare(exchange=EVENTS_EXCHANGE, exchange_type="topic", durable=True)
            ch.basic_publish(
                exchange=EVENTS_EXCHANGE,
                routing_key=routing_key,
                body=json.dumps(payload, default=str).encode(),
                properties=pika.BasicProperties(
                    delivery_mode=2,
                    content_type="application/json",
                    headers={"correlation_id": payload.get("correlation_id", get_correlation_id())},
                ),
            )
        finally:
            conn.close()
        log_event(logger, "event_published", routing_key=routing_key, event_id=payload.get("event_id"))
        return True
    except Exception as exc:
        log_event(logger, "event_publish_failed", level=logging.WARNING, routing_key=routing_key, error=str(exc)[:200])
        return False
