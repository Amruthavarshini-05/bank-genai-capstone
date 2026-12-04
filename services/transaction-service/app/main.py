"""transaction-service: deposit, withdraw, transfer, statement. Own DB: transactions.

Idempotency: every money movement has a request_id. The same request_id is never applied
twice - checked here (transaction_requests) AND in account-service (applied_operations),
so even a crash between the two steps cannot double-debit.
Events: transfer.completed is written to an outbox table in the same DB transaction and
published to RabbitMQ by a background thread, so the API never waits for notifications.
"""
import json
import os
import threading
import time
import uuid
from datetime import date, datetime, time as dtime, timedelta, timezone
from decimal import Decimal
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Query
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import Boolean, DateTime, Integer, Numeric, String, Text, create_engine, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .common import (ApiError, CurrentUser, call_service, get_correlation_id, get_current_user, init_db_with_retry,
                     install_common, log_event, publish_event, setup_logging, upstream_json)

logger = setup_logging()
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///./transactions.db"), pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
ACCOUNT_SERVICE_URL = os.getenv("ACCOUNT_SERVICE_URL", "http://account-service:8000")


class Base(DeclarativeBase):
    pass


def _now():
    return datetime.now(timezone.utc)


class TxnRequest(Base):
    __tablename__ = "transaction_requests"
    request_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, index=True)
    txn_type: Mapped[str] = mapped_column(String(20))
    amount: Mapped[Decimal] = mapped_column(Numeric(18, 2))
    status: Mapped[str] = mapped_column(String(20))
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class LedgerEntry(Base):
    __tablename__ = "ledger_entries"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    account_id: Mapped[int] = mapped_column(Integer, index=True)
    request_id: Mapped[str] = mapped_column(String(100), index=True)
    entry_type: Mapped[str] = mapped_column(String(20))  # DEPOSIT | WITHDRAWAL | TRANSFER_OUT | TRANSFER_IN
    amount: Mapped[Decimal] = mapped_column(Numeric(18, 2))  # signed
    balance_after: Mapped[Decimal] = mapped_column(Numeric(18, 2))
    counterparty_account_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    description: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class OutboxEvent(Base):
    __tablename__ = "outbox_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    routing_key: Mapped[str] = mapped_column(String(100))
    payload_json: Mapped[str] = mapped_column(Text)
    published: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


def get_db():
    with SessionLocal() as db:
        yield db


app = FastAPI(title="transaction-service", version="1.0.0")
install_common(app, logger)

def Amount():
    return Field(gt=0, le=Decimal("10000000"), max_digits=12, decimal_places=2)


class CashIn(BaseModel):
    account_id: int
    amount: Decimal = Amount()
    request_id: Optional[str] = Field(default=None, min_length=8, max_length=100)
    description: Optional[str] = Field(default=None, max_length=200)


class TransferIn(BaseModel):
    from_account_id: int
    to_account_id: Optional[int] = None
    to_account_number: Optional[str] = None
    amount: Decimal = Amount()
    request_id: str = Field(min_length=8, max_length=100, description="Client-generated idempotency key")
    description: Optional[str] = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _target(self):
        if not self.to_account_id and not self.to_account_number:
            raise ValueError("to_account_id or to_account_number is required")
        return self


# --------------------------------------------------------------------------- outbox publisher
def publish_pending() -> None:
    with SessionLocal() as db:
        pending = db.scalars(select(OutboxEvent).where(OutboxEvent.published.is_(False)).order_by(OutboxEvent.id).limit(50)).all()
        for ev in pending:
            ev.attempts += 1
            if publish_event(ev.routing_key, json.loads(ev.payload_json), logger):
                ev.published = True
            db.commit()


def _outbox_loop():
    while True:
        try:
            publish_pending()
        except Exception:
            logger.exception("outbox_loop_error")
        time.sleep(5)


@app.on_event("startup")
def startup():
    init_db_with_retry(engine, Base.metadata, logger)
    threading.Thread(target=_outbox_loop, daemon=True).start()


@app.get("/health")
def health():
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
            pending = c.execute(text("SELECT COUNT(*) FROM outbox_events WHERE published = false")).scalar()
        return {"status": "ok", "service": "transaction-service", "checks": {"db": "ok", "outbox_pending": pending}}
    except Exception:
        return {"status": "degraded", "service": "transaction-service", "checks": {"db": "down"}}


# --------------------------------------------------------------------------- helpers
async def _check_owned(account_id: int, user: CurrentUser) -> dict:
    """Ownership is decided by account-service using the caller's own token (403 if not theirs)."""
    return upstream_json(await call_service("GET", f"{ACCOUNT_SERVICE_URL}/accounts/{account_id}", token=user.token))


async def _apply(op_id: str, entries: list[dict]) -> dict:
    return upstream_json(await call_service("POST", f"{ACCOUNT_SERVICE_URL}/internal/accounts/apply", internal=True,
                                            json_body={"op_id": op_id, "entries": entries}))


def _existing(db: Session, request_id: str, user: CurrentUser) -> Optional[dict]:
    prior = db.get(TxnRequest, request_id)
    if not prior:
        return None
    if prior.user_id != user.user_id:
        raise ApiError(409, "request_id_conflict", "request_id already used")
    result = json.loads(prior.result_json)
    result["idempotent_replay"] = True
    log_event(logger, "idempotent_replay", request_id=request_id)
    return result


async def _cash(kind: str, body: CashIn, user: CurrentUser, db: Session) -> dict:
    request_id = body.request_id or str(uuid.uuid4())
    if (prior := _existing(db, request_id, user)) is not None:
        return prior
    await _check_owned(body.account_id, user)
    sign = Decimal(1) if kind == "DEPOSIT" else Decimal(-1)
    applied = await _apply(f"txn:{request_id}", [{"account_id": body.account_id, "delta": str(sign * body.amount)}])
    bal = applied["balances"][0]["balance_after"]
    result = {"request_id": request_id, "type": kind, "status": "COMPLETED", "account_id": body.account_id,
              "amount": float(body.amount), "balance_after": bal, "idempotent_replay": False}
    db.add(LedgerEntry(account_id=body.account_id, request_id=request_id, entry_type="DEPOSIT" if kind == "DEPOSIT" else "WITHDRAWAL",
                       amount=sign * body.amount, balance_after=Decimal(str(bal)), description=body.description))
    db.add(TxnRequest(request_id=request_id, user_id=user.user_id, txn_type=kind, amount=body.amount,
                      status="COMPLETED", result_json=json.dumps(result)))
    db.commit()
    log_event(logger, "cash_txn_completed", type=kind, account_id=body.account_id, request_id=request_id)
    return result


# --------------------------------------------------------------------------- endpoints
@app.post("/transactions/deposit", status_code=201)
async def deposit(body: CashIn, user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    return await _cash("DEPOSIT", body, user, db)


@app.post("/transactions/withdraw", status_code=201)
async def withdraw(body: CashIn, user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    return await _cash("WITHDRAWAL", body, user, db)


@app.post("/transactions/transfer", status_code=201)
async def transfer(body: TransferIn, background: BackgroundTasks, user: CurrentUser = Depends(get_current_user),
                   db: Session = Depends(get_db)):
    if (prior := _existing(db, body.request_id, user)) is not None:
        return prior
    source = await _check_owned(body.from_account_id, user)
    if body.to_account_id:
        dest = upstream_json(await call_service("GET", f"{ACCOUNT_SERVICE_URL}/internal/accounts/{body.to_account_id}", internal=True))
    else:
        dest = upstream_json(await call_service("GET", f"{ACCOUNT_SERVICE_URL}/internal/accounts/by-number/{body.to_account_number}", internal=True))
    if dest["account_id"] == source["account_id"]:
        raise ApiError(400, "same_account", "Cannot transfer to the same account")

    # One atomic, idempotent call: both balances change in a single DB transaction in account-service.
    applied = await _apply(f"txn:{body.request_id}", [
        {"account_id": source["account_id"], "delta": str(-body.amount)},
        {"account_id": dest["account_id"], "delta": str(body.amount)},
    ])
    from_bal, to_bal = applied["balances"][0]["balance_after"], applied["balances"][1]["balance_after"]
    result = {"request_id": body.request_id, "type": "TRANSFER", "status": "COMPLETED",
              "from_account_id": source["account_id"], "to_account_number": dest["account_number"],
              "amount": float(body.amount), "balance_after": from_bal, "idempotent_replay": False}
    event = {"event_id": str(uuid.uuid4()), "event_type": "transfer.completed", "request_id": body.request_id,
             "amount": float(body.amount), "currency": "INR",
             "from_account_id": source["account_id"], "from_user_id": source["customer_id"],
             "to_account_id": dest["account_id"], "to_user_id": dest["customer_id"],
             "from_account_last4": source["account_number"][-4:], "to_account_last4": dest["account_number"][-4:],
             "occurred_at": _now().isoformat(), "correlation_id": get_correlation_id()}
    db.add_all([
        LedgerEntry(account_id=source["account_id"], request_id=body.request_id, entry_type="TRANSFER_OUT",
                    amount=-body.amount, balance_after=Decimal(str(from_bal)), counterparty_account_id=dest["account_id"],
                    description=body.description or f"Transfer to ...{dest['account_number'][-4:]}"),
        LedgerEntry(account_id=dest["account_id"], request_id=body.request_id, entry_type="TRANSFER_IN",
                    amount=body.amount, balance_after=Decimal(str(to_bal)), counterparty_account_id=source["account_id"],
                    description=body.description or f"Transfer from ...{source['account_number'][-4:]}"),
        TxnRequest(request_id=body.request_id, user_id=user.user_id, txn_type="TRANSFER", amount=body.amount,
                   status="COMPLETED", result_json=json.dumps(result)),
        OutboxEvent(routing_key="transfer.completed", payload_json=json.dumps(event)),
    ])
    db.commit()
    background.add_task(publish_pending)  # runs after the response is sent - API does not wait
    log_event(logger, "transfer_completed", request_id=body.request_id, amount=float(body.amount))
    return result


@app.get("/accounts/{account_id}/statement")
async def statement(account_id: int, from_: Optional[date] = Query(default=None, alias="from"),
                    to: Optional[date] = Query(default=None), limit: int = Query(default=100, ge=1, le=500),
                    user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    account = await _check_owned(account_id, user)
    q = select(LedgerEntry).where(LedgerEntry.account_id == account_id)
    if from_:
        q = q.where(LedgerEntry.created_at >= datetime.combine(from_, dtime.min, tzinfo=timezone.utc))
    if to:
        q = q.where(LedgerEntry.created_at < datetime.combine(to + timedelta(days=1), dtime.min, tzinfo=timezone.utc))
    rows = db.scalars(q.order_by(LedgerEntry.created_at.desc(), LedgerEntry.id.desc()).limit(limit)).all()
    return {
        "account_id": account_id, "account_number": account["account_number"], "current_balance": account["balance"],
        "from": from_, "to": to, "count": len(rows),
        "transactions": [{"id": r.id, "date": r.created_at, "type": r.entry_type, "amount": float(r.amount),
                          "running_balance": float(r.balance_after), "description": r.description,
                          "request_id": r.request_id} for r in rows],
    }
