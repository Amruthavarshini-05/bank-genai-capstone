"""account-service: open account, view balance, list accounts. Own DB: accounts.

Balances live ONLY here. Money movement is applied through one internal endpoint
(/internal/accounts/apply) that changes one or more balances inside a single DB
transaction and is idempotent on op_id - this is what makes transfers atomic and
safe to retry.
"""
import json
import os
import secrets
from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal, Optional

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field
from sqlalchemy import DateTime, Integer, Numeric, String, Text, create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .common import (ApiError, CurrentUser, call_service, get_current_user, init_db_with_retry, install_common,
                     log_event, require_internal, setup_logging, upstream_json)

logger = setup_logging()
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///./accounts.db"), pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
CUSTOMER_SERVICE_URL = os.getenv("CUSTOMER_SERVICE_URL", "http://customer-service:8000")
REQUIRE_KYC_VERIFIED = os.getenv("REQUIRE_KYC_VERIFIED", "false").lower() == "true"


class Base(DeclarativeBase):
    pass


class Account(Base):
    __tablename__ = "accounts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    account_number: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    customer_id: Mapped[int] = mapped_column(Integer, index=True)  # = auth user id
    account_type: Mapped[str] = mapped_column(String(10))
    balance: Mapped[Decimal] = mapped_column(Numeric(18, 2), default=Decimal("0.00"))
    currency: Mapped[str] = mapped_column(String(3), default="INR")
    status: Mapped[str] = mapped_column(String(10), default="ACTIVE")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class AppliedOperation(Base):
    """Idempotency record: an op_id is applied at most once."""
    __tablename__ = "applied_operations"
    op_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def get_db():
    with SessionLocal() as db:
        yield db


app = FastAPI(title="account-service", version="1.0.0")
install_common(app, logger)


class OpenAccountIn(BaseModel):
    account_type: Literal["SAVINGS", "CURRENT"]


class Entry(BaseModel):
    account_id: int
    delta: Decimal


class ApplyIn(BaseModel):
    op_id: str = Field(min_length=3, max_length=120)
    entries: list[Entry] = Field(min_length=1, max_length=2)


def _out(a: Account) -> dict:
    return {"account_id": a.id, "account_number": a.account_number, "customer_id": a.customer_id,
            "account_type": a.account_type, "balance": float(a.balance), "currency": a.currency,
            "status": a.status, "created_at": a.created_at}


def _owned(db: Session, account_id: int, user: CurrentUser) -> Account:
    a = db.get(Account, account_id)
    if not a:
        raise ApiError(404, "account_not_found", "Account not found")
    if a.customer_id != user.user_id and not user.is_admin:
        log_event(logger, "access_denied", account_id=account_id, user_id=user.user_id)
        raise ApiError(403, "forbidden", "You do not have access to this account")
    return a


@app.on_event("startup")
def startup():
    init_db_with_retry(engine, Base.metadata, logger)


@app.get("/health")
def health():
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        db = "ok"
    except Exception:
        db = "down"
    return {"status": "ok" if db == "ok" else "degraded", "service": "account-service", "checks": {"db": db}}


@app.post("/accounts", status_code=201)
async def open_account(body: OpenAccountIn, user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    # Synchronous REST call with timeout to customer-service (profile must exist)
    resp = await call_service("GET", f"{CUSTOMER_SERVICE_URL}/internal/customers/{user.user_id}", internal=True)
    if resp.status_code == 404:
        raise ApiError(400, "profile_required", "Create a customer profile before opening an account")
    profile = upstream_json(resp)
    if REQUIRE_KYC_VERIFIED and profile.get("kyc_status") != "VERIFIED":
        raise ApiError(400, "kyc_not_verified", "KYC must be VERIFIED before opening an account")
    for _ in range(5):
        acc = Account(account_number="KRB" + "".join(secrets.choice("0123456789") for _ in range(10)),
                      customer_id=user.user_id, account_type=body.account_type, balance=Decimal("0.00"))
        db.add(acc)
        try:
            db.commit()
            break
        except IntegrityError:
            db.rollback()
    else:
        raise ApiError(500, "account_number_collision", "Could not allocate account number")
    log_event(logger, "account_opened", account_id=acc.id, user_id=user.user_id, type=acc.account_type)
    return _out(acc)


@app.get("/accounts")
def list_accounts(user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Account).where(Account.customer_id == user.user_id).order_by(Account.id))
    return [_out(a) for a in rows]


@app.get("/accounts/{account_id}")
def get_account(account_id: int, user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    return _out(_owned(db, account_id, user))


# ----------------------------------------------------------------------- internal (blocked at gateway)
@app.get("/internal/accounts/{account_id}", dependencies=[Depends(require_internal)])
def internal_get(account_id: int, db: Session = Depends(get_db)):
    a = db.get(Account, account_id)
    if not a:
        raise ApiError(404, "account_not_found", "Account not found")
    return _out(a)


@app.get("/internal/accounts/by-number/{account_number}", dependencies=[Depends(require_internal)])
def internal_by_number(account_number: str, db: Session = Depends(get_db)):
    a = db.scalar(select(Account).where(Account.account_number == account_number))
    if not a:
        raise ApiError(404, "account_not_found", "Account not found")
    return _out(a)


@app.post("/internal/accounts/apply", dependencies=[Depends(require_internal)])
def apply_operation(body: ApplyIn, db: Session = Depends(get_db)):
    existing = db.get(AppliedOperation, body.op_id)
    if existing:
        result = json.loads(existing.result_json)
        result["replay"] = True
        log_event(logger, "operation_replayed", op_id=body.op_id)
        return result

    ids = sorted({e.account_id for e in body.entries})  # lock in id order to avoid deadlocks
    accounts = {a.id: a for a in db.scalars(select(Account).where(Account.id.in_(ids)).order_by(Account.id).with_for_update())}
    for e in body.entries:
        a = accounts.get(e.account_id)
        if not a:
            raise ApiError(404, "account_not_found", f"Account {e.account_id} not found")
        if a.status != "ACTIVE":
            raise ApiError(409, "account_inactive", f"Account {e.account_id} is not active")
        if a.balance + e.delta < 0:
            raise ApiError(422, "insufficient_funds",
                           f"Insufficient funds: available balance is {a.balance:.2f}, requested {abs(e.delta):.2f}")
    for e in body.entries:
        accounts[e.account_id].balance += e.delta
    result = {"op_id": body.op_id, "replay": False,
              "balances": [{"account_id": a.id, "customer_id": a.customer_id, "balance_after": float(a.balance)}
                           for a in (accounts[e.account_id] for e in body.entries)]}
    db.add(AppliedOperation(op_id=body.op_id, result_json=json.dumps(result)))
    try:
        db.commit()  # all balance changes + idempotency record commit together (atomic)
    except IntegrityError:  # concurrent duplicate op_id
        db.rollback()
        stored = json.loads(db.get(AppliedOperation, body.op_id).result_json)
        stored["replay"] = True
        return stored
    log_event(logger, "operation_applied", op_id=body.op_id, entries=len(body.entries))
    return result
