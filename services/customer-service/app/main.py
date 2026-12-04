"""customer-service: customer profile and KYC status. Own DB: customers."""
import os
from datetime import date, datetime, timezone
from typing import Literal, Optional

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field
from sqlalchemy import Date, DateTime, Integer, String, create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .common import (ApiError, CurrentUser, get_current_user, init_db_with_retry, install_common, log_event,
                     require_admin, require_internal, setup_logging)

logger = setup_logging()
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///./customers.db"), pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, unique=True, index=True)  # id from auth-service (no FK across services)
    full_name: Mapped[str] = mapped_column(String(200))
    phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    address: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    date_of_birth: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    kyc_status: Mapped[str] = mapped_column(String(20), default="PENDING")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def get_db():
    with SessionLocal() as db:
        yield db


app = FastAPI(title="customer-service", version="1.0.0")
install_common(app, logger)


class CustomerIn(BaseModel):
    full_name: str = Field(min_length=2, max_length=200)
    phone: Optional[str] = Field(default=None, max_length=20)
    address: Optional[str] = Field(default=None, max_length=500)
    date_of_birth: Optional[date] = None


class KycIn(BaseModel):
    status: Literal["PENDING", "VERIFIED", "REJECTED"]


def _out(c: Customer) -> dict:
    return {"customer_id": c.id, "user_id": c.user_id, "full_name": c.full_name, "phone": c.phone,
            "address": c.address, "date_of_birth": c.date_of_birth, "kyc_status": c.kyc_status,
            "created_at": c.created_at}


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
    return {"status": "ok" if db == "ok" else "degraded", "service": "customer-service", "checks": {"db": db}}


@app.post("/customers", status_code=201)
def create_profile(body: CustomerIn, user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    c = Customer(user_id=user.user_id, **body.model_dump())
    db.add(c)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ApiError(409, "profile_exists", "Customer profile already exists")
    log_event(logger, "customer_created", user_id=user.user_id)
    return _out(c)


@app.get("/customers/me")
def get_me(user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    c = db.scalar(select(Customer).where(Customer.user_id == user.user_id))
    if not c:
        raise ApiError(404, "profile_not_found", "Create your profile first (POST /customers)")
    return _out(c)


@app.put("/customers/me")
def update_me(body: CustomerIn, user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    c = db.scalar(select(Customer).where(Customer.user_id == user.user_id))
    if not c:
        raise ApiError(404, "profile_not_found", "Create your profile first")
    for k, v in body.model_dump().items():
        setattr(c, k, v)
    db.commit()
    return _out(c)


@app.get("/customers")
def list_customers(_: CurrentUser = Depends(require_admin), db: Session = Depends(get_db)):
    return [_out(c) for c in db.scalars(select(Customer).order_by(Customer.id))]


@app.patch("/customers/{user_id}/kyc")
def set_kyc(user_id: int, body: KycIn, admin: CurrentUser = Depends(require_admin), db: Session = Depends(get_db)):
    c = db.scalar(select(Customer).where(Customer.user_id == user_id))
    if not c:
        raise ApiError(404, "profile_not_found", "Customer not found")
    c.kyc_status = body.status
    db.commit()
    log_event(logger, "kyc_updated", user_id=user_id, status=body.status, by=admin.user_id)
    return _out(c)


@app.get("/internal/customers/{user_id}", dependencies=[Depends(require_internal)])
def internal_get(user_id: int, db: Session = Depends(get_db)):
    c = db.scalar(select(Customer).where(Customer.user_id == user_id))
    if not c:
        raise ApiError(404, "profile_not_found", "Customer profile not found")
    return {"user_id": c.user_id, "full_name": c.full_name, "kyc_status": c.kyc_status}
