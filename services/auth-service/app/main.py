"""auth-service: registration, login, JWT issue/validation, roles (CUSTOMER, ADMIN). Own DB: users."""
import os
import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import BackgroundTasks, Depends, FastAPI
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import DateTime, Integer, String, create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .common import (JWT_ALGORITHM, JWT_SECRET, ApiError, CurrentUser, get_correlation_id, get_current_user,
                     init_db_with_retry, install_common, log_event, publish_event, setup_logging)

logger = setup_logging()
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///./auth.db"), pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="CUSTOMER")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def get_db():
    with SessionLocal() as db:
        yield db


app = FastAPI(title="auth-service", version="1.0.0")
install_common(app, logger)


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


def _hash(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def _issue_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    claims = {"sub": str(user.id), "email": user.email, "role": user.role, "iat": now,
              "exp": now + timedelta(minutes=JWT_EXPIRE_MINUTES), "jti": str(uuid.uuid4())}
    return jwt.encode(claims, JWT_SECRET, algorithm=JWT_ALGORITHM)


@app.on_event("startup")
def startup():
    init_db_with_retry(engine, Base.metadata, logger)
    admin_email, admin_pw = os.getenv("ADMIN_EMAIL"), os.getenv("ADMIN_PASSWORD")
    if admin_email and admin_pw:
        with SessionLocal() as db:
            if not db.scalar(select(User).where(User.email == admin_email.lower())):
                db.add(User(email=admin_email.lower(), password_hash=_hash(admin_pw), role="ADMIN"))
                db.commit()
                log_event(logger, "admin_seeded", email=admin_email)


@app.get("/health")
def health():
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        db = "ok"
    except Exception:
        db = "down"
    return {"status": "ok" if db == "ok" else "degraded", "service": "auth-service", "checks": {"db": db}}


@app.post("/auth/register", status_code=201)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    user = User(email=body.email.lower(), password_hash=_hash(body.password), role="CUSTOMER")
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ApiError(409, "email_exists", "An account with this email already exists")
    log_event(logger, "user_registered", user_id=user.id)
    return {"user_id": user.id, "email": user.email, "role": user.role}


@app.post("/auth/login")
def login(body: LoginIn, background: BackgroundTasks, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if not user or not bcrypt.checkpw(body.password.encode(), user.password_hash.encode()):
        log_event(logger, "login_failed")
        raise ApiError(401, "invalid_credentials", "Invalid email or password")
    token = _issue_token(user)
    event = {"event_id": str(uuid.uuid4()), "event_type": "user.login", "user_id": user.id,
             "occurred_at": datetime.now(timezone.utc).isoformat(), "correlation_id": get_correlation_id()}
    background.add_task(publish_event, "user.login", event, logger)  # login never waits for the broker
    return {"access_token": token, "token_type": "bearer", "expires_in": JWT_EXPIRE_MINUTES * 60,
            "user_id": user.id, "role": user.role}


@app.get("/auth/validate")
def validate(user: CurrentUser = Depends(get_current_user)):
    return {"valid": True, "user_id": user.user_id, "email": user.email, "role": user.role}


@app.get("/auth/me")
def me(user: CurrentUser = Depends(get_current_user)):
    return {"user_id": user.user_id, "email": user.email, "role": user.role}
