"""notification-service: consumes events (transfer.completed, user.login) from RabbitMQ and records
notifications. Own store: SQLite file DB (volume). The transfer API never waits for this service;
if it is down, messages wait in the durable queue and are processed when it comes back."""
import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, Query
from sqlalchemy import DateTime, Integer, String, Text, create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .common import (EVENTS_EXCHANGE, CurrentUser, correlation_id_var, get_current_user, init_db_with_retry,
                     install_common, log_event, setup_logging)

logger = setup_logging()
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///./notifications.db"), connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
QUEUE = "notification-service.events"
state = {"consumer_connected": False}


class Base(DeclarativeBase):
    pass


class Notification(Base):
    __tablename__ = "notifications"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dedupe_key: Mapped[str] = mapped_column(String(150), unique=True)  # event_id + recipient -> at-most-once record
    user_id: Mapped[int] = mapped_column(Integer, index=True)
    event_type: Mapped[str] = mapped_column(String(50))
    channel: Mapped[str] = mapped_column(String(20), default="IN_APP")
    message: Mapped[str] = mapped_column(String(500))
    payload_json: Mapped[str] = mapped_column(Text)
    correlation_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def get_db():
    with SessionLocal() as db:
        yield db


def build_notifications(event: dict) -> list[tuple[int, str]]:
    et = event.get("event_type")
    if et == "transfer.completed":
        amt = f"INR {event['amount']:,.2f}"
        return [
            (event["from_user_id"], f"You sent {amt} from account ...{event['from_account_last4']} to account ...{event['to_account_last4']}."),
            (event["to_user_id"], f"You received {amt} in account ...{event['to_account_last4']} from account ...{event['from_account_last4']}."),
        ]
    if et == "user.login":
        return [(event["user_id"], "New login to your account. If this was not you, contact the bank immediately.")]
    return []


def handle_event(event: dict) -> int:
    created = 0
    with SessionLocal() as db:
        for user_id, message in build_notifications(event):
            db.add(Notification(dedupe_key=f"{event['event_id']}:{user_id}", user_id=user_id, event_type=event["event_type"],
                                message=message, payload_json=json.dumps(event), correlation_id=event.get("correlation_id")))
            try:
                db.commit()
                created += 1
            except IntegrityError:  # duplicate delivery - already recorded
                db.rollback()
    return created


def _consume_forever():
    import pika

    url = os.getenv("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672/")
    while True:
        try:
            conn = pika.BlockingConnection(pika.URLParameters(url))
            ch = conn.channel()
            ch.exchange_declare(exchange=EVENTS_EXCHANGE, exchange_type="topic", durable=True)
            ch.queue_declare(queue=QUEUE, durable=True)
            for key in ("transfer.completed", "user.login"):
                ch.queue_bind(queue=QUEUE, exchange=EVENTS_EXCHANGE, routing_key=key)
            ch.basic_qos(prefetch_count=10)

            def on_message(channel, method, properties, body):
                try:
                    event = json.loads(body)
                    correlation_id_var.set(event.get("correlation_id", "-"))
                    n = handle_event(event)
                    log_event(logger, "event_consumed", event_type=event.get("event_type"), event_id=event.get("event_id"), notifications=n)
                    channel.basic_ack(method.delivery_tag)
                except Exception:
                    logger.exception("event_processing_failed")
                    channel.basic_nack(method.delivery_tag, requeue=False)

            ch.basic_consume(queue=QUEUE, on_message_callback=on_message)
            state["consumer_connected"] = True
            log_event(logger, "consumer_started", queue=QUEUE)
            ch.start_consuming()
        except Exception as exc:
            state["consumer_connected"] = False
            log_event(logger, "consumer_reconnecting", error=str(exc)[:200])
            time.sleep(5)


app = FastAPI(title="notification-service", version="1.0.0")
install_common(app, logger)


@app.on_event("startup")
def startup():
    init_db_with_retry(engine, Base.metadata, logger)
    if os.getenv("DISABLE_CONSUMER", "false").lower() != "true":
        threading.Thread(target=_consume_forever, daemon=True).start()


@app.get("/health")
def health():
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        db = "ok"
    except Exception:
        db = "down"
    return {"status": "ok" if db == "ok" else "degraded", "service": "notification-service",
            "checks": {"db": db, "consumer_connected": state["consumer_connected"]}}


@app.get("/notifications")
def list_notifications(all: bool = Query(default=False), limit: int = Query(default=50, ge=1, le=200),
                       user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)):
    q = select(Notification).order_by(Notification.id.desc()).limit(limit)
    if not (all and user.is_admin):
        q = q.where(Notification.user_id == user.user_id)
    return [{"id": n.id, "user_id": n.user_id, "event_type": n.event_type, "channel": n.channel, "message": n.message,
             "correlation_id": n.correlation_id, "created_at": n.created_at} for n in db.scalars(q)]
