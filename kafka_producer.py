# kafka_producer.py
#
# Wraps a Kafka producer for fire-and-forget event publishing. This is
# how we decouple slow/non-critical work (audit logging, flagging
# answers that failed validation for later re-check) from the main
# request/response path - the user gets their answer immediately,
# and these events get processed independently by consumer.py.

import json
import logging
from datetime import datetime, timezone

from confluent_kafka import Producer

from config import settings

logger = logging.getLogger(__name__)


class EventPublisher:
    def __init__(self):
        try:
            self.producer = Producer({
                "bootstrap.servers": settings.kafka_bootstrap_servers,
                # If the broker is unreachable, fail fast instead of
                # blocking - we never want a Kafka outage to slow down
                # or break the actual user-facing API.
                "socket.timeout.ms": 3000,
                "message.timeout.ms": 5000,
            })
            logger.info("Kafka producer initialized (%s)", settings.kafka_bootstrap_servers)
        except Exception:
            logger.exception("Could not initialize Kafka producer - events will be dropped")
            self.producer = None

    @staticmethod
    def _delivery_callback(err, msg):
        if err is not None:
            logger.error("Kafka delivery failed: %s", err)
        else:
            logger.info(
                "Kafka event delivered to %s [partition %s]", msg.topic(), msg.partition()
            )

    def publish(self, topic: str, event: dict) -> None:
        if self.producer is None:
            return
        event_with_timestamp = {
            **event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self.producer.produce(
                topic=topic,
                value=json.dumps(event_with_timestamp).encode("utf-8"),
                callback=self._delivery_callback,
            )
            # poll(0) processes any pending delivery callbacks without
            # blocking - NOT the same as flush(), which would wait for
            # delivery confirmation and defeat the purpose of "fire and
            # forget" on the request path.
            self.producer.poll(0)
        except Exception:
            logger.exception("Failed to publish event to topic %s", topic)

    def publish_audit_log(self, query: str, answer: str, validated: bool, attempts: int) -> None:
        self.publish(
            settings.kafka_audit_topic,
            {
                "query": query,
                "answer": answer,
                "validated": validated,
                "attempts": attempts,
            },
        )

    def publish_validation_failed(self, query: str, answer: str, chunks_used: list[str]) -> None:
        self.publish(
            settings.kafka_validation_failed_topic,
            {
                "query": query,
                "draft_answer": answer,
                "chunks_used": chunks_used,
            },
        )


event_publisher = EventPublisher()