# consumer.py
#
# A standalone process, separate from main.py, that consumes the
# events main.py publishes. Run this in its own terminal window
# alongside `uvicorn main:app`. This is what "decoupling" actually
# looks like: the API server never waits for this process, and this
# process can be scaled, restarted, or crash independently without
# affecting user-facing requests.
#
# Usage:
#   python consumer.py

import json
import logging
import signal
import sys

from confluent_kafka import Consumer, KafkaError

from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

running = True


def handle_shutdown(signum, frame):
    global running
    logger.info("Shutdown signal received, finishing current poll and exiting...")
    running = False


signal.signal(signal.SIGINT, handle_shutdown)   # Ctrl+C
signal.signal(signal.SIGTERM, handle_shutdown)


def handle_audit_log(event: dict):
    # In a real system: write to a database, send to a log aggregator
    # (Loki/Elasticsearch), or feed an analytics pipeline. For now,
    # we just log it clearly so you can SEE the decoupling working.
    logger.info(
        "[AUDIT] query=%r validated=%s attempts=%s",
        event.get("query"),
        event.get("validated"),
        event.get("attempts"),
    )


def handle_validation_failed(event: dict):
    # In a real system: this is where the "Adversarial Twin" would
    # attempt a smarter re-check, or a human review queue would pick
    # it up. Here, we append it to a local file as a simple review
    # queue - genuinely useful for you to manually inspect which
    # answers your validator is flagging.
    logger.warning("[FLAGGED] query=%r needs review", event.get("query"))
    with open("flagged_for_review.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def main():
    consumer = Consumer({
        "bootstrap.servers": settings.kafka_bootstrap_servers,
        "group.id": "echidna-audit-consumer",
        # "earliest" = on first run, read every message that already
        # exists in the topic. After that, the consumer group's
        # committed offset takes over, so restarts resume where they
        # left off instead of reprocessing everything.
        "auto.offset.reset": "earliest",
    })

    topics = [settings.kafka_audit_topic, settings.kafka_validation_failed_topic]
    consumer.subscribe(topics)
    logger.info("Subscribed to topics: %s", topics)
    logger.info("Waiting for events... (Ctrl+C to stop)")

    try:
        while running:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                logger.error("Consumer error: %s", msg.error())
                continue

            event = json.loads(msg.value().decode("utf-8"))

            if msg.topic() == settings.kafka_audit_topic:
                handle_audit_log(event)
            elif msg.topic() == settings.kafka_validation_failed_topic:
                handle_validation_failed(event)

    finally:
        logger.info("Closing consumer...")
        consumer.close()


if __name__ == "__main__":
    main()