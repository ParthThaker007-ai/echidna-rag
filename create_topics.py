# create_topics.py
#
# Only needed if consumer.py keeps showing UNKNOWN_TOPIC_OR_PART even
# after sending a /query request - that means the broker has
# auto-topic-creation disabled, so we create the topics explicitly.
#
# Usage:
#   python create_topics.py

import logging
from confluent_kafka.admin import AdminClient, NewTopic

from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    admin = AdminClient({"bootstrap.servers": settings.kafka_bootstrap_servers})

    topics = [
        NewTopic(settings.kafka_audit_topic, num_partitions=1, replication_factor=1),
        NewTopic(settings.kafka_validation_failed_topic, num_partitions=1, replication_factor=1),
    ]

    futures = admin.create_topics(topics)

    for topic_name, future in futures.items():
        try:
            future.result()  # raises if creation failed
            logger.info("Created topic: %s", topic_name)
        except Exception as e:
            # already exists is fine, anything else is a real problem
            if "already exists" in str(e).lower():
                logger.info("Topic already exists: %s", topic_name)
            else:
                logger.error("Failed to create topic %s: %s", topic_name, e)


if __name__ == "__main__":
    main()