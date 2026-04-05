"""
SentimentLens - Database Initialization Script
================================================
Creates the PostgreSQL database and tables.

Usage:
    python -m database.init_db
"""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import db_settings
from database.models import init_db

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 50)
    logger.info("SentimentLens — Database Initialization")
    logger.info("=" * 50)
    logger.info(f"Host    : {db_settings.HOST}:{db_settings.PORT}")
    logger.info(f"Database: {db_settings.NAME}")
    logger.info(f"User    : {db_settings.USER}")

    try:
        engine = init_db()
        logger.info("✓ All tables created successfully!")
        logger.info(f"Connection URL: {db_settings.url}")
    except Exception as e:
        logger.error(f"✗ Failed to initialize database: {e}")
        logger.error(
            "Make sure PostgreSQL is running and the database exists.\n"
            "  Create it with: CREATE DATABASE sentimentlens;"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
