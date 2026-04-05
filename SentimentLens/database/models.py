"""
SentimentLens - Database Models (SQLAlchemy ORM)
=================================================
Defines the schema for storing review predictions.
"""

from datetime import datetime

from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime, Index,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import db_settings

# ── SQLAlchemy Base ──────────────────────────────────────────────────
Base = declarative_base()


class Review(Base):
    """
    Stores every prediction made by the system.

    Schema:
        id          — auto-increment primary key
        text        — the review text submitted by the user
        sentiment   — predicted sentiment (Positive / Neutral / Negative)
        confidence  — model confidence score (0.0 – 1.0)
        source      — how the review was submitted (single / batch / csv)
        created_at  — UTC timestamp of the prediction
    """

    __tablename__ = "reviews"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    text       = Column(Text, nullable=False)
    sentiment  = Column(String(20), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    source     = Column(String(20), default="single")  # single, batch, csv
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    # Composite index for analytics queries
    __table_args__ = (
        Index("ix_reviews_sentiment_date", "sentiment", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<Review(id={self.id}, sentiment='{self.sentiment}', "
            f"confidence={self.confidence:.2f})>"
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "sentiment": self.sentiment,
            "confidence": self.confidence,
            "source": self.source,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# ── Engine & Session Factory ────────────────────────────────────────

def get_engine():
    """Create a SQLAlchemy engine from settings."""
    return create_engine(db_settings.url, echo=False, pool_pre_ping=True)


def get_session_factory():
    """Return a session factory bound to the engine."""
    engine = get_engine()
    return sessionmaker(bind=engine)


def init_db():
    """Create all tables if they don't exist."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    return engine
