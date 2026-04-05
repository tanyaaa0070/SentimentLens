"""
SentimentLens - Database CRUD Operations
=========================================
Provides functions for inserting and querying review predictions.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from database.models import Review, get_session_factory

logger = logging.getLogger(__name__)

# ── Session Helper ───────────────────────────────────────────────────

_SessionFactory = None


def _get_session() -> Session:
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = get_session_factory()
    return _SessionFactory()


# ── INSERT Operations ────────────────────────────────────────────────

def save_prediction(
    text: str,
    sentiment: str,
    confidence: float,
    source: str = "single",
) -> dict:
    """
    Save a single prediction to the database.
    Returns the saved record as a dict.
    """
    session = _get_session()
    try:
        review = Review(
            text=text,
            sentiment=sentiment,
            confidence=confidence,
            source=source,
        )
        session.add(review)
        session.commit()
        session.refresh(review)
        logger.info(f"Saved prediction #{review.id}: {sentiment} ({confidence:.2%})")
        return review.to_dict()
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to save prediction: {e}")
        raise
    finally:
        session.close()


def save_batch_predictions(predictions: list[dict], source: str = "batch") -> list[dict]:
    """
    Save multiple predictions in a single transaction.
    Each prediction dict should have: text, sentiment, confidence.
    """
    session = _get_session()
    saved = []
    try:
        for pred in predictions:
            review = Review(
                text=pred["text"],
                sentiment=pred["sentiment"],
                confidence=pred["confidence"],
                source=source,
            )
            session.add(review)
            saved.append(review)
        session.commit()
        for r in saved:
            session.refresh(r)
        logger.info(f"Saved {len(saved)} batch predictions")
        return [r.to_dict() for r in saved]
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to save batch predictions: {e}")
        raise
    finally:
        session.close()


# ── QUERY Operations ────────────────────────────────────────────────

def get_sentiment_distribution(days: Optional[int] = None) -> dict:
    """
    Return sentiment distribution counts.
    Optionally filter by last N days.
    """
    session = _get_session()
    try:
        query = session.query(
            Review.sentiment,
            func.count(Review.id).label("count"),
        )
        if days:
            cutoff = datetime.utcnow() - timedelta(days=days)
            query = query.filter(Review.created_at >= cutoff)
        results = query.group_by(Review.sentiment).all()
        return {row.sentiment: row.count for row in results}
    finally:
        session.close()


def get_daily_trends(days: int = 30) -> list[dict]:
    """
    Return daily sentiment counts for the last N days.
    Returns a list of {date, Positive, Neutral, Negative}.
    """
    session = _get_session()
    try:
        cutoff = datetime.utcnow() - timedelta(days=days)
        results = (
            session.query(
                func.date(Review.created_at).label("date"),
                Review.sentiment,
                func.count(Review.id).label("count"),
            )
            .filter(Review.created_at >= cutoff)
            .group_by(func.date(Review.created_at), Review.sentiment)
            .order_by(func.date(Review.created_at))
            .all()
        )

        # Pivot into a list of daily records
        daily = {}
        for row in results:
            d = str(row.date)
            if d not in daily:
                daily[d] = {"date": d, "Positive": 0, "Neutral": 0, "Negative": 0}
            daily[d][row.sentiment] = row.count

        return list(daily.values())
    finally:
        session.close()


def get_recent_predictions(limit: int = 50) -> list[dict]:
    """Return the most recent predictions, ordered by timestamp desc."""
    session = _get_session()
    try:
        reviews = (
            session.query(Review)
            .order_by(Review.created_at.desc())
            .limit(limit)
            .all()
        )
        return [r.to_dict() for r in reviews]
    finally:
        session.close()


def get_average_confidence(days: Optional[int] = None) -> dict:
    """
    Return average confidence per sentiment class.
    """
    session = _get_session()
    try:
        query = session.query(
            Review.sentiment,
            func.avg(Review.confidence).label("avg_confidence"),
            func.count(Review.id).label("count"),
        )
        if days:
            cutoff = datetime.utcnow() - timedelta(days=days)
            query = query.filter(Review.created_at >= cutoff)
        results = query.group_by(Review.sentiment).all()
        return {
            row.sentiment: {
                "avg_confidence": round(float(row.avg_confidence), 4),
                "count": row.count,
            }
            for row in results
        }
    finally:
        session.close()


def get_total_predictions() -> int:
    """Return total number of predictions stored."""
    session = _get_session()
    try:
        return session.query(func.count(Review.id)).scalar() or 0
    finally:
        session.close()
