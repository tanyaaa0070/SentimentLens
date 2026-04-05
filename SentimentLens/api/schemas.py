"""
SentimentLens - Pydantic Schemas
=================================
Request/Response models for the FastAPI endpoints.
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ── Request Schemas ──────────────────────────────────────────────────

class ReviewRequest(BaseModel):
    """Single review prediction request."""
    text: str = Field(
        ...,
        min_length=3,
        max_length=5000,
        description="The product review text to analyze",
        json_schema_extra={"example": "This product is absolutely amazing! Best purchase I've ever made."}
    )


class BatchReviewRequest(BaseModel):
    """Batch review prediction request."""
    reviews: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of review texts to analyze (max 100 per request)",
    )


# ── Response Schemas ─────────────────────────────────────────────────

class SentimentProbabilities(BaseModel):
    """Probability distribution across sentiment classes."""
    Negative: float
    Neutral: float
    Positive: float


class PredictionResponse(BaseModel):
    """Response for a single prediction."""
    text: str
    sentiment: str
    confidence: float
    probabilities: SentimentProbabilities


class BatchPredictionResponse(BaseModel):
    """Response for a batch prediction."""
    predictions: list[PredictionResponse]
    total: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    database_connected: bool
    timestamp: str
    version: str = "1.0.0"


class ReviewRecord(BaseModel):
    """A stored review record from the database."""
    id: int
    text: str
    sentiment: str
    confidence: float
    source: str
    created_at: Optional[str] = None


class SentimentDistributionResponse(BaseModel):
    """Sentiment distribution statistics."""
    distribution: dict
    total: int


class DailyTrendResponse(BaseModel):
    """Daily sentiment trends."""
    trends: list[dict]
    days: int


class StatsResponse(BaseModel):
    """Overall analytics statistics."""
    total_predictions: int
    sentiment_distribution: dict
    average_confidence: dict
    daily_trends: list[dict]
