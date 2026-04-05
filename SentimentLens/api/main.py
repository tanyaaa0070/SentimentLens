"""
SentimentLens - FastAPI Application
=====================================
REST API for real-time product review sentiment analysis.

Endpoints:
  POST /predict         — Analyze a single review
  POST /batch_predict   — Analyze multiple reviews
  GET  /health          — Health check
  GET  /stats           — Analytics & statistics
  GET  /recent          — Recent predictions
"""

import sys
import time
import logging
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import api_settings, db_settings
from api.schemas import (
    ReviewRequest,
    BatchReviewRequest,
    PredictionResponse,
    BatchPredictionResponse,
    HealthResponse,
    StatsResponse,
    ReviewRecord,
)
from model.predict import SentimentPredictor

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("SentimentLens.API")

# ── Global State ─────────────────────────────────────────────────────
predictor: SentimentPredictor = None
db_available: bool = False


# ── Lifespan (startup/shutdown) ──────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model on startup, clean up on shutdown."""
    global predictor, db_available

    logger.info("=" * 60)
    logger.info("SentimentLens API — Starting up")
    logger.info("=" * 60)

    # Load ML model
    logger.info("Loading ML model…")
    predictor = SentimentPredictor()
    logger.info("ML model loaded ✓")

    # Check database
    try:
        from database.models import init_db
        init_db()
        db_available = True
        logger.info("Database connected ✓")
    except Exception as e:
        logger.warning(f"Database not available: {e}")
        logger.warning("API will run without persistence.")
        db_available = False

    logger.info("SentimentLens API is ready!")
    logger.info("=" * 60)

    yield  # app is running

    logger.info("SentimentLens API — Shutting down")


# ── FastAPI App ──────────────────────────────────────────────────────

app = FastAPI(
    title="SentimentLens API",
    description=(
        "Real-Time Product Review Sentiment Analyzer powered by BERT. "
        "Classifies reviews as Positive, Neutral, or Negative with confidence scores."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request timing middleware ────────────────────────────────────────

@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.4f}s"
    return response


# ── Endpoints ────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint.
    Returns system status and component availability.
    """
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        database_connected=db_available,
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_sentiment(request: ReviewRequest):
    """
    Analyze a single product review and return sentiment prediction.

    - **text**: The review text to analyze (3–5000 characters)

    Returns sentiment label, confidence score, and class probabilities.
    """
    try:
        start = time.perf_counter()
        result = predictor.predict(request.text)
        elapsed = time.perf_counter() - start
        logger.info(
            f"Prediction: '{request.text[:50]}…' → {result['sentiment']} "
            f"({result['confidence']:.2%}) [{elapsed:.3f}s]"
        )

        # Save to database if available
        if db_available:
            try:
                from database.crud import save_prediction
                save_prediction(
                    text=request.text,
                    sentiment=result["sentiment"],
                    confidence=result["confidence"],
                    source="single",
                )
            except Exception as e:
                logger.error(f"Failed to save to DB: {e}")

        return PredictionResponse(**result)

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["Prediction"])
async def batch_predict_sentiment(request: BatchReviewRequest):
    """
    Analyze multiple product reviews at once.

    - **reviews**: List of review texts (max 100 per request)

    Returns predictions for each review.
    """
    try:
        start = time.perf_counter()
        results = predictor.predict_batch(request.reviews)
        elapsed = time.perf_counter() - start
        logger.info(
            f"Batch prediction: {len(request.reviews)} reviews [{elapsed:.3f}s]"
        )

        # Save to database if available
        if db_available:
            try:
                from database.crud import save_batch_predictions
                save_batch_predictions(results, source="batch")
            except Exception as e:
                logger.error(f"Failed to save batch to DB: {e}")

        predictions = [PredictionResponse(**r) for r in results]
        return BatchPredictionResponse(
            predictions=predictions,
            total=len(predictions),
        )

    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/stats", response_model=StatsResponse, tags=["Analytics"])
async def get_stats(days: int = 30):
    """
    Get analytics and statistics from stored predictions.

    - **days**: Number of days to look back (default: 30)
    """
    if not db_available:
        raise HTTPException(
            status_code=503,
            detail="Database not available. Analytics require PostgreSQL.",
        )

    try:
        from database.crud import (
            get_total_predictions,
            get_sentiment_distribution,
            get_average_confidence,
            get_daily_trends,
        )

        return StatsResponse(
            total_predictions=get_total_predictions(),
            sentiment_distribution=get_sentiment_distribution(days=days),
            average_confidence=get_average_confidence(days=days),
            daily_trends=get_daily_trends(days=days),
        )
    except Exception as e:
        logger.error(f"Stats query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Stats query failed: {str(e)}")


@app.get("/recent", response_model=list[ReviewRecord], tags=["Analytics"])
async def get_recent(limit: int = 50):
    """
    Get the most recent predictions.

    - **limit**: Number of records to return (default: 50)
    """
    if not db_available:
        raise HTTPException(
            status_code=503,
            detail="Database not available.",
        )

    try:
        from database.crud import get_recent_predictions
        return get_recent_predictions(limit=limit)
    except Exception as e:
        logger.error(f"Recent predictions query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Error Handlers ───────────────────────────────────────────────────

@app.exception_handler(422)
async def validation_exception_handler(request: Request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Validation error — please check your request format.",
            "errors": str(exc),
        },
    )


# ── Run with Uvicorn ─────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=api_settings.HOST,
        port=api_settings.PORT,
        reload=True,
        log_level="info",
    )
