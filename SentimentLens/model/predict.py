"""
SentimentLens - Inference / Prediction Module
==============================================
Provides a SentimentPredictor class that loads the fine-tuned BERT model
and tokenizer for fast, low-latency sentiment prediction.

Falls back to the pre-trained HuggingFace sentiment pipeline when no
fine-tuned model is available yet.
"""

import os
import logging
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    pipeline,
)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import model_settings

logger = logging.getLogger(__name__)


class SentimentPredictor:
    """
    Wraps the fine-tuned BERT model for efficient inference.
    Falls back to a HuggingFace sentiment-analysis pipeline if
    no fine-tuned model exists at the configured path.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_path = model_path or model_settings.MODEL_PATH
        self.tokenizer_path = tokenizer_path or model_settings.TOKENIZER_PATH
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.label_map = model_settings.LABEL_MAP  # {0: "Negative", 1: "Neutral", 2: "Positive"}
        self.max_length = model_settings.MAX_SEQ_LENGTH

        self.model = None
        self.tokenizer = None
        self._fallback_pipeline = None

        self._load_model()

    # ── Model Loading ────────────────────────────────────────────────

    def _load_model(self):
        """Load fine-tuned model or fall back to HuggingFace pipeline."""
        if os.path.exists(self.model_path) and os.path.exists(self.tokenizer_path):
            logger.info(f"Loading fine-tuned model from {self.model_path}")
            self.tokenizer = BertTokenizer.from_pretrained(self.tokenizer_path)
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Fine-tuned model loaded successfully ✓")
        else:
            logger.warning(
                "Fine-tuned model not found. Using HuggingFace fallback pipeline. "
                "Run `python -m model.train_model` to train your own model."
            )
            self._fallback_pipeline = pipeline(
                "sentiment-analysis",
                model="nlptown/bert-base-multilingual-uncased-sentiment",
                device=0 if torch.cuda.is_available() else -1,
            )

    # ── Single Prediction ────────────────────────────────────────────

    def predict(self, text: str) -> dict:
        """
        Predict sentiment for a single review text.

        Returns:
            dict: {
                "text": str,
                "sentiment": "Positive" | "Neutral" | "Negative",
                "confidence": float (0-1),
                "probabilities": {"Negative": float, "Neutral": float, "Positive": float}
            }
        """
        if self.model is not None:
            return self._predict_finetuned(text)
        else:
            return self._predict_fallback(text)

    def _predict_finetuned(self, text: str) -> dict:
        """Inference with the fine-tuned model."""
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = F.softmax(outputs.logits, dim=1).cpu().numpy()[0]

        predicted_label = int(probs.argmax())
        confidence = float(probs[predicted_label])

        return {
            "text": text,
            "sentiment": self.label_map[predicted_label],
            "confidence": round(confidence, 4),
            "probabilities": {
                self.label_map[i]: round(float(probs[i]), 4)
                for i in range(len(probs))
            },
        }

    def _predict_fallback(self, text: str) -> dict:
        """
        Inference with the HuggingFace fallback pipeline.
        Maps the 1-5 star rating to 3-class sentiment.
        """
        result = self._fallback_pipeline(text[:512])[0]  # truncate for safety
        star_label = result["label"]  # e.g., "4 stars"
        score = result["score"]

        # Map star ratings to 3-class
        stars = int(star_label.split()[0])
        if stars <= 2:
            sentiment = "Negative"
        elif stars == 3:
            sentiment = "Neutral"
        else:
            sentiment = "Positive"

        return {
            "text": text,
            "sentiment": sentiment,
            "confidence": round(score, 4),
            "probabilities": {
                "Negative": round(score if sentiment == "Negative" else (1 - score) / 2, 4),
                "Neutral": round(score if sentiment == "Neutral" else (1 - score) / 2, 4),
                "Positive": round(score if sentiment == "Positive" else (1 - score) / 2, 4),
            },
        }

    # ── Batch Prediction ─────────────────────────────────────────────

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """
        Predict sentiment for a list of review texts.

        Returns:
            list[dict]: A list of prediction results.
        """
        if self.model is not None:
            return self._predict_batch_finetuned(texts)
        else:
            return [self._predict_fallback(t) for t in texts]

    def _predict_batch_finetuned(self, texts: list[str]) -> list[dict]:
        """Batched inference with the fine-tuned model."""
        encodings = self.tokenizer(
            texts,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].to(self.device)
        attention_mask = encodings["attention_mask"].to(self.device)

        results = []
        batch_size = model_settings.BATCH_SIZE

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_ids = input_ids[i : i + batch_size]
                batch_mask = attention_mask[i : i + batch_size]

                outputs = self.model(input_ids=batch_ids, attention_mask=batch_mask)
                probs = F.softmax(outputs.logits, dim=1).cpu().numpy()

                for j, prob in enumerate(probs):
                    pred_label = int(prob.argmax())
                    confidence = float(prob[pred_label])
                    results.append({
                        "text": texts[i + j],
                        "sentiment": self.label_map[pred_label],
                        "confidence": round(confidence, 4),
                        "probabilities": {
                            self.label_map[k]: round(float(prob[k]), 4)
                            for k in range(len(prob))
                        },
                    })

        return results


# ── Module-level singleton for quick access ──────────────────────────

_predictor: Optional[SentimentPredictor] = None


def get_predictor() -> SentimentPredictor:
    """Return a module-level singleton predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = SentimentPredictor()
    return _predictor
