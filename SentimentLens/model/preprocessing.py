"""
SentimentLens - Data Preprocessing Module
==========================================
Handles loading, cleaning, tokenizing, and splitting the product review dataset.
Supports both local CSV and HuggingFace datasets.
"""

import re
import logging
from typing import Tuple, Optional

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer
from torch.utils.data import Dataset, DataLoader
import torch

logger = logging.getLogger(__name__)


# ── Text Cleaning ────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean a single review text:
      - Lowercase
      - Remove HTML tags
      - Remove URLs
      - Remove special characters (keep alphanumeric + basic punctuation)
      - Collapse whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)                 # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)        # URLs
    text = re.sub(r"[^a-z0-9\s.,!?'-]", " ", text)       # Special chars
    text = re.sub(r"\s+", " ", text).strip()              # Whitespace
    return text


def assign_sentiment_label(rating: float) -> int:
    """
    Map a numeric rating (1-5) to a 3-class sentiment label.
      - 1-2 → Negative (0)
      - 3   → Neutral  (1)
      - 4-5 → Positive (2)
    """
    if rating <= 2:
        return 0  # Negative
    elif rating == 3:
        return 1  # Neutral
    else:
        return 2  # Positive


# ── Dataset Loading ──────────────────────────────────────────────────

def load_and_prepare_data(
    csv_path: Optional[str] = None,
    sample_size: Optional[int] = 50000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Load product reviews from a CSV file or generate synthetic data.

    Expected CSV columns: 'text' (or 'review_text') and 'rating' (or 'sentiment').
    Returns a DataFrame with columns ['text', 'label'].
    """
    if csv_path:
        logger.info(f"Loading data from {csv_path}")
        df = pd.read_csv(csv_path)

        # Normalize column names
        col_map = {}
        for col in df.columns:
            lower = col.lower()
            if "review" in lower or lower == "text":
                col_map[col] = "text"
            elif "rating" in lower or "score" in lower:
                col_map[col] = "rating"
            elif "sentiment" in lower or "label" in lower:
                col_map[col] = "label"
        df = df.rename(columns=col_map)

        # If we have ratings but no labels, map them
        if "rating" in df.columns and "label" not in df.columns:
            df["label"] = df["rating"].apply(assign_sentiment_label)

        # Ensure 'text' column exists
        if "text" not in df.columns:
            raise ValueError(
                "Dataset must contain a 'text', 'review_text', or similar column."
            )
    else:
        logger.info("No CSV path provided. Generating synthetic training data…")
        df = _generate_synthetic_data(sample_size, random_state)

    # Clean text
    df["text"] = df["text"].apply(clean_text)

    # Drop empty / NaN
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.len() > 5].reset_index(drop=True)

    # Sample if needed
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    logger.info(
        f"Dataset loaded: {len(df)} samples | "
        f"Label distribution: {df['label'].value_counts().to_dict()}"
    )
    return df[["text", "label"]]


def _generate_synthetic_data(n: int = 50000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic product-review dataset for demonstration/testing.
    In production, replace with a real dataset (e.g., Amazon Reviews).
    """
    rng = np.random.default_rng(seed)

    positive_templates = [
        "Absolutely love this product! Works perfectly and exceeded my expectations.",
        "Great quality and fast shipping. Very happy with my purchase.",
        "This is the best thing I've ever bought. Highly recommend!",
        "Excellent product, arrived on time and works as described.",
        "Amazing value for money. Would buy again without hesitation.",
        "Super pleased with this purchase. Five stars from me!",
        "Perfect fit and great quality. Very satisfied customer.",
        "Impressive quality and design. Really enjoying this product.",
        "Outstanding product! It does exactly what it says and more.",
        "Wonderful purchase, arrived quickly and in perfect condition.",
        "Very impressed with the build quality and performance.",
        "Love everything about this item. Fantastic purchase!",
        "Best product in its category. Couldn't be happier.",
        "Superb quality at an affordable price. Highly recommended!",
        "This product changed my life. Absolutely brilliant.",
    ]

    negative_templates = [
        "Terrible product, broke within a week. Complete waste of money.",
        "Very disappointed. Quality is much worse than advertised.",
        "Do not buy this. It stopped working after two days.",
        "Worst purchase I've made. The product is cheaply made.",
        "Awful quality, returned immediately. Wouldn't recommend to anyone.",
        "Extremely frustrated with this product. Total disappointment.",
        "Product arrived damaged and customer service was unhelpful.",
        "Completely useless. Doesn't work as described at all.",
        "Horrible experience. The product fell apart on first use.",
        "Save your money. This is overpriced garbage.",
        "Very poor quality. Not worth even half the price.",
        "Defective product with no option for replacement. Terrible.",
        "Misleading description. Nothing like what was shown.",
        "Cheap materials, poor construction. Falls apart easily.",
        "Regret buying this. Absolute waste of time and money.",
    ]

    neutral_templates = [
        "It's okay, nothing special. Gets the job done for the price.",
        "Average product. Not bad but not great either.",
        "Decent quality for the price. Works as expected, nothing more.",
        "It's fine. Does what it's supposed to do.",
        "Neither impressed nor disappointed. Just an average product.",
        "Mediocre at best. Expected something better for the price.",
        "Works okay so far. Time will tell if it lasts.",
        "Acceptable quality. Wouldn't go out of my way to recommend.",
        "Nothing to complain about, but nothing to rave about either.",
        "Standard product, standard quality. Does its job.",
        "Meets basic expectations but doesn't stand out.",
        "Fair product for fair price. No complaints, no praise.",
        "It works, but the quality could be improved.",
        "Serviceable product. Not exciting but functional.",
        "Middle of the road product. Does what you'd expect.",
    ]

    modifiers = [
        "I bought this for my {item} and ",
        "After using it for {duration}, ",
        "Compared to similar products, ",
        "For the price I paid, ",
        "As a gift for {person}, ",
        "",
    ]

    items = ["kitchen", "office", "bedroom", "garage", "travel", "daily use"]
    durations = ["a week", "a month", "three months", "six months"]
    persons = ["my friend", "my spouse", "my parent", "my colleague"]

    texts, labels = [], []
    per_class = n // 3

    for label, templates in [(2, positive_templates), (0, negative_templates), (1, neutral_templates)]:
        for i in range(per_class):
            template = templates[i % len(templates)]
            modifier = modifiers[rng.integers(0, len(modifiers))]
            modifier = modifier.replace("{item}", items[rng.integers(0, len(items))])
            modifier = modifier.replace("{duration}", durations[rng.integers(0, len(durations))])
            modifier = modifier.replace("{person}", persons[rng.integers(0, len(persons))])
            texts.append(modifier + template)
            labels.append(label)

    # Fill remaining to reach exactly n
    remaining = n - len(texts)
    for _ in range(remaining):
        label = rng.integers(0, 3)
        if label == 2:
            t = positive_templates[rng.integers(0, len(positive_templates))]
        elif label == 0:
            t = negative_templates[rng.integers(0, len(negative_templates))]
        else:
            t = neutral_templates[rng.integers(0, len(neutral_templates))]
        texts.append(t)
        labels.append(label)

    df = pd.DataFrame({"text": texts, "label": labels})
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ── PyTorch Dataset ──────────────────────────────────────────────────

class ReviewDataset(Dataset):
    """
    Custom PyTorch Dataset for tokenized product reviews.
    """

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: BertTokenizer,
        max_length: int = 128,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer.encode_plus(
            self.texts[idx],
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ── Splits & DataLoaders ────────────────────────────────────────────

def create_data_splits(
    df: pd.DataFrame,
    tokenizer: BertTokenizer,
    max_length: int = 128,
    batch_size: int = 32,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Split the dataset into train/val/test and return DataLoaders.
    """
    texts = df["text"].tolist()
    labels = df["label"].tolist()

    # First split: train+val / test
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=test_size,
        stratify=labels, random_state=random_state,
    )

    # Second split: train / val
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val,
        stratify=y_temp, random_state=random_state,
    )

    logger.info(
        f"Split sizes → Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
    )

    train_dataset = ReviewDataset(X_train, y_train, tokenizer, max_length)
    val_dataset = ReviewDataset(X_val, y_val, tokenizer, max_length)
    test_dataset = ReviewDataset(X_test, y_test, tokenizer, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
