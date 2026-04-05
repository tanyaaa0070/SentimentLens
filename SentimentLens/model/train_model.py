"""
SentimentLens - BERT Fine-Tuning Script
========================================
Fine-tunes bert-base-uncased for 3-class sentiment classification
on product reviews (Positive / Neutral / Negative).

Usage:
    python -m model.train_model                       # synthetic data
    python -m model.train_model --data_path data.csv  # custom CSV
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import classification_report, accuracy_score, f1_score

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import model_settings
from model.preprocessing import load_and_prepare_data, create_data_splits

# ── Logging Setup ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("training.log", mode="w"),
    ],
)
logger = logging.getLogger("SentimentLens.Train")


# ── Training Loop ────────────────────────────────────────────────────

def train_epoch(model, dataloader, optimizer, scheduler, device):
    """Run one training epoch, return average loss."""
    model.train()
    total_loss = 0
    progress = tqdm(dataloader, desc="Training", leave=False)

    for batch in progress:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """Evaluate the model, return loss, accuracy, f1, preds, true_labels."""
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            total_loss += outputs.loss.item()
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return avg_loss, accuracy, f1, all_preds, all_labels


# ── Main Training Pipeline ──────────────────────────────────────────

def train_model(
    data_path: str = None,
    sample_size: int = 50000,
    epochs: int = None,
    batch_size: int = None,
    learning_rate: float = None,
    max_seq_length: int = None,
    output_dir: str = None,
):
    """
    Full training pipeline:
      1. Load & preprocess data
      2. Tokenize with BERT tokenizer
      3. Fine-tune BERT
      4. Evaluate on test set
      5. Save model & tokenizer
    """
    # ── Resolve Parameters ───────────────────────────────────────────
    epochs = epochs or model_settings.EPOCHS
    batch_size = batch_size or model_settings.BATCH_SIZE
    learning_rate = learning_rate or model_settings.LEARNING_RATE
    max_seq_length = max_seq_length or model_settings.MAX_SEQ_LENGTH

    model_save_path = output_dir or model_settings.MODEL_PATH
    tokenizer_save_path = (
        output_dir.replace("saved_model", "saved_tokenizer")
        if output_dir
        else model_settings.TOKENIZER_PATH
    )

    # ── Device ───────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ── Step 1: Load Data ────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1: Loading and preprocessing data")
    logger.info("=" * 60)
    df = load_and_prepare_data(csv_path=data_path, sample_size=sample_size)

    # ── Step 2: Tokenize ─────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Tokenizing with BERT tokenizer")
    logger.info("=" * 60)
    tokenizer = BertTokenizer.from_pretrained(model_settings.MODEL_NAME)
    train_loader, val_loader, test_loader = create_data_splits(
        df, tokenizer, max_length=max_seq_length, batch_size=batch_size,
    )

    # ── Step 3: Initialize Model ────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3: Initializing BERT model for fine-tuning")
    logger.info("=" * 60)
    model = BertForSequenceClassification.from_pretrained(
        model_settings.MODEL_NAME,
        num_labels=model_settings.NUM_LABELS,
    )
    model.to(device)

    # ── Optimizer & Scheduler ────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=model_settings.WEIGHT_DECAY,
    )
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=model_settings.WARMUP_STEPS,
        num_training_steps=total_steps,
    )

    # ── Step 4: Training ─────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info(f"STEP 4: Training for {epochs} epochs")
    logger.info(f"  Batch size   : {batch_size}")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Total steps  : {total_steps}")
    logger.info("=" * 60)

    best_val_f1 = 0
    training_history = []

    for epoch in range(1, epochs + 1):
        logger.info(f"\n{'─' * 40}")
        logger.info(f"Epoch {epoch}/{epochs}")
        logger.info(f"{'─' * 40}")

        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, device)

        training_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_f1": val_f1,
        })

        logger.info(f"  Train Loss : {train_loss:.4f}")
        logger.info(f"  Val Loss   : {val_loss:.4f}")
        logger.info(f"  Val Accuracy: {val_acc:.4f}")
        logger.info(f"  Val F1     : {val_f1:.4f}")

        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            logger.info(f"  ✓ New best model (F1: {val_f1:.4f}) — saving checkpoint")
            os.makedirs(model_save_path, exist_ok=True)
            model.save_pretrained(model_save_path)

    # ── Step 5: Evaluation on Test Set ───────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: Final evaluation on test set")
    logger.info("=" * 60)

    # Reload best model
    model = BertForSequenceClassification.from_pretrained(model_save_path)
    model.to(device)

    test_loss, test_acc, test_f1, preds, true_labels = evaluate(
        model, test_loader, device
    )

    logger.info(f"  Test Loss    : {test_loss:.4f}")
    logger.info(f"  Test Accuracy: {test_acc:.4f}")
    logger.info(f"  Test F1      : {test_f1:.4f}")

    target_names = [model_settings.LABEL_MAP[i] for i in range(model_settings.NUM_LABELS)]
    report = classification_report(
        true_labels, preds, target_names=target_names, digits=4,
    )
    logger.info(f"\nClassification Report:\n{report}")

    # ── Step 6: Save Everything ──────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 6: Saving model and tokenizer")
    logger.info("=" * 60)

    os.makedirs(model_save_path, exist_ok=True)
    os.makedirs(tokenizer_save_path, exist_ok=True)

    model.save_pretrained(model_save_path)
    tokenizer.save_pretrained(tokenizer_save_path)

    logger.info(f"  Model saved to     : {model_save_path}")
    logger.info(f"  Tokenizer saved to : {tokenizer_save_path}")
    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info("=" * 60)

    return {
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "training_history": training_history,
    }


# ── CLI Entry Point ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SentimentLens — Fine-tune BERT for sentiment analysis"
    )
    parser.add_argument(
        "--data_path", type=str, default=None,
        help="Path to CSV file with reviews (columns: text/review_text, rating/label)",
    )
    parser.add_argument("--sample_size", type=int, default=50000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_seq_length", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default=None)

    args = parser.parse_args()
    train_model(**vars(args))


if __name__ == "__main__":
    main()
