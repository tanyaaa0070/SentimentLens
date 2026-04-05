# 🔍 SentimentLens — Real-Time Product Review Analyzer

<p align="center">
  <b>AI-powered sentiment analysis for product reviews using BERT, FastAPI, Streamlit, and PostgreSQL</b>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Docker Deployment](#docker-deployment)
- [Model Training](#model-training)

---

## 🎯 Overview

**SentimentLens** is a full-stack AI application that analyzes product reviews in real-time, classifying them into three sentiment categories: **Positive**, **Neutral**, and **Negative**. It uses a fine-tuned BERT model for high-accuracy NLP inference, served through a FastAPI backend with a beautiful Streamlit dashboard.

---

## 🏗️ Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   Streamlit UI  │────▶│   FastAPI API     │────▶│   BERT Model     │
│   (Frontend)    │◀────│   (Backend)       │◀────│   (ML Engine)    │
└─────────────────┘     └──────────────────┘     └──────────────────┘
                              │      ▲
                              ▼      │
                        ┌──────────────────┐
                        │   PostgreSQL     │
                        │   (Database)     │
                        └──────────────────┘
```

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **BERT-Powered NLP** | Fine-tuned `bert-base-uncased` for 3-class sentiment classification |
| ⚡ **Real-Time API** | Low-latency predictions via FastAPI REST endpoints |
| 📊 **Interactive Dashboard** | Streamlit UI with charts, batch upload, and analytics |
| 🗄️ **Persistent Storage** | PostgreSQL for storing predictions and enabling trend analysis |
| 📈 **Analytics** | Sentiment distribution, daily trends, confidence metrics |
| 📁 **Batch Processing** | CSV upload support for bulk review analysis |
| 🐳 **Docker Ready** | One-command deployment with Docker Compose |
| 🔄 **Fallback Mode** | Works without fine-tuned model using HuggingFace pipeline |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **ML Model** | PyTorch, HuggingFace Transformers (BERT) |
| **Backend** | FastAPI, Uvicorn, Pydantic |
| **Frontend** | Streamlit, Plotly, Altair |
| **Database** | PostgreSQL, SQLAlchemy ORM |
| **DevOps** | Docker, Docker Compose |

---

## 📁 Project Structure

```
SentimentLens/
├── model/                      # ML Pipeline
│   ├── __init__.py
│   ├── preprocessing.py        # Data loading, cleaning, tokenization
│   ├── train_model.py          # BERT fine-tuning script
│   ├── predict.py              # Inference engine
│   ├── saved_model/            # Trained model artifacts (generated)
│   └── saved_tokenizer/        # Tokenizer files (generated)
│
├── api/                        # FastAPI Backend
│   ├── __init__.py
│   ├── main.py                 # API application & endpoints
│   └── schemas.py              # Pydantic request/response models
│
├── database/                   # Database Layer
│   ├── __init__.py
│   ├── models.py               # SQLAlchemy ORM models
│   ├── crud.py                 # CRUD operations & queries
│   └── init_db.py              # Database initialization script
│
├── frontend/                   # Streamlit Dashboard
│   ├── __init__.py
│   └── app.py                  # Dashboard application
│
├── config/                     # Configuration
│   ├── __init__.py
│   └── settings.py             # Centralized settings
│
├── .env                        # Environment variables
├── .env.example                # Environment template
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Multi-stage Docker build
├── docker-compose.yml          # Docker orchestration
└── README.md                   # This file
```

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.10+
- PostgreSQL 14+ (optional — API works without it)
- CUDA-compatible GPU (optional — for faster training/inference)

### 1. Clone & Create Virtual Environment

```bash
cd SentimentLens
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
# Edit .env with your PostgreSQL credentials
# Default values work for local development
```

### 4. Initialize Database (Optional)

```bash
# Create the database in PostgreSQL first:
# psql -U postgres -c "CREATE DATABASE sentimentlens;"

python -m database.init_db
```

### 5. Train the Model (Optional)

```bash
# Using synthetic data (quick demo):
python -m model.train_model

# Using your own CSV dataset:
python -m model.train_model --data_path path/to/reviews.csv

# With custom parameters:
python -m model.train_model --epochs 5 --batch_size 16 --learning_rate 3e-5
```

> **Note:** Without training, the API uses a HuggingFace fallback sentiment model automatically.

### 6. Start the API Server

```bash
python -m api.main
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 7. Start the Dashboard

```bash
streamlit run frontend/app.py
# Dashboard at http://localhost:8501
```

---

## 💡 Usage

### Single Review Analysis

1. Open the dashboard at `http://localhost:8501`
2. Navigate to **📝 Single Analysis**
3. Paste a product review
4. Click **Analyze Sentiment**
5. View the result with confidence scores and probability charts

### Batch Analysis

1. Navigate to **📊 Batch Analysis**
2. Upload a CSV file with a `text` column, or paste reviews line-by-line
3. Click **Analyze Batch**
4. View distribution charts and download results

### API Usage

```python
import requests

# Single prediction
response = requests.post("http://localhost:8000/predict", json={
    "text": "This product is absolutely amazing!"
})
print(response.json())
# {'text': '...', 'sentiment': 'Positive', 'confidence': 0.9534, 'probabilities': {...}}

# Batch prediction
response = requests.post("http://localhost:8000/batch_predict", json={
    "reviews": [
        "Great product!",
        "Terrible quality.",
        "It's okay."
    ]
})
print(response.json())
```

---

## 📡 API Documentation

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check — returns system status |
| `/predict` | POST | Analyze a single review |
| `/batch_predict` | POST | Analyze multiple reviews (max 100) |
| `/stats` | GET | Analytics (sentiment distribution, trends) |
| `/recent` | GET | Recent prediction history |

Interactive documentation: `http://localhost:8000/docs`

---

## 🐳 Docker Deployment

### Quick Start

```bash
docker-compose up --build
```

This starts:
- **PostgreSQL** on port 5432
- **FastAPI** on port 8000
- **Streamlit** on port 8501

### Stop Services

```bash
docker-compose down
```

### With GPU Support

For GPU-accelerated inference, modify the `docker-compose.yml` to use NVIDIA runtime.

---

## 🧠 Model Training

### Default (Synthetic Data)

```bash
python -m model.train_model
```

### With Real Dataset

Provide a CSV with columns like `text`/`review_text` and `rating`/`label`:

```bash
python -m model.train_model --data_path amazon_reviews.csv --sample_size 50000
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--data_path` | None | Path to CSV dataset |
| `--sample_size` | 50000 | Number of samples to use |
| `--epochs` | 3 | Training epochs |
| `--batch_size` | 32 | Batch size |
| `--learning_rate` | 2e-5 | Learning rate |
| `--max_seq_length` | 128 | Max token length |

### Label Mapping

| Rating | Sentiment | Label |
|--------|-----------|-------|
| 1-2 ⭐ | Negative | 0 |
| 3 ⭐ | Neutral | 1 |
| 4-5 ⭐ | Positive | 2 |

---

## 📄 License

This project is open-source and available for educational and commercial use.

---

<p align="center">
  Built with ❤️ using BERT, FastAPI, Streamlit & PostgreSQL
</p>
