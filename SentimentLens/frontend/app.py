"""
SentimentLens - Streamlit Dashboard
=====================================
Interactive frontend for real-time product review sentiment analysis.

Features:
  - Single review prediction with confidence visualization
  - CSV upload for batch analysis
  - Sentiment distribution charts (pie + bar)
  - Trend analysis over time
  - Recent predictions history

Usage:
    streamlit run frontend/app.py
"""

import sys
import io
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import streamlit_settings

# ── Page Configuration ───────────────────────────────────────────────

st.set_page_config(
    page_title="SentimentLens — Product Review Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────

st.markdown("""
<style>
    /* --- Global Styling --- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* --- Hero Header --- */
    .hero-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    .hero-header h1 {
        color: white;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-header p {
        color: rgba(255, 255, 255, 0.85);
        font-size: 1.05rem;
        margin: 0.5rem 0 0 0;
        font-weight: 300;
    }

    /* --- Metric Cards --- */
    .metric-card {
        background: linear-gradient(145deg, #ffffff, #f8f9ff);
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.15);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
        margin-top: 0.3rem;
    }

    /* --- Sentiment Badges --- */
    .sentiment-positive {
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        padding: 0.4rem 1.2rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1.1rem;
        display: inline-block;
    }
    .sentiment-negative {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: white;
        padding: 0.4rem 1.2rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1.1rem;
        display: inline-block;
    }
    .sentiment-neutral {
        background: linear-gradient(135deg, #f59e0b, #d97706);
        color: white;
        padding: 0.4rem 1.2rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1.1rem;
        display: inline-block;
    }

    /* --- Result Card --- */
    .result-card {
        background: white;
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(0, 0, 0, 0.08);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
        margin: 1rem 0;
    }

    /* --- Section Headers --- */
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1f2937;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(102, 126, 234, 0.2);
    }

    /* --- Sidebar Styling --- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9ff 0%, #eef2ff 100%);
    }

    /* --- Progress bar colors --- */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }

    /* --- Hide default streamlit branding --- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── API Helper Functions ─────────────────────────────────────────────

API_BASE = streamlit_settings.API_BASE_URL


def api_health_check() -> dict:
    """Check if the API is available."""
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        return resp.json()
    except Exception:
        return None


def api_predict(text: str) -> dict:
    """Send a single prediction request."""
    try:
        resp = requests.post(
            f"{API_BASE}/predict",
            json={"text": text},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


def api_batch_predict(reviews: list) -> dict:
    """Send a batch prediction request."""
    try:
        resp = requests.post(
            f"{API_BASE}/batch_predict",
            json={"reviews": reviews},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


def api_get_stats(days: int = 30) -> dict:
    """Get analytics stats."""
    try:
        resp = requests.get(f"{API_BASE}/stats?days={days}", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def api_get_recent(limit: int = 50) -> list:
    """Get recent predictions."""
    try:
        resp = requests.get(f"{API_BASE}/recent?limit={limit}", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return []


# ── Helper Functions ─────────────────────────────────────────────────

def sentiment_badge(sentiment: str) -> str:
    """Return HTML badge for a sentiment label."""
    css_class = f"sentiment-{sentiment.lower()}"
    emoji = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}.get(sentiment, "")
    return f'<span class="{css_class}">{emoji} {sentiment}</span>'


def confidence_color(confidence: float) -> str:
    """Return a color based on confidence level."""
    if confidence >= 0.8:
        return "#10b981"
    elif confidence >= 0.6:
        return "#f59e0b"
    else:
        return "#ef4444"


# ── Sidebar ──────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔍 SentimentLens")
    st.markdown("---")

    # Navigation
    page = st.radio(
        "Navigate",
        ["🏠 Home", "📝 Single Analysis", "📊 Batch Analysis", "📈 Analytics", "📋 History"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # API Status
    st.markdown("### ⚡ System Status")
    health = api_health_check()
    if health:
        st.success("API: Online ✓")
        if health.get("model_loaded"):
            st.success("Model: Loaded ✓")
        else:
            st.warning("Model: Not loaded")
        if health.get("database_connected"):
            st.success("Database: Connected ✓")
        else:
            st.info("Database: Offline")
    else:
        st.error("API: Offline ✗")
        st.markdown(
            "Start the API:\n```\npython -m api.main\n```"
        )

    st.markdown("---")
    st.markdown(
        "<small style='color: #9ca3af;'>SentimentLens v1.0.0<br>"
        "Powered by BERT + FastAPI</small>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════
#  PAGE: Home
# ══════════════════════════════════════════════════════════════════════

if page == "🏠 Home":
    # Hero header
    st.markdown("""
    <div class="hero-header">
        <h1>🔍 SentimentLens</h1>
        <p>Real-Time Product Review Sentiment Analyzer — Powered by BERT & FastAPI</p>
    </div>
    """, unsafe_allow_html=True)

    # Feature cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🧠</div>
            <h3 style="color: #374151; margin: 0;">BERT-Powered</h3>
            <p style="color: #6b7280; font-size: 0.9rem; margin-top: 0.5rem;">
                Fine-tuned transformer model for accurate 3-class sentiment classification
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">⚡</div>
            <h3 style="color: #374151; margin: 0;">Real-Time</h3>
            <p style="color: #6b7280; font-size: 0.9rem; margin-top: 0.5rem;">
                Low-latency predictions via FastAPI with batch processing support
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📊</div>
            <h3 style="color: #374151; margin: 0;">Analytics</h3>
            <p style="color: #6b7280; font-size: 0.9rem; margin-top: 0.5rem;">
                Interactive dashboards with trend analysis and sentiment distribution
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick demo
    st.markdown('<p class="section-header">⚡ Quick Demo</p>', unsafe_allow_html=True)

    demo_text = st.text_input(
        "Try a quick review:",
        placeholder="e.g., This product exceeded all my expectations!",
        key="home_demo",
    )

    if demo_text:
        with st.spinner("Analyzing..."):
            result = api_predict(demo_text)
            if result:
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.markdown(sentiment_badge(result["sentiment"]), unsafe_allow_html=True)
                with col2:
                    st.metric("Confidence", f"{result['confidence']:.1%}")


# ══════════════════════════════════════════════════════════════════════
#  PAGE: Single Analysis
# ══════════════════════════════════════════════════════════════════════

elif page == "📝 Single Analysis":
    st.markdown("""
    <div class="hero-header" style="padding: 1.5rem 2rem;">
        <h1 style="font-size: 1.6rem;">📝 Single Review Analysis</h1>
        <p>Paste a product review to analyze its sentiment in real-time</p>
    </div>
    """, unsafe_allow_html=True)

    review_text = st.text_area(
        "Enter a product review",
        height=150,
        placeholder="Paste your product review here...\n\nExample: I bought this phone last week and it's been amazing. The battery life is incredible and the camera quality exceeds expectations.",
        key="single_review_input",
    )

    if st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True):
        if review_text.strip():
            with st.spinner("🧠 Analyzing sentiment with BERT..."):
                result = api_predict(review_text)

            if result:
                st.markdown("---")

                # Result display
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.markdown("""
                    <div class="metric-card" style="padding: 1.2rem;">
                        <div class="metric-label">Sentiment</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown(
                        f"<div style='text-align:center; margin-top: 0.5rem;'>"
                        f"{sentiment_badge(result['sentiment'])}</div>",
                        unsafe_allow_html=True,
                    )

                with col2:
                    st.markdown(f"""
                    <div class="metric-card" style="padding: 1.2rem;">
                        <div class="metric-label">Confidence</div>
                        <div class="metric-value">{result['confidence']:.1%}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with col3:
                    # Probability donut chart
                    probs = result.get("probabilities", {})
                    fig_donut = go.Figure(data=[go.Pie(
                        labels=list(probs.keys()),
                        values=list(probs.values()),
                        hole=0.55,
                        marker=dict(colors=["#ef4444", "#f59e0b", "#10b981"]),
                        textinfo="percent",
                        textfont=dict(size=13),
                    )])
                    fig_donut.update_layout(
                        showlegend=True,
                        height=220,
                        margin=dict(l=20, r=20, t=20, b=20),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        legend=dict(font=dict(size=11)),
                    )
                    st.plotly_chart(fig_donut, use_container_width=True)

                # Probability bar chart
                st.markdown('<p class="section-header">📊 Class Probabilities</p>', unsafe_allow_html=True)
                prob_df = pd.DataFrame({
                    "Sentiment": list(probs.keys()),
                    "Probability": list(probs.values()),
                })
                fig_bar = px.bar(
                    prob_df,
                    x="Sentiment",
                    y="Probability",
                    color="Sentiment",
                    color_discrete_map={
                        "Negative": "#ef4444",
                        "Neutral": "#f59e0b",
                        "Positive": "#10b981",
                    },
                    text_auto=".1%",
                )
                fig_bar.update_layout(
                    height=300,
                    showlegend=False,
                    yaxis_title="Probability",
                    xaxis_title="",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                fig_bar.update_traces(textposition="outside")
                st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("Please enter a review text to analyze.")


# ══════════════════════════════════════════════════════════════════════
#  PAGE: Batch Analysis
# ══════════════════════════════════════════════════════════════════════

elif page == "📊 Batch Analysis":
    st.markdown("""
    <div class="hero-header" style="padding: 1.5rem 2rem;">
        <h1 style="font-size: 1.6rem;">📊 Batch Review Analysis</h1>
        <p>Upload a CSV file or paste multiple reviews for bulk sentiment analysis</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📁 Upload CSV", "📝 Paste Reviews"])

    # ── CSV Upload Tab ───────────────────────────────────────────────
    with tab1:
        st.markdown(
            "Upload a CSV file with a column named `text`, `review`, or `review_text`."
        )

        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            key="batch_csv_upload",
        )

        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.info(f"Loaded {len(df)} rows with columns: {', '.join(df.columns)}")

            # Find the text column
            text_col = None
            for col in df.columns:
                if col.lower() in ["text", "review", "review_text", "review_body"]:
                    text_col = col
                    break

            if text_col is None:
                st.error("Could not find a text column. Name it 'text', 'review', or 'review_text'.")
            else:
                st.dataframe(df[[text_col]].head(5), use_container_width=True)

                max_rows = st.slider("Number of reviews to analyze", 1, min(len(df), 100), min(len(df), 20))

                if st.button("🚀 Analyze Batch", type="primary", use_container_width=True):
                    reviews = df[text_col].dropna().head(max_rows).tolist()

                    with st.spinner(f"Analyzing {len(reviews)} reviews..."):
                        result = api_batch_predict(reviews)

                    if result:
                        predictions = result.get("predictions", [])
                        results_df = pd.DataFrame(predictions)

                        st.success(f"✅ Analyzed {len(predictions)} reviews!")

                        # Summary metrics
                        col1, col2, col3, col4 = st.columns(4)
                        dist = results_df["sentiment"].value_counts()

                        with col1:
                            st.metric("Total", len(predictions))
                        with col2:
                            st.metric("🟢 Positive", dist.get("Positive", 0))
                        with col3:
                            st.metric("🟡 Neutral", dist.get("Neutral", 0))
                        with col4:
                            st.metric("🔴 Negative", dist.get("Negative", 0))

                        # Charts
                        col_left, col_right = st.columns(2)

                        with col_left:
                            fig_pie = px.pie(
                                results_df,
                                names="sentiment",
                                title="Sentiment Distribution",
                                color="sentiment",
                                color_discrete_map={
                                    "Negative": "#ef4444",
                                    "Neutral": "#f59e0b",
                                    "Positive": "#10b981",
                                },
                                hole=0.4,
                            )
                            fig_pie.update_layout(height=350)
                            st.plotly_chart(fig_pie, use_container_width=True)

                        with col_right:
                            fig_hist = px.histogram(
                                results_df,
                                x="confidence",
                                color="sentiment",
                                title="Confidence Distribution",
                                color_discrete_map={
                                    "Negative": "#ef4444",
                                    "Neutral": "#f59e0b",
                                    "Positive": "#10b981",
                                },
                                nbins=20,
                                barmode="overlay",
                                opacity=0.7,
                            )
                            fig_hist.update_layout(height=350)
                            st.plotly_chart(fig_hist, use_container_width=True)

                        # Results table
                        st.markdown('<p class="section-header">📋 Detailed Results</p>', unsafe_allow_html=True)
                        st.dataframe(
                            results_df[["text", "sentiment", "confidence"]],
                            use_container_width=True,
                            height=400,
                        )

                        # Download
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            "📥 Download Results CSV",
                            csv,
                            "sentimentlens_results.csv",
                            "text/csv",
                            use_container_width=True,
                        )

    # ── Paste Reviews Tab ────────────────────────────────────────────
    with tab2:
        st.markdown("Paste reviews — one per line:")

        review_text = st.text_area(
            "Reviews (one per line)",
            height=200,
            placeholder="Great product, love it!\nTerrible quality, broke on day one.\nIt's okay, nothing special.",
            key="batch_paste",
        )

        if st.button("🚀 Analyze Reviews", type="primary", use_container_width=True, key="paste_analyze"):
            reviews = [r.strip() for r in review_text.strip().split("\n") if r.strip()]

            if reviews:
                with st.spinner(f"Analyzing {len(reviews)} reviews..."):
                    result = api_batch_predict(reviews)

                if result:
                    predictions = result.get("predictions", [])
                    for pred in predictions:
                        col1, col2, col3 = st.columns([3, 1, 1])
                        with col1:
                            st.markdown(f"_{pred['text'][:80]}…_" if len(pred['text']) > 80 else f"_{pred['text']}_")
                        with col2:
                            st.markdown(sentiment_badge(pred["sentiment"]), unsafe_allow_html=True)
                        with col3:
                            st.metric("Conf.", f"{pred['confidence']:.1%}", label_visibility="collapsed")
                        st.markdown("---")
            else:
                st.warning("Please enter at least one review.")


# ══════════════════════════════════════════════════════════════════════
#  PAGE: Analytics
# ══════════════════════════════════════════════════════════════════════

elif page == "📈 Analytics":
    st.markdown("""
    <div class="hero-header" style="padding: 1.5rem 2rem;">
        <h1 style="font-size: 1.6rem;">📈 Analytics Dashboard</h1>
        <p>Insights and trends from analyzed reviews stored in the database</p>
    </div>
    """, unsafe_allow_html=True)

    days = st.selectbox("Time Range", [7, 14, 30, 60, 90], index=2)
    stats = api_get_stats(days)

    if stats:
        # Top metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{stats['total_predictions']:,}</div>
                <div class="metric-label">Total Predictions</div>
            </div>
            """, unsafe_allow_html=True)

        dist = stats.get("sentiment_distribution", {})
        with col2:
            dominant = max(dist, key=dist.get) if dist else "N/A"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{dominant}</div>
                <div class="metric-label">Dominant Sentiment</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            avg_conf = stats.get("average_confidence", {})
            overall_avg = (
                sum(v["avg_confidence"] * v["count"] for v in avg_conf.values()) /
                max(sum(v["count"] for v in avg_conf.values()), 1)
                if avg_conf else 0
            )
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{overall_avg:.1%}</div>
                <div class="metric-label">Avg Confidence</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Charts row
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown('<p class="section-header">🥧 Sentiment Distribution</p>', unsafe_allow_html=True)
            if dist:
                fig_pie = go.Figure(data=[go.Pie(
                    labels=list(dist.keys()),
                    values=list(dist.values()),
                    hole=0.45,
                    marker=dict(colors=["#ef4444", "#f59e0b", "#10b981"]),
                    textinfo="label+percent",
                    textfont=dict(size=14),
                )])
                fig_pie.update_layout(
                    height=350,
                    margin=dict(l=20, r=20, t=30, b=20),
                    showlegend=True,
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("No data available")

        with col_right:
            st.markdown('<p class="section-header">📊 Sentiment Counts</p>', unsafe_allow_html=True)
            if dist:
                fig_bar = px.bar(
                    x=list(dist.keys()),
                    y=list(dist.values()),
                    color=list(dist.keys()),
                    color_discrete_map={
                        "Negative": "#ef4444",
                        "Neutral": "#f59e0b",
                        "Positive": "#10b981",
                    },
                    text_auto=True,
                )
                fig_bar.update_layout(
                    height=350,
                    showlegend=False,
                    xaxis_title="Sentiment",
                    yaxis_title="Count",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.info("No data available")

        # Daily trends
        trends = stats.get("daily_trends", [])
        if trends:
            st.markdown('<p class="section-header">📈 Daily Sentiment Trends</p>', unsafe_allow_html=True)
            trends_df = pd.DataFrame(trends)
            fig_line = go.Figure()
            for sentiment, color in [("Positive", "#10b981"), ("Neutral", "#f59e0b"), ("Negative", "#ef4444")]:
                if sentiment in trends_df.columns:
                    fig_line.add_trace(go.Scatter(
                        x=trends_df["date"],
                        y=trends_df[sentiment],
                        mode="lines+markers",
                        name=sentiment,
                        line=dict(color=color, width=2.5),
                        marker=dict(size=6),
                        fill="tozeroy",
                        fillcolor=color.replace(")", ", 0.1)").replace("rgb", "rgba"),
                    ))
            fig_line.update_layout(
                height=400,
                xaxis_title="Date",
                yaxis_title="Number of Reviews",
                hovermode="x unified",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_line, use_container_width=True)

        # Confidence by sentiment
        if avg_conf:
            st.markdown('<p class="section-header">🎯 Average Confidence by Sentiment</p>', unsafe_allow_html=True)
            conf_df = pd.DataFrame([
                {"Sentiment": k, "Avg Confidence": v["avg_confidence"], "Count": v["count"]}
                for k, v in avg_conf.items()
            ])
            fig_conf = px.bar(
                conf_df,
                x="Sentiment",
                y="Avg Confidence",
                color="Sentiment",
                color_discrete_map={
                    "Negative": "#ef4444",
                    "Neutral": "#f59e0b",
                    "Positive": "#10b981",
                },
                text_auto=".1%",
            )
            fig_conf.update_layout(
                height=300,
                showlegend=False,
                yaxis_title="Average Confidence",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            fig_conf.update_traces(textposition="outside")
            st.plotly_chart(fig_conf, use_container_width=True)

    else:
        st.warning(
            "📡 Cannot reach the API or database.\n\n"
            "Make sure the API server is running and PostgreSQL is configured."
        )


# ══════════════════════════════════════════════════════════════════════
#  PAGE: History
# ══════════════════════════════════════════════════════════════════════

elif page == "📋 History":
    st.markdown("""
    <div class="hero-header" style="padding: 1.5rem 2rem;">
        <h1 style="font-size: 1.6rem;">📋 Prediction History</h1>
        <p>Browse and filter past sentiment analysis results</p>
    </div>
    """, unsafe_allow_html=True)

    limit = st.slider("Number of records", 10, 200, 50)
    records = api_get_recent(limit)

    if records:
        df = pd.DataFrame(records)

        # Filters
        col1, col2 = st.columns(2)
        with col1:
            sentiment_filter = st.multiselect(
                "Filter by Sentiment",
                ["Positive", "Neutral", "Negative"],
                default=["Positive", "Neutral", "Negative"],
            )
        with col2:
            source_filter = st.multiselect(
                "Filter by Source",
                df["source"].unique().tolist(),
                default=df["source"].unique().tolist(),
            )

        filtered = df[
            df["sentiment"].isin(sentiment_filter) &
            df["source"].isin(source_filter)
        ]

        st.markdown(f"Showing **{len(filtered)}** of {len(df)} records")
        st.dataframe(
            filtered[["id", "text", "sentiment", "confidence", "source", "created_at"]],
            use_container_width=True,
            height=500,
        )

        # Download
        csv = filtered.to_csv(index=False)
        st.download_button(
            "📥 Download History CSV",
            csv,
            "sentimentlens_history.csv",
            "text/csv",
        )
    else:
        st.info("No prediction history available. Start analyzing reviews to see data here!")
