from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# ReviewIQ | AI Customer Review Analyzer
# ------------------------------------------------------------
st.set_page_config(
    page_title="ReviewIQ | Customer Intelligence",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "sample_reviews.csv"
TRAIN_FILE = BASE_DIR / "data" / "training_examples.csv"

COLORS = {
    "Positive": "#16A085",
    "Neutral": "#64748B",
    "Negative": "#E76F51",
}
NAVY = "#14263D"
TEAL = "#0F9D91"

# ------------------------------ Styling ------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root { color-scheme: light !important; }
    html, body, [class*="css"] {
        font-family: 'DM Sans', Arial, sans-serif !important;
    }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section[data-testid="stMain"] {
        background: #F4F7FB !important;
        color: #14263D !important;
    }

    /* Readable main-page typography without applying one color to every child */
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] {
        color: #14263D !important;
        opacity: 1 !important;
    }
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h4,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] label,
    section[data-testid="stMain"] [data-testid="stCaptionContainer"] {
        color: #14263D !important;
        -webkit-text-fill-color: #14263D !important;
        opacity: 1 !important;
    }
    section[data-testid="stMain"] .stAlert,
    section[data-testid="stMain"] .stAlert * {
        color: #14263D !important;
        -webkit-text-fill-color: #14263D !important;
        opacity: 1 !important;
    }

    /* Hero banner: explicit high-specificity white title and pale subtitle */
    .stApp section[data-testid="stMain"] [data-testid="stMarkdownContainer"] div.hero h1,
    .stApp section[data-testid="stMain"] [data-testid="stMarkdownContainer"] div.hero h1 *,
    .stApp section[data-testid="stMain"] [data-testid="stMarkdownContainer"] div.hero p,
    .stApp section[data-testid="stMain"] [data-testid="stMarkdownContainer"] div.hero p * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
        text-shadow: none !important;
    }
    .stApp section[data-testid="stMain"] [data-testid="stMarkdownContainer"] div.hero p,
    .stApp section[data-testid="stMain"] [data-testid="stMarkdownContainer"] div.hero p * {
        color: #EAF2F8 !important;
        -webkit-text-fill-color: #EAF2F8 !important;
    }

    [data-testid="stSidebar"] {
        background: #10243A !important;
    }
    [data-testid="stSidebar"] * {
        color: #F5F8FC !important;
        -webkit-text-fill-color: #F5F8FC !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        padding: 7px 4px;
    }

    .hero {
        background: linear-gradient(115deg, #14263D 0%, #1E4960 65%, #167F83 100%);
        padding: 28px 32px;
        border-radius: 18px;
        margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(20,38,61,.12);
        overflow-wrap: anywhere;
    }
    .hero h1 {
        font-size: 31px;
        line-height: 1.25;
        margin: 0 0 8px 0;
        font-weight: 800;
    }
    .hero p {
        margin: 0;
        font-size: 14px;
        line-height: 1.6;
        overflow-wrap: anywhere;
    }

    .metric {
        background: #FFFFFF;
        border: 1px solid #E6ECF3;
        border-radius: 15px;
        padding: 18px 20px;
        min-height: 118px;
        box-shadow: 0 3px 12px rgba(20,38,61,.04);
    }
    .metric-label {
        color: #52647A !important;
        -webkit-text-fill-color: #52647A !important;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .9px;
    }
    .metric-value {
        color: #14263D !important;
        -webkit-text-fill-color: #14263D !important;
        font-size: 29px;
        font-weight: 800;
        margin-top: 7px;
    }
    .metric-note {
        color: #52647A !important;
        -webkit-text-fill-color: #52647A !important;
        font-size: 12px;
        margin-top: 2px;
    }
    .panel {
        background: #FFFFFF;
        border: 1px solid #E6ECF3;
        border-radius: 15px;
        padding: 18px 20px;
        box-shadow: 0 3px 12px rgba(20,38,61,.035);
        overflow-wrap: anywhere;
    }
    .section-title {
        color: #14263D !important;
        -webkit-text-fill-color: #14263D !important;
        font-size: 17px;
        font-weight: 800;
        margin: 8px 0 12px 0;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #E6ECF3;
        padding: 15px;
        border-radius: 13px;
    }
    div[data-testid="stMetric"] *,
    [data-testid="stDataFrame"] *,
    [data-testid="stTable"] * {
        opacity: 1 !important;
    }
    .stButton button, .stDownloadButton button {
        border-radius: 9px;
        font-weight: 700;
    }

    /* Prevent long labels and text from being clipped */
    .stMarkdown, [data-testid="stMarkdownContainer"] {
        overflow-wrap: anywhere;
        word-break: normal;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        max-width: 100%;
    }
    /* Responsive layout safeguards: keep cards and text inside the viewport */
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        align-items: stretch !important;
    }
    [data-testid="column"] {
        min-width: min(220px, 100%) !important;
    }
    .metric, .panel, .hero {
        max-width: 100%;
        box-sizing: border-box;
        overflow-wrap: anywhere;
    }
    @media (max-width: 900px) {
        .hero { padding: 22px 20px; }
        .hero h1 { font-size: 25px; }
        .metric-value { font-size: 25px; }
    }
    /* Final override: banner heading must remain white in every theme */
    div[data-testid="stMarkdownContainer"] .hero h1 {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }
    div[data-testid="stMarkdownContainer"] .hero p {
        color: #EAF2F8 !important;
        -webkit-text-fill-color: #EAF2F8 !important;
        opacity: 1 !important;
    }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------ Helpers ------------------------------
def header(title, subtitle):
    # Inline !important styles make the text color explicit and prevent
    # global Streamlit/theme CSS from turning the banner text dark.
    safe_title = str(title).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe_subtitle = str(subtitle).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(
        f"""
        <div class="hero"
             style="background:linear-gradient(115deg,#14263D 0%,#1E4960 65%,#167F83 100%);
                    padding:28px 32px;border-radius:18px;margin-bottom:22px;
                    box-shadow:0 8px 24px rgba(20,38,61,.12);box-sizing:border-box;
                    max-width:100%;overflow-wrap:anywhere;">
            <h1 style="color:#FFFFFF !important;-webkit-text-fill-color:#FFFFFF !important;
                       font-size:31px;line-height:1.25;margin:0 0 8px 0;font-weight:800;
                       opacity:1 !important;">
                {safe_title}
            </h1>
            <p style="color:#EAF2F8 !important;-webkit-text-fill-color:#EAF2F8 !important;
                      margin:0;font-size:14px;line-height:1.6;opacity:1 !important;">
                {safe_subtitle}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_layout(fig, height=330):
    """Consistent high-contrast Plotly styling with readable axis labels."""
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=55, r=30, t=55, b=105),
        font=dict(
            family="Arial, sans-serif",
            size=13,
            color="#14263D",
        ),
        legend=dict(
            title_text="",
            font=dict(size=12, color="#14263D"),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        xaxis=dict(
            title_font=dict(size=13, color="#14263D"),
            tickfont=dict(size=12, color="#14263D"),
            tickangle=-25,
            automargin=True,
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="#CBD5E1",
        ),
        yaxis=dict(
            title_font=dict(size=13, color="#14263D"),
            tickfont=dict(size=12, color="#14263D"),
            automargin=True,
            showgrid=True,
            gridcolor="#E8EDF3",
            zeroline=False,
            showline=False,
        ),
    )
    fig.update_traces(
        textfont=dict(size=12, color="#14263D"),
        selector=dict(type="bar"),
    )
    return fig


def find_column(df, candidates):
    normalized = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    for candidate in candidates:
        key = candidate.strip().lower().replace(" ", "_")
        if key in normalized:
            return normalized[key]
    for key, original in normalized.items():
        if any(candidate.replace(" ", "_") in key for candidate in candidates):
            return original
    return None


def normalize_sentiment(value):
    if pd.isna(value):
        return "Neutral"
    value = str(value).strip().lower()
    if value in {"positive", "pos", "1", "good"}:
        return "Positive"
    if value in {"negative", "neg", "-1", "bad"}:
        return "Negative"
    return "Neutral"


def keyword_sentiment(text):
    text = str(text).lower()
    positive = [
        "excellent", "amazing", "great", "good", "love", "perfect", "helpful",
        "fast", "quick", "smooth", "beautiful", "comfortable", "recommend",
        "satisfied", "happy", "best", "quality", "value for money", "easy",
    ]
    negative = [
        "bad", "poor", "terrible", "worst", "hate", "late", "delay", "damaged",
        "broken", "refund", "return", "disappointed", "problem", "issue",
        "slow", " rude", "missing", "defective", "not working", "waste",
    ]
    pos = sum(word in text for word in positive)
    neg = sum(word in text for word in negative)
    if pos > neg:
        return "Positive", min(0.90, 0.55 + 0.08 * (pos - neg))
    if neg > pos:
        return "Negative", min(0.90, 0.55 + 0.08 * (neg - pos))
    return "Neutral", 0.55


def classify_reviews(texts, training_df=None):
    """Use a small TF-IDF baseline when valid labelled examples exist; fallback to keywords."""
    predictions, confidences = [], []
    model = None
    vectorizer = None

    if training_df is not None and not training_df.empty:
        text_col = find_column(training_df, ["review_text", "review", "text", "comment"])
        label_col = find_column(training_df, ["sentiment", "label", "target"])
        if text_col and label_col:
            train = training_df[[text_col, label_col]].dropna()
            train[label_col] = train[label_col].map(normalize_sentiment)
            if len(train) >= 6 and train[label_col].nunique() >= 2:
                try:
                    from sklearn.feature_extraction.text import TfidfVectorizer
                    from sklearn.linear_model import LogisticRegression
                    from sklearn.pipeline import Pipeline

                    model = Pipeline([
                        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1)),
                        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
                    ])
                    model.fit(train[text_col].astype(str), train[label_col])
                    probabilities = model.predict_proba(pd.Series(texts).fillna("").astype(str))
                    predictions = model.predict(pd.Series(texts).fillna("").astype(str)).tolist()
                    confidences = probabilities.max(axis=1).tolist()
                except Exception:
                    model = None

    if model is None:
        for text in texts:
            sentiment, confidence = keyword_sentiment(text)
            predictions.append(sentiment)
            confidences.append(confidence)

    return predictions, confidences


def prepare_data(raw_df, training_df=None):
    df = raw_df.copy()
    text_col = find_column(df, ["review_text", "review", "text", "comment", "feedback"])
    if text_col is None:
        raise ValueError("CSV मध्ये review_text / review / text / comment / feedback यापैकी एक column आवश्यक आहे.")

    date_col = find_column(df, ["review_date", "date", "created_at", "timestamp"])
    rating_col = find_column(df, ["rating", "stars", "score"])
    category_col = find_column(df, ["category", "product_category", "department"])
    product_col = find_column(df, ["product", "product_name", "item"])
    id_col = find_column(df, ["review_id", "id", "customer_review_id"])
    sentiment_col = find_column(df, ["sentiment", "label"])

    result = pd.DataFrame()
    result["review_text"] = df[text_col].fillna("").astype(str)
    result["review_id"] = df[id_col].astype(str) if id_col else [f"REV-{i+1:05d}" for i in range(len(df))]
    result["review_date"] = pd.to_datetime(df[date_col], errors="coerce") if date_col else pd.NaT
    result["rating"] = pd.to_numeric(df[rating_col], errors="coerce") if rating_col else np.nan
    result["category"] = df[category_col].fillna("Uncategorized").astype(str) if category_col else "Uncategorized"
    result["product"] = df[product_col].fillna("Not specified").astype(str) if product_col else "Not specified"

    if sentiment_col:
        result["sentiment"] = df[sentiment_col].map(normalize_sentiment)
        result["confidence"] = 0.75
    else:
        preds, confs = classify_reviews(result["review_text"].tolist(), training_df)
        result["sentiment"] = preds
        result["confidence"] = confs

    result["aspect"] = result["review_text"].apply(detect_aspect)
    result["topic"] = result["review_text"].apply(detect_topic)
    result["word_count"] = result["review_text"].str.split().str.len()
    return result


def detect_aspect(text):
    t = str(text).lower()
    rules = {
        "Delivery": ["delivery", "delivered", "shipping", "courier", "late", "arrived"],
        "Product Quality": ["quality", "damaged", "broken", "defective", "material", "durable"],
        "Price & Value": ["price", "cost", "expensive", "cheap", "value", "worth", "money"],
        "Customer Service": ["support", "service", "staff", "agent", "response", "rude", "help"],
        "Usability": ["easy", "difficult", "app", "website", "interface", "use", "setup"],
        "Packaging": ["packaging", "package", "box", "wrapped", "seal"],
    }
    for aspect, words in rules.items():
        if any(word in t for word in words):
            return aspect
    return "General Experience"


def detect_topic(text):
    t = str(text).lower()
    rules = {
        "Late delivery": ["late", "delay", "delayed"],
        "Product damage": ["damaged", "broken", "defective"],
        "Refund & returns": ["refund", "return", "replacement"],
        "Product quality": ["quality", "material", "durable"],
        "Value for money": ["price", "expensive", "cheap", "worth", "value"],
        "Support experience": ["support", "service", "agent", "staff"],
        "Ease of use": ["easy", "difficult", "app", "website", "interface"],
    }
    for topic, words in rules.items():
        if any(word in t for word in words):
            return topic
    return "Other feedback"


# ------------------------------ Sidebar / Data ------------------------------
st.sidebar.markdown("# ⭐ ReviewIQ")
st.sidebar.caption("AI CUSTOMER REVIEW ANALYZER")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader("Upload customer reviews (CSV)", type=["csv"])
if uploaded_file is not None:
    try:
        raw = pd.read_csv(uploaded_file)
        data_source = uploaded_file.name
    except Exception as exc:
        st.sidebar.error(f"CSV वाचता आला नाही: {exc}")
        raw = None
        data_source = "Upload error"
else:
    if DATA_FILE.exists():
        raw = pd.read_csv(DATA_FILE)
        data_source = "Included sample dataset"
    else:
        raw = None
        data_source = "No dataset"

if TRAIN_FILE.exists():
    try:
        training_data = pd.read_csv(TRAIN_FILE)
    except Exception:
        training_data = None
else:
    training_data = None

if raw is None:
    header("ReviewIQ", "Turn customer feedback into actionable business intelligence.")
    st.warning("`data/sample_reviews.csv` file सापडली नाही. CSV upload कर किंवा project मधील data folder तपास.")
    st.stop()

try:
    df = prepare_data(raw, training_data)
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.caption(f"Data source: {data_source}")
st.sidebar.caption(f"Loaded reviews: {len(df):,}")

# ------------------------------ Navigation & Filters ------------------------------
pages = [
    "Executive Overview",
    "Sentiment Explorer",
    "Aspect & Topic Analysis",
    "Review Intelligence",
    "Power BI Export",
    "About ReviewIQ",
]
page = st.sidebar.radio("NAVIGATION", pages, index=0)

st.sidebar.markdown("---")
st.sidebar.markdown("### FILTERS")

filtered = df.copy()
if filtered["review_date"].notna().any():
    min_date = filtered["review_date"].min().date()
    max_date = filtered["review_date"].max().date()
    selected_dates = st.sidebar.date_input("Review date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
        filtered = filtered[
            filtered["review_date"].isna()
            | filtered["review_date"].dt.date.between(start_date, end_date)
        ]

categories = sorted(filtered["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect("Category", categories, default=categories)
if selected_categories:
    filtered = filtered[filtered["category"].isin(selected_categories)]

sentiment_options = ["Positive", "Neutral", "Negative"]
selected_sentiments = st.sidebar.multiselect("Sentiment", sentiment_options, default=sentiment_options)
if selected_sentiments:
    filtered = filtered[filtered["sentiment"].isin(selected_sentiments)]

if filtered.empty:
    st.warning("या filters साठी reviews उपलब्ध नाहीत. Sidebar मधील filters बदला.")
    st.stop()

total = len(filtered)
positive_count = int((filtered["sentiment"] == "Positive").sum())
neutral_count = int((filtered["sentiment"] == "Neutral").sum())
negative_count = int((filtered["sentiment"] == "Negative").sum())
positive_pct = positive_count / total * 100 if total else 0
negative_pct = negative_count / total * 100 if total else 0
avg_rating = filtered["rating"].mean()

# ------------------------------ Executive Overview ------------------------------
if page == "Executive Overview":
    header("Customer Intelligence Overview", "A unified view of customer voice, sentiment signals and experience drivers.")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card("TOTAL REVIEWS", f"{total:,}", "Reviews in current selection")
    with k2:
        metric_card("POSITIVE SENTIMENT", f"{positive_pct:.1f}%", f"{positive_count:,} positive reviews")
    with k3:
        metric_card("NEGATIVE SENTIMENT", f"{negative_pct:.1f}%", f"{negative_count:,} negative reviews")
    with k4:
        metric_card("AVERAGE RATING", f"{avg_rating:.2f} / 5" if pd.notna(avg_rating) else "N/A", "Average customer rating")

    st.markdown('<div class="section-title">Sentiment and customer experience</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.4])

    with left:
        sentiment_counts = filtered["sentiment"].value_counts().reindex(sentiment_options, fill_value=0).reset_index()
        sentiment_counts.columns = ["Sentiment", "Reviews"]
        fig = px.pie(
            sentiment_counts, names="Sentiment", values="Reviews", hole=0.68,
            color="Sentiment", color_discrete_map=COLORS,
        )
        fig.update_traces(textposition="inside", textinfo="percent")
        fig.add_annotation(text=f"<b>{total:,}</b><br><span style='font-size:11px'>Reviews</span>", showarrow=False, font=dict(size=20, color=NAVY))
        st.plotly_chart(chart_layout(fig, 330), use_container_width=True)

    with right:
        if filtered["review_date"].notna().any():
            trend = filtered.dropna(subset=["review_date"]).copy()
            trend["Month"] = trend["review_date"].dt.to_period("M").astype(str)
            trend_data = trend.groupby(["Month", "sentiment"]).size().reset_index(name="Reviews")
            fig = px.line(trend_data, x="Month", y="Reviews", color="sentiment", markers=True, color_discrete_map=COLORS)
            st.plotly_chart(chart_layout(fig, 330), use_container_width=True)
        else:
            by_category = filtered.groupby(["category", "sentiment"]).size().reset_index(name="Reviews")
            fig = px.bar(by_category, x="category", y="Reviews", color="sentiment", barmode="stack", color_discrete_map=COLORS)
            st.plotly_chart(chart_layout(fig, 330), use_container_width=True)

    st.markdown('<div class="section-title">Experience drivers</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        aspect_data = filtered.groupby(["aspect", "sentiment"]).size().reset_index(name="Reviews")
        fig = px.bar(aspect_data, x="aspect", y="Reviews", color="sentiment", barmode="stack", color_discrete_map=COLORS)
        st.plotly_chart(chart_layout(fig, 320), use_container_width=True)
    with b:
        topic_data = filtered["topic"].value_counts().reset_index()
        topic_data.columns = ["Topic", "Reviews"]
        fig = px.bar(topic_data.sort_values("Reviews"), x="Reviews", y="Topic", orientation="h", color="Reviews", color_continuous_scale=["#C9D8E8", "#167F83"])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart_layout(fig, 320), use_container_width=True)

    st.markdown('<div class="section-title">Latest review signals</div>', unsafe_allow_html=True)
    latest = filtered.sort_values("review_date", ascending=False, na_position="last").head(8)
    display_cols = ["review_id", "review_date", "category", "rating", "sentiment", "aspect", "review_text"]
    st.dataframe(latest[display_cols], use_container_width=True, hide_index=True)

# ------------------------------ Sentiment Explorer ------------------------------
elif page == "Sentiment Explorer":
    header("Sentiment Explorer", "Inspect how customer sentiment is distributed and where negative experiences concentrate.")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("POSITIVE", f"{positive_count:,}", "Positive reviews")
    with c2:
        metric_card("NEUTRAL", f"{neutral_count:,}", "Neutral reviews")
    with c3:
        metric_card("NEGATIVE", f"{negative_count:,}", "Negative reviews")

    st.write("")
    a, b = st.columns(2)
    with a:
        sentiment_rating = filtered.dropna(subset=["rating"])
        if not sentiment_rating.empty:
            fig = px.box(sentiment_rating, x="sentiment", y="rating", color="sentiment", color_discrete_map=COLORS, points="outliers")
            st.plotly_chart(chart_layout(fig, 350), use_container_width=True)
        else:
            st.info("No rating column found in the current dataset.")
    with b:
        by_cat = filtered.groupby(["category", "sentiment"]).size().reset_index(name="reviews")
        fig = px.bar(by_cat, x="category", y="reviews", color="sentiment", barmode="group", color_discrete_map=COLORS)
        st.plotly_chart(chart_layout(fig, 350), use_container_width=True)

    st.markdown("**Sentiment distribution by review rating**")
    if filtered["rating"].notna().any():
        rating_sent = filtered.dropna(subset=["rating"]).groupby(["rating", "sentiment"]).size().reset_index(name="reviews")
        fig = px.bar(rating_sent, x="rating", y="reviews", color="sentiment", barmode="stack", color_discrete_map=COLORS)
        st.plotly_chart(chart_layout(fig, 320), use_container_width=True)
    st.caption("Sentiment is a model estimate. Use review text and rating together when making customer-impact decisions.")

# ------------------------------ Aspect & Topic Analysis ------------------------------
elif page == "Aspect & Topic Analysis":
    header("Aspect & Topic Analysis", "Find recurring themes across product quality, delivery, pricing, usability and service.")
    aspect_counts = filtered.groupby(["aspect", "sentiment"]).size().reset_index(name="reviews")
    topic_counts = filtered["topic"].value_counts().reset_index()
    topic_counts.columns = ["Topic", "Reviews"]

    a, b = st.columns(2)
    with a:
        fig = px.bar(aspect_counts, x="aspect", y="reviews", color="sentiment", barmode="stack", color_discrete_map=COLORS)
        st.plotly_chart(chart_layout(fig, 360), use_container_width=True)
    with b:
        fig = px.bar(topic_counts.sort_values("Reviews"), x="Reviews", y="Topic", orientation="h", color="Reviews", color_continuous_scale=["#C9D8E8", "#167F83"])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

    st.markdown("**Aspect-level sentiment matrix**")
    matrix = filtered.pivot_table(index="aspect", columns="sentiment", values="review_id", aggfunc="count", fill_value=0)
    for col in sentiment_options:
        if col not in matrix.columns:
            matrix[col] = 0
    matrix = matrix[sentiment_options]
    st.dataframe(matrix, use_container_width=True)

    focus = st.selectbox("Explore an aspect", sorted(filtered["aspect"].unique()))
    subset = filtered[filtered["aspect"] == focus].sort_values("confidence", ascending=False).head(20)
    st.markdown(f"**Representative reviews — {focus}**")
    st.dataframe(subset[["sentiment", "rating", "topic", "review_text"]], use_container_width=True, hide_index=True)
    st.caption("Aspect and topic labels are transparent keyword-based indicators, not a fully trained aspect-based sentiment model.")

# ------------------------------ Review Intelligence ------------------------------
elif page == "Review Intelligence":
    header("Review Intelligence", "Search, inspect and export individual customer comments with model-estimated sentiment.")
    q = st.text_input("Search review text", placeholder="Search for delivery, quality, refund, packaging...")
    sentiment_filter = st.selectbox("Sentiment focus", ["All", "Positive", "Neutral", "Negative"])
    result = filtered.copy()

    if q.strip():
        result = result[result["review_text"].str.contains(re.escape(q.strip()), case=False, na=False)]
    if sentiment_filter != "All":
        result = result[result["sentiment"] == sentiment_filter]

    st.caption(f"{len(result):,} matching reviews")
    st.dataframe(
        result[["review_id", "review_date", "category", "product", "rating", "sentiment", "confidence", "aspect", "topic", "review_text"]],
        use_container_width=True, hide_index=True, height=480,
    )

    if not result.empty:
        selected_id = st.selectbox("Open a review", result["review_id"].astype(str).tolist())
        selected = result[result["review_id"].astype(str) == selected_id].iloc[0]
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f"**Review {selected_id}**")
        st.write(selected["review_text"])
        st.write(f"**Sentiment:** {selected['sentiment']}  |  **Aspect:** {selected['aspect']}  |  **Topic:** {selected['topic']}")
        if pd.notna(selected["confidence"]):
            st.progress(float(np.clip(selected["confidence"], 0, 1)), text=f"Model confidence: {selected['confidence']:.1%}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.download_button(
        "Download filtered reviews (CSV)",
        result.to_csv(index=False).encode("utf-8-sig"),
        "reviewiq_filtered_reviews.csv",
        "text/csv",
    )

# ------------------------------ Power BI Export ------------------------------
elif page == "Power BI Export":
    header("Power BI Export", "Prepare a clean, analysis-ready dataset for your Power BI customer experience report.")
    export_cols = ["review_id", "review_date", "category", "product", "rating", "review_text", "sentiment", "confidence", "aspect", "topic", "word_count"]
    export_df = filtered[export_cols].copy()
    st.markdown("**Export preview**")
    st.dataframe(export_df.head(15), use_container_width=True, hide_index=True)

    st.download_button(
        "⬇ Download Power BI dataset",
        export_df.to_csv(index=False).encode("utf-8-sig"),
        "ReviewIQ_PowerBI_Analysis.csv",
        "text/csv",
        type="primary",
    )

    st.markdown("### Suggested Power BI report pages")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown('<div class="panel"><b>01 · Executive Summary</b><p>Total reviews, positive %, negative %, average rating, sentiment mix and monthly trend.</p></div>', unsafe_allow_html=True)
    with p2:
        st.markdown('<div class="panel"><b>02 · Product Experience</b><p>Category performance, aspect sentiment, topic volume and rating comparisons.</p></div>', unsafe_allow_html=True)
    with p3:
        st.markdown('<div class="panel"><b>03 · Review Explorer</b><p>Review-level table with category, sentiment, rating, aspect and topic slicers.</p></div>', unsafe_allow_html=True)

    st.info("Import the downloaded CSV into Power BI Desktop. DAX measures and a page-by-page layout are documented in powerbi/DAX_MEASURES.md and powerbi/REPORT_BLUEPRINT.md.")

# ------------------------------ About ------------------------------
else:
    header("About ReviewIQ", "An end-to-end customer feedback analytics portfolio project.")
    st.markdown("""
    ### What this application does
    - Consolidates customer review records into an interactive analytics workspace.
    - Estimates Positive, Neutral and Negative sentiment using a TF-IDF + Logistic Regression baseline when labelled training examples are available.
    - Surfaces recurring aspects and topics using transparent keyword rules.
    - Supports CSV upload, review-level exploration and Power BI export.

    ### Technology
    **Python · Pandas · Scikit-learn · Streamlit · Plotly · Power BI**

    ### Methodology and responsible interpretation
    The included labelled examples and review data are synthetic demonstration data. Model performance on this small sample is not evidence of production accuracy. Sentiment predictions are estimates; aspect and topic labels are keyword-based directional signals. Validate the model on representative, human-labelled business data before operational use.
    """)

st.divider()
st.caption("ReviewIQ · AI Customer Review Analyzer | Portfolio demonstration · Synthetic sample data")
