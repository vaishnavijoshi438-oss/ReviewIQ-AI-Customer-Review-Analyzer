# 💬 ReviewIQ – AI Customer Review Intelligence System

<p align="center">
  **An End-to-End NLP + Streamlit + Power BI Customer Feedback Analytics Project**
</p>

<p align="center">
  **Live Streamlit Demo:** Add your deployed app URL here after deployment
</p>

---

## Overview

ReviewIQ analyzes customer review text and converts unstructured feedback into structured business intelligence. It classifies review sentiment, identifies keyword-based emotion signals, detects feedback aspects and topics, and exports an analysis-ready dataset for Power BI.

The project is designed as a portfolio demonstration of an end-to-end analytics workflow: data preparation → NLP classification → business analysis → interactive application → Power BI reporting.

> **Data transparency:** Included records are synthetic demonstration data, not actual customer feedback. The included sentiment model is trained on a small set of labelled example phrases and is intended for learning and demonstration, not production decisions.

## Core Features

- Positive, Negative and Neutral sentiment classification using TF-IDF + Logistic Regression
- Sentiment confidence scores
- Keyword-based emotion signals
- Aspect analysis: Product Quality, Price & Value, Delivery, Customer Service, Ease of Use
- Topic grouping for product performance, delivery, pricing, support and usability
- Streamlit executive dashboard and interactive filters
- CSV upload for analyzing user-provided reviews
- CSV exports for Power BI
- Power BI report blueprint and DAX measures

## Application Modules

1. **Executive Overview** – Review KPIs, sentiment mix, monthly trend and category performance
2. **Sentiment Explorer** – Review-level sentiment and confidence
3. **Aspect & Topic Analysis** – Main customer feedback themes
4. **Review Analyzer** – Upload a CSV containing `review_text`
5. **Power BI Export** – Download analyzed data for Power BI

## Technology Stack

Python, Pandas, Scikit-learn, TF-IDF, Logistic Regression, Streamlit, Plotly, Power BI, DAX, Git and GitHub.

## Project Structure

```text
ReviewIQ-AI-Customer-Review-Analyzer/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   ├── sample_reviews.csv
│   ├── training_examples.csv
│   └── DATA_DICTIONARY.md
├── src/
│   ├── analyzer.py
│   └── generate_data.py
├── powerbi/
│   ├── DAX_MEASURES.md
│   └── REPORT_BLUEPRINT.md
├── models/
│   └── sentiment_model.joblib  (created on first run)
└── reports/
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/vaishnavijoshi438-oss/ReviewIQ-AI-Customer-Review-Analyzer.git
cd ReviewIQ-AI-Customer-Review-Analyzer
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Generate the synthetic demo dataset

```bash
python src/generate_data.py
```

### 5. Launch the application

```bash
streamlit run app.py
```

The sentiment model is trained and saved automatically on the first application run.

## Analyze Your Own Reviews

Upload a CSV with a required `review_text` column. Optional useful columns include:

- `review_id`
- `review_date`
- `product`
- `category`
- `rating`
- `region`
- `channel`

The app adds sentiment, confidence, emotion, aspect, topic and review length fields.

## Power BI Integration

1. Open the Streamlit application.
2. Go to **Power BI Export**.
3. Download `ReviewIQ_PowerBI_Analysis.csv`.
4. In Power BI Desktop, select **Get Data → Text/CSV**.
5. Import the CSV and rename the table to `ReviewAnalysis`.
6. Use `powerbi/DAX_MEASURES.md` and `powerbi/REPORT_BLUEPRINT.md` to build the report.

## Methodology

### Sentiment classifier
- Text vectorization: TF-IDF with unigrams and bigrams
- Classifier: Logistic Regression
- Labels: Positive, Negative, Neutral

### Explainable keyword signals
Aspect, topic and emotion tags use explicit keyword dictionaries in `src/analyzer.py`. These are directional text signals and may miss context, negation, sarcasm or overlapping aspects.

### Evaluation considerations
The included labelled examples are small and synthetic. Do not present demo model performance as validated business accuracy. For a credible evaluation, create a larger independently labelled dataset and report a stratified holdout evaluation, per-class precision/recall/F1 and a confusion matrix.

## Limitations & Responsible Use

- Synthetic data is used for demonstration.
- The baseline classifier may not generalize to every domain, language, slang or sarcasm.
- Confidence is a model probability, not a guarantee of correctness.
- Emotion, aspect and topic tags are keyword-based heuristics.
- Human review is recommended before business or customer-impacting decisions.

## Future Enhancements

- Larger domain-specific labelled datasets
- Model comparison and cross-validation
- Aspect-based sentiment classification
- Multilingual sentiment support
- Explainability and error analysis
- Human-in-the-loop review correction
- Automated refresh of Power BI datasets

## Author

**Vaishnavi Joshi**  
B.Sc. Data Science | Aspiring Data Analyst

- GitHub: https://github.com/vaishnavijoshi438-oss
- LinkedIn: https://www.linkedin.com/in/vaishnavi-j1

---

<p align="center"><b>ReviewIQ – Turning Customer Voice into Business Intelligence.</b></p>
## 🚀 Live Demo

Experience the live ReviewIQ application:

🔗 https://reviewiq-ai-customer-review-analyzer-ceezxqfsck5vxgwbskbuui.streamlit.app/