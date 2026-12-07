# Data Dictionary

## sample_reviews.csv
| Column | Description |
|---|---|
| review_id | Synthetic unique review identifier |
| review_date | Review date (YYYY-MM-DD) |
| product | Product name |
| category | Product category |
| rating | Synthetic star rating from 1 to 5 |
| review_text | Synthetic customer review text |
| verified_purchase | Yes/No demo field |
| channel | Website, Mobile App or Marketplace |
| region | Synthetic business region |

## training_examples.csv
| Column | Description |
|---|---|
| review_text | Labelled example sentence |
| sentiment | Positive, Negative or Neutral training label |

## Power BI output
The analyzed dataset contains all source fields plus:
- sentiment
- sentiment_confidence
- emotion
- aspect
- topic
- review_length
