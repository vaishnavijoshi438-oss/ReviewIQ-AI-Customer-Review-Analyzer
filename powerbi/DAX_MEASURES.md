# ReviewIQ – Power BI DAX Measures

Import `ReviewIQ_PowerBI_Analysis.csv` and rename the imported table to **ReviewAnalysis**.

```dax
Total Reviews =
COUNTROWS(ReviewAnalysis)

Positive Reviews =
CALCULATE(
    [Total Reviews],
    ReviewAnalysis[sentiment] = "Positive"
)

Negative Reviews =
CALCULATE(
    [Total Reviews],
    ReviewAnalysis[sentiment] = "Negative"
)

Neutral Reviews =
CALCULATE(
    [Total Reviews],
    ReviewAnalysis[sentiment] = "Neutral"
)

Positive Rate =
DIVIDE([Positive Reviews], [Total Reviews], 0)

Negative Rate =
DIVIDE([Negative Reviews], [Total Reviews], 0)

Average Rating =
AVERAGE(ReviewAnalysis[rating])

Average Model Confidence =
AVERAGE(ReviewAnalysis[sentiment_confidence])

Reviews This Month =
CALCULATE(
    [Total Reviews],
    DATESMTD(ReviewAnalysis[review_date])
)
```

Format Positive Rate and Negative Rate as percentages. Ensure `review_date` is typed as Date in Power Query. If Power BI imports it as text, convert it before using date intelligence.
