# Tableau Dashboard Guide

## CSV Files to Import

Import the following CSV files from `data/tableau/`:

| CSV | Purpose |
|---|---|
| `sentiment_predictions.csv` | TF-IDF baseline review-level predictions with metadata |
| `bilstm_sentiment_predictions.csv` | BiLSTM review-level predictions with metadata |
| `model_metrics.csv` | Validation and test metrics for model comparison |
| `confusion_matrix.csv` | Confusion matrix records for each model and split |
| `keyword_summary.csv` | Top keywords by sentiment with frequency and TF-IDF score |
| `dashboard_summary.csv` | Overall KPI summary |
| `app_version_summary.csv` | Sentiment and rating summary by app version |
| `monthly_sentiment_summary.csv` | Monthly sentiment trend summary |

## Dashboard 1: Executive Overview

Goal: show the overall Spotify review health and high-level user sentiment.

### KPI Cards

Source: `dashboard_summary.csv`

Fields:

- `metric_name`
- `metric_value`
- `segment_type`
- `segment_value`

Charts:

- Total Reviews
- Positive Rate
- Neutral Rate
- Negative Rate
- Average Rating
- Average Likes
- Date Min / Date Max

### Sentiment Distribution

Source: `monthly_sentiment_summary.csv` or `sentiment_predictions.csv`

Fields:

- `positive_count`
- `neutral_count`
- `negative_count`
- `sentiment`
- `true_sentiment`

Recommended chart:

- Donut chart or stacked bar chart for positive / neutral / negative share.

### Rating Distribution

Source: `sentiment_predictions.csv`

Fields:

- `Rating`
- `true_sentiment`

Recommended chart:

- Bar chart showing review count by `Rating`.
- Color by `true_sentiment`.

## Dashboard 2: Model Performance

Goal: compare the traditional baseline with the lightweight deep learning model.

### Model Metrics Comparison

Source: `model_metrics.csv`

Fields:

- `model_name`
- `split`
- `accuracy`
- `precision_macro`
- `recall_macro`
- `f1_macro`
- `precision_weighted`
- `recall_weighted`
- `f1_weighted`

Recommended charts:

- Bar chart comparing test `accuracy` by `model_name`.
- Bar chart comparing test `f1_macro` by `model_name`.
- Bar chart comparing test `f1_weighted` by `model_name`.

Filter:

- `split = test`

### Confusion Matrix

Source: `confusion_matrix.csv`

Fields:

- `model_name`
- `split`
- `true_sentiment`
- `predicted_sentiment`
- `count`
- `percentage`

Recommended chart:

- Heatmap with `true_sentiment` on rows and `predicted_sentiment` on columns.
- Color by `count` or `percentage`.
- Filter by `model_name` and `split`.

### Model Result Note

Source: manual dashboard text box or `model_metrics.csv`

Summary:

- TF-IDF + Logistic Regression achieved the stronger test performance.
- BiLSTM is retained to demonstrate a CPU-friendly deep learning benchmark.

## Dashboard 3: User Experience Insights

Goal: analyze Spotify product and user experience signals.

### Monthly Sentiment Trend

Source: `monthly_sentiment_summary.csv`

Fields:

- `year_month`
- `positive_rate`
- `neutral_rate`
- `negative_rate`
- `total_reviews`

Recommended chart:

- Line chart with `year_month` on columns.
- Plot `positive_rate`, `neutral_rate`, and `negative_rate`.
- Add `total_reviews` as tooltip.

### App Version Negative Review Rate

Source: `app_version_summary.csv`

Fields:

- `Versi App`
- `total_reviews`
- `negative_count`
- `negative_rate`
- `average_rating`

Recommended chart:

- Horizontal bar chart sorted by `negative_rate`.
- Filter out low-volume app versions using `total_reviews`.
- Keep `Unknown` as its own segment.

### Average Rating by App Version

Source: `app_version_summary.csv`

Fields:

- `Versi App`
- `average_rating`
- `total_reviews`

Recommended chart:

- Bar chart or dot plot.
- Use `total_reviews` as size or tooltip.

### Likes by Sentiment

Source: `sentiment_predictions.csv`

Fields:

- `Likes`
- `true_sentiment`
- `Rating`

Recommended chart:

- Box plot or bar chart showing average likes by sentiment.

## Dashboard 4: Keyword & Review Explorer

Goal: identify recurring review themes and inspect individual comments.

### Top Keywords by Sentiment

Source: `keyword_summary.csv`

Fields:

- `sentiment`
- `keyword`
- `frequency`
- `tfidf_score`
- `model_source`

Recommended charts:

- Bar chart of top keywords by `frequency`.
- Bar chart of top keywords by `tfidf_score`.
- Filter by `sentiment`.

Suggested negative review keywords to highlight:

- `iklan`
- `premium`
- `lirik`
- `lagu`
- `bayar`
- `mahal`
- `download`
- `bug`
- `error`
- `update`
- `playlist`
- `shuffle`
- `pelit`
- `kikir`
- `gabisa`
- `masuk`
- `putar`

### Review-Level Explorer

Source: `sentiment_predictions.csv` or `bilstm_sentiment_predictions.csv`

Fields:

- `Nama User`
- `review_text`
- `cleaned_text`
- `Rating`
- `Tanggal`
- `Likes`
- `Versi App`
- `year_month`
- `true_sentiment`
- `predicted_sentiment`
- `prediction_confidence`
- `model_name`

Recommended chart:

- Text table with filters for sentiment, app version, rating, and month.
- Add `prediction_confidence` to tooltip.

## Calculated Fields

Create these calculated fields in Tableau as needed.

### Negative Review Flag

```text
IF [true_sentiment] = "Negative" THEN 1 ELSE 0 END
```

### Positive Review Flag

```text
IF [true_sentiment] = "Positive" THEN 1 ELSE 0 END
```

### Neutral Review Flag

```text
IF [true_sentiment] = "Neutral" THEN 1 ELSE 0 END
```

### Prediction Correct Flag

```text
IF [true_sentiment] = [predicted_sentiment] THEN 1 ELSE 0 END
```

### Model Accuracy

```text
AVG([Prediction Correct Flag])
```

### App Version Display

```text
IF ISNULL([Versi App]) OR TRIM([Versi App]) = "" THEN "Unknown" ELSE [Versi App] END
```

### Rating Group

```text
IF [Rating] <= 2 THEN "Low Rating"
ELSEIF [Rating] = 3 THEN "Neutral Rating"
ELSE "High Rating"
END
```

### High Confidence Prediction

```text
IF [prediction_confidence] >= 0.8 THEN "High"
ELSEIF [prediction_confidence] >= 0.6 THEN "Medium"
ELSE "Low"
END
```

## Dashboard Insights Summary

The Spotify Indonesia review dataset is highly skewed toward positive reviews, while neutral reviews are relatively underrepresented. The TF-IDF + Logistic Regression baseline outperformed the lightweight BiLSTM model, suggesting that many reviews are short and keyword-driven. Positive reviews are dominated by simple satisfaction terms such as `bagus`, `mantap`, and `keren`, while negative and neutral reviews highlight user experience pain points around `iklan`, `premium`, `lirik`, `download`, `playlist`, and playback limitations. The dashboard should emphasize both model performance and product insights, showing how sentiment changes over time, which app versions have higher negative review rates, and which complaint keywords are most associated with poor user experience.
