# Deep Learning-based Spotify App Review Sentiment Analysis and User Experience Dashboard

## Project Background

This project builds an end-to-end sentiment analysis and user experience analytics pipeline for Spotify app reviews from Indonesia on the Google Play Store. It is designed for a CPU-only environment and focuses on practical NLP modeling, model comparison, and Tableau dashboard storytelling.

The project uses review text to classify user sentiment and preserves app review metadata for dashboard analysis. The final outputs support both model evaluation and product experience insights such as rating distribution, monthly sentiment trends, version-level negative review rates, and recurring complaint keywords.

## Dataset

The raw dataset should be placed at:

```text
data/raw/reviews_raw.csv
```

Expected raw columns:

| Column | Description | Usage |
|---|---|---|
| `Nama User` | Anonymized reviewer placeholder | Retained for schema compatibility |
| `Ulasan` | Indonesian review text | Mapped to `review_text` and used as model input |
| `Rating` | Google Play rating from 1 to 5 | Used to generate sentiment label; Tableau analysis only |
| `Tanggal` | Review date | Tableau analysis only |
| `Likes` | Number of likes on the review | Tableau analysis only |
| `Versi App` | Spotify app version | Tableau analysis only; missing values filled as `Unknown` |

Engineered columns:

| Column | Description |
|---|---|
| `review_text` | Text copied from `Ulasan` |
| `cleaned_text` | Cleaned Indonesian review text |
| `sentiment` | Sentiment label generated from `Rating` |
| `year_month` | Month extracted from `Tanggal` for trend analysis |

## Sentiment Labeling

Sentiment is generated from `Rating`:

- `1-2` -> `Negative`
- `3` -> `Neutral`
- `4-5` -> `Positive`

## Data Privacy

Reviewer names are replaced with the generic label `Pengguna Google` in the released datasets and preprocessing pipeline. Review text, ratings, sentiment labels, split membership, and model metrics are unchanged. Raw source data is not included in this repository.

The standalone Tableau workbooks use repository-relative data paths. If Tableau asks to reconnect a data source, select the matching CSV in `data/tableau/`.

## Data Leakage Policy

The sentiment models only use `cleaned_text` or `review_text` as input. They do not use metadata or outcome fields as model features.

The following fields are preserved for Tableau analysis only and are not used as model inputs:

- `Rating`
- `Likes`
- `Tanggal`
- `Versi App`
- `year_month`
- `Nama User`

This prevents the model from learning sentiment directly from rating, time, engagement, or app version metadata.

## Text Preprocessing

The preprocessing pipeline:

- Maps `Ulasan` to `review_text`
- Cleans Indonesian review text by removing URLs, emoji, corrupted characters, and extra symbols
- Keeps common Latin letters and spaces
- Fills missing `Versi App` values with `Unknown`
- Extracts `year_month` from `Tanggal`
- Generates `sentiment` from `Rating`
- Uses stratified sampling up to 10,000 rows
- Splits the data into train, validation, and test sets

## Model Design

### Baseline: TF-IDF + Logistic Regression

The baseline model uses TF-IDF features from `cleaned_text`, followed by a Logistic Regression classifier.

Purpose:

- Provide a fast CPU-friendly benchmark
- Establish a traditional NLP baseline
- Support keyword-based model interpretation

### Deep Learning Model: Embedding + BiLSTM

The deep learning model uses a lightweight CPU-friendly architecture:

```text
review_text
-> text cleaning
-> tokenization
-> padding
-> embedding layer
-> bidirectional LSTM
-> dropout
-> dense softmax classifier
```

Model parameters:

```text
max_words = 10000
max_len = 100
embedding_dim = 100
lstm_units = 64
batch_size = 32
epochs = 5
```

TextCNN can be used as an alternative if faster CPU training is needed.

## Model Results and Findings

The TF-IDF + Logistic Regression baseline achieved the best test set performance:

| Model | Test Accuracy | Test Macro F1 | Test Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.871 | 0.590 | 0.860 |
| Embedding + BiLSTM | 0.787 | 0.568 | 0.816 |

The results show that the traditional TF-IDF baseline outperformed the lightweight BiLSTM model on this dataset.

Key reasons:

- Many Spotify reviews are short and keyword-driven, with strong sentiment signals from words such as `bagus`, `iklan`, `premium`, and `lagu`.
- The dataset is imbalanced, with `Positive` reviews being much more common than `Neutral` reviews.
- The CPU-friendly BiLSTM uses lightweight parameters and limited sampled data, making it more sensitive to class imbalance and short-text sparsity.

The value of this project is not only in achieving the highest accuracy. It demonstrates a complete NLP workflow, including data preprocessing, leakage-aware modeling, baseline and deep learning comparison, data quality checks, keyword insight extraction, and Tableau-ready user experience analytics.

## Tableau Dashboard Design

The final Tableau dashboard will use CSV files exported to:

```text
data/tableau/
```

Generated output files:

- `sentiment_predictions.csv`
- `bilstm_sentiment_predictions.csv`
- `model_metrics.csv`
- `confusion_matrix.csv`
- `keyword_summary.csv`
- `dashboard_summary.csv`
- `app_version_summary.csv`
- `monthly_sentiment_summary.csv`

## Dashboard Preview

![Spotify Tableau Dashboard](reports/figures/spotify_dashboard.png)

The Tableau dashboard presents rating distribution, monthly sentiment trend, model performance comparison, app version negative review rate, and top negative keywords for Spotify app user experience analysis.

The final Tableau dashboard includes:

- Rating distribution by sentiment
- Monthly sentiment trend
- Test accuracy by model
- Negative review rate by app version
- Top negative keywords

Important Indonesian Spotify complaint keywords to monitor:

- `iklan`
- `premium`
- `lirik`
- `lagu`
- `bayar`
- `ngelag`

## Workflow

1. Place raw Spotify review data at `data/raw/reviews_raw.csv`
2. Run data preprocessing
3. Train TF-IDF + Logistic Regression baseline
4. Train lightweight Embedding + BiLSTM model
5. Evaluate model performance
6. Export Tableau-ready CSV files
7. Build Tableau dashboard
