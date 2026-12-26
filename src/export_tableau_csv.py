import pandas as pd

from config import (
    LABEL_COLUMN,
    PROCESSED_DATA_DIR,
    RAW_APP_VERSION_COLUMN,
    RAW_DATE_COLUMN,
    RAW_LIKES_COLUMN,
    RAW_RATING_COLUMN,
    TABLEAU_OUTPUT_DIR,
    YEAR_MONTH_COLUMN,
)


PREDICTIONS_INPUT_PATH = TABLEAU_OUTPUT_DIR / "sentiment_predictions.csv"
CLEANED_INPUT_PATH = PROCESSED_DATA_DIR / "reviews_cleaned.csv"
DASHBOARD_SUMMARY_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "dashboard_summary.csv"
APP_VERSION_SUMMARY_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "app_version_summary.csv"
MONTHLY_SUMMARY_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "monthly_sentiment_summary.csv"
SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]


def load_data():
    predictions_df = pd.read_csv(PREDICTIONS_INPUT_PATH, low_memory=False)
    cleaned_df = pd.read_csv(CLEANED_INPUT_PATH, low_memory=False)
    return predictions_df, cleaned_df


def prepare_business_data(df):
    df = df.copy()
    df[RAW_APP_VERSION_COLUMN] = df[RAW_APP_VERSION_COLUMN].fillna("Unknown")
    df[RAW_APP_VERSION_COLUMN] = df[RAW_APP_VERSION_COLUMN].astype(str).str.strip()
    df.loc[df[RAW_APP_VERSION_COLUMN].eq(""), RAW_APP_VERSION_COLUMN] = "Unknown"

    df[RAW_RATING_COLUMN] = pd.to_numeric(df[RAW_RATING_COLUMN], errors="coerce")
    df[RAW_LIKES_COLUMN] = pd.to_numeric(df[RAW_LIKES_COLUMN], errors="coerce")
    df[RAW_DATE_COLUMN] = pd.to_datetime(
        df[RAW_DATE_COLUMN],
        format="%Y/%m/%d %H:%M",
        errors="coerce",
    )

    if YEAR_MONTH_COLUMN not in df.columns:
        df[YEAR_MONTH_COLUMN] = df[RAW_DATE_COLUMN].dt.to_period("M").astype(str)

    df[YEAR_MONTH_COLUMN] = df[YEAR_MONTH_COLUMN].fillna("Unknown").astype(str)
    df.loc[df[YEAR_MONTH_COLUMN].eq("NaT"), YEAR_MONTH_COLUMN] = "Unknown"
    return df


def sentiment_counts_and_rates(df, sentiment_column):
    total_reviews = len(df)
    counts = df[sentiment_column].value_counts()

    result = {"total_reviews": total_reviews}
    for sentiment in SENTIMENT_ORDER:
        lower_sentiment = sentiment.lower()
        count = int(counts.get(sentiment, 0))
        result[f"{lower_sentiment}_count"] = count
        result[f"{lower_sentiment}_rate"] = count / total_reviews if total_reviews else 0

    return result


def add_dashboard_metric(rows, metric_name, metric_value, segment_type="All", segment_value="All"):
    rows.append(
        {
            "metric_name": metric_name,
            "metric_value": metric_value,
            "segment_type": segment_type,
            "segment_value": segment_value,
        }
    )


def build_dashboard_summary(cleaned_df, predictions_df):
    rows = []

    business_counts = sentiment_counts_and_rates(cleaned_df, LABEL_COLUMN)
    add_dashboard_metric(rows, "total_reviews", business_counts["total_reviews"])
    add_dashboard_metric(rows, "positive_rate", business_counts["positive_rate"])
    add_dashboard_metric(rows, "neutral_rate", business_counts["neutral_rate"])
    add_dashboard_metric(rows, "negative_rate", business_counts["negative_rate"])
    add_dashboard_metric(rows, "average_rating", cleaned_df[RAW_RATING_COLUMN].mean())
    add_dashboard_metric(rows, "average_likes", cleaned_df[RAW_LIKES_COLUMN].mean())
    add_dashboard_metric(rows, "date_min", cleaned_df[RAW_DATE_COLUMN].min())
    add_dashboard_metric(rows, "date_max", cleaned_df[RAW_DATE_COLUMN].max())

    if "predicted_sentiment" in predictions_df.columns:
        prediction_counts = sentiment_counts_and_rates(predictions_df, "predicted_sentiment")
        add_dashboard_metric(
            rows,
            "total_reviews",
            prediction_counts["total_reviews"],
            "model_prediction",
            "predicted_sentiment",
        )
        for sentiment in SENTIMENT_ORDER:
            metric_name = f"{sentiment.lower()}_rate"
            add_dashboard_metric(
                rows,
                metric_name,
                prediction_counts[metric_name],
                "model_prediction",
                "predicted_sentiment",
            )

    return pd.DataFrame(rows)


def build_segment_summary(df, group_column):
    rows = []

    for segment_value, segment_df in df.groupby(group_column, dropna=False):
        counts = sentiment_counts_and_rates(segment_df, LABEL_COLUMN)
        rows.append(
            {
                group_column: segment_value,
                "total_reviews": counts["total_reviews"],
                "positive_count": counts["positive_count"],
                "neutral_count": counts["neutral_count"],
                "negative_count": counts["negative_count"],
                "positive_rate": counts["positive_rate"],
                "neutral_rate": counts["neutral_rate"],
                "negative_rate": counts["negative_rate"],
                "average_rating": segment_df[RAW_RATING_COLUMN].mean(),
                "average_likes": segment_df[RAW_LIKES_COLUMN].mean(),
            }
        )

    return pd.DataFrame(rows)


def save_outputs(dashboard_summary, app_version_summary, monthly_summary):
    TABLEAU_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dashboard_summary.to_csv(DASHBOARD_SUMMARY_OUTPUT_PATH, index=False)
    app_version_summary.to_csv(APP_VERSION_SUMMARY_OUTPUT_PATH, index=False)
    monthly_summary.to_csv(MONTHLY_SUMMARY_OUTPUT_PATH, index=False)


def main():
    predictions_df, cleaned_df = load_data()
    predictions_df = prepare_business_data(predictions_df)
    cleaned_df = prepare_business_data(cleaned_df)

    dashboard_summary = build_dashboard_summary(cleaned_df, predictions_df)
    app_version_summary = build_segment_summary(cleaned_df, RAW_APP_VERSION_COLUMN)
    monthly_summary = build_segment_summary(cleaned_df, YEAR_MONTH_COLUMN)

    app_version_summary = app_version_summary.sort_values(
        ["total_reviews", RAW_APP_VERSION_COLUMN],
        ascending=[False, True],
    )
    monthly_summary = monthly_summary.sort_values(YEAR_MONTH_COLUMN)

    save_outputs(dashboard_summary, app_version_summary, monthly_summary)


if __name__ == "__main__":
    main()
