import pandas as pd

from config import (
    CLEANED_TEXT_COLUMN,
    LABEL_COLUMN,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_APP_VERSION_COLUMN,
    RAW_DATE_COLUMN,
    RAW_RATING_COLUMN,
    RAW_TEXT_COLUMN,
    TEXT_COLUMN,
)


REPORT_PATH = PROJECT_ROOT / "reports" / "sanity_check_report.txt"
SPLIT_FILES = {
    "train": PROCESSED_DATA_DIR / "train.csv",
    "validation": PROCESSED_DATA_DIR / "validation.csv",
    "test": PROCESSED_DATA_DIR / "test.csv",
}


def get_text_column(df):
    if CLEANED_TEXT_COLUMN in df.columns:
        return CLEANED_TEXT_COLUMN
    return TEXT_COLUMN


def get_review_display_column(df):
    if RAW_TEXT_COLUMN in df.columns:
        return RAW_TEXT_COLUMN
    return TEXT_COLUMN


def load_splits():
    splits = {}
    for split_name, file_path in SPLIT_FILES.items():
        df = pd.read_csv(file_path, low_memory=False)
        df["split"] = split_name
        splits[split_name] = df
    return splits


def write_section(lines, title):
    lines.append("")
    lines.append("=" * 80)
    lines.append(title)
    lines.append("=" * 80)


def check_duplicate_texts(lines, splits):
    write_section(lines, "1. Duplicate cleaned_text Across Splits")

    text_sets = {}
    for split_name, df in splits.items():
        text_column = get_text_column(df)
        text_sets[split_name] = set(df[text_column].fillna("").astype(str))

    comparisons = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for left, right in comparisons:
        duplicates = text_sets[left].intersection(text_sets[right])
        lines.append(f"{left} vs {right}: {len(duplicates)} duplicated texts")
        for sample in list(duplicates)[:10]:
            lines.append(f"  - {sample[:250]}")


def check_sentiment_distribution(lines, combined_df):
    write_section(lines, "2. Sentiment Class Distribution")

    overall_counts = combined_df[LABEL_COLUMN].value_counts().reindex(
        ["Positive", "Neutral", "Negative"],
        fill_value=0,
    )
    lines.append("Overall:")
    lines.append(overall_counts.to_string())

    lines.append("")
    lines.append("By split:")
    split_counts = pd.crosstab(combined_df["split"], combined_df[LABEL_COLUMN])
    split_counts = split_counts.reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
    lines.append(split_counts.to_string())


def show_random_samples(lines, combined_df):
    write_section(lines, "3. Random Ulasan / review_text Samples by Sentiment")

    display_column = get_review_display_column(combined_df)

    for sentiment in ["Positive", "Neutral", "Negative"]:
        sentiment_df = combined_df[combined_df[LABEL_COLUMN] == sentiment]
        sample_size = min(10, len(sentiment_df))
        lines.append("")
        lines.append(f"{sentiment}: {len(sentiment_df)} rows, showing {sample_size} samples")

        if sample_size == 0:
            continue

        sampled = sentiment_df.sample(n=sample_size, random_state=42)
        for index, row in sampled.iterrows():
            review_text = row.get(display_column, row.get(TEXT_COLUMN, ""))
            lines.append(f"  - row_index={index}, split={row['split']}: {str(review_text)[:500]}")


def check_text_length(lines, combined_df):
    write_section(lines, "4. Text Length Distribution")

    text_column = get_text_column(combined_df)
    text_lengths = combined_df[text_column].fillna("").astype(str).str.split().str.len()
    char_lengths = combined_df[text_column].fillna("").astype(str).str.len()

    lines.append(f"Text column used: {text_column}")
    lines.append("")
    lines.append("Word count distribution:")
    lines.append(text_lengths.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).to_string())
    lines.append("")
    lines.append("Character count distribution:")
    lines.append(char_lengths.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).to_string())

    lines.append("")
    lines.append("Word count by sentiment:")
    length_df = combined_df[[LABEL_COLUMN]].copy()
    length_df["word_count"] = text_lengths
    lines.append(length_df.groupby(LABEL_COLUMN)["word_count"].describe().to_string())


def check_rating_relationship(lines, combined_df):
    write_section(lines, "5. Rating and Sentiment Relationship")

    if RAW_RATING_COLUMN not in combined_df.columns:
        lines.append(f"{RAW_RATING_COLUMN} column not found.")
        return

    rating_df = combined_df.copy()
    rating_df[RAW_RATING_COLUMN] = pd.to_numeric(rating_df[RAW_RATING_COLUMN], errors="coerce")

    lines.append("Rating summary by sentiment:")
    summary = rating_df.groupby(LABEL_COLUMN)[RAW_RATING_COLUMN].describe()
    lines.append(summary.to_string())

    lines.append("")
    lines.append("Rating count table by sentiment:")
    count_table = pd.crosstab(rating_df[RAW_RATING_COLUMN], rating_df[LABEL_COLUMN])
    count_table = count_table.reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
    lines.append(count_table.to_string())


def check_app_version_missing(lines, combined_df):
    write_section(lines, "6. Versi App Missing Ratio")

    if RAW_APP_VERSION_COLUMN not in combined_df.columns:
        lines.append(f"{RAW_APP_VERSION_COLUMN} column not found.")
        return

    version_series = combined_df[RAW_APP_VERSION_COLUMN].fillna("Unknown").astype(str).str.strip()
    missing_mask = version_series.eq("") | version_series.str.lower().eq("unknown")
    missing_count = int(missing_mask.sum())
    missing_ratio = missing_count / len(combined_df) if len(combined_df) else 0

    lines.append(f"Missing or Unknown count: {missing_count}")
    lines.append(f"Missing or Unknown ratio: {missing_ratio:.2%}")
    lines.append("")
    lines.append("Top app versions:")
    lines.append(version_series.replace("", "Unknown").value_counts().head(20).to_string())


def check_date_range(lines, combined_df):
    write_section(lines, "7. Tanggal Date Range")

    if RAW_DATE_COLUMN not in combined_df.columns:
        lines.append(f"{RAW_DATE_COLUMN} column not found.")
        return

    parsed_dates = pd.to_datetime(
        combined_df[RAW_DATE_COLUMN],
        format="%Y/%m/%d %H:%M",
        errors="coerce",
    )
    valid_dates = parsed_dates.dropna()

    lines.append(f"Valid parsed dates: {len(valid_dates)}")
    lines.append(f"Invalid parsed dates: {int(parsed_dates.isna().sum())}")

    if len(valid_dates) == 0:
        lines.append("No valid dates found.")
        return

    lines.append(f"Minimum date: {valid_dates.min()}")
    lines.append(f"Maximum date: {valid_dates.max()}")
    lines.append("")
    lines.append("Review count by year_month:")
    lines.append(valid_dates.dt.to_period("M").astype(str).value_counts().sort_index().to_string())


def main():
    splits = load_splits()
    combined_df = pd.concat(splits.values(), ignore_index=True)

    lines = [
        "Spotify App Review Sentiment Analysis - Sanity Check Report",
        f"Total rows checked: {len(combined_df)}",
    ]

    for split_name, df in splits.items():
        lines.append(f"{split_name}: {len(df)} rows")

    check_duplicate_texts(lines, splits)
    check_sentiment_distribution(lines, combined_df)
    show_random_samples(lines, combined_df)
    check_text_length(lines, combined_df)
    check_rating_relationship(lines, combined_df)
    check_app_version_missing(lines, combined_df)
    check_date_range(lines, combined_df)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
