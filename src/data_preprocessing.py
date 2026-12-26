import re

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    CLEANED_TEXT_COLUMN,
    LABEL_COLUMN,
    MAX_SAMPLE_SIZE,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_APP_VERSION_COLUMN,
    RAW_DATA_PATH,
    RAW_DATE_COLUMN,
    RAW_RATING_COLUMN,
    RAW_TEXT_COLUMN,
    RAW_USER_COLUMN,
    REQUIRED_RAW_COLUMNS,
    TEST_SIZE,
    TEXT_COLUMN,
    VALIDATION_SIZE,
    YEAR_MONTH_COLUMN,
)


CSV_ENCODINGS = ["utf-8", "utf-8-sig", "cp1252", "latin1", "ISO-8859-1"]

INDONESIAN_MONTHS = {
    "januari": "january",
    "februari": "february",
    "maret": "march",
    "april": "april",
    "mei": "may",
    "juni": "june",
    "juli": "july",
    "agustus": "august",
    "september": "september",
    "oktober": "october",
    "november": "november",
    "desember": "december",
}


def read_csv_with_fallback(file_path):
    last_error = None

    for encoding in CSV_ENCODINGS:
        try:
            df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
            print(f"Loaded CSV using encoding: {encoding}")
            return df
        except UnicodeDecodeError as error:
            last_error = error

    for encoding in CSV_ENCODINGS:
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                encoding_errors="replace",
                low_memory=False,
            )
            print(f"Loaded CSV using encoding: {encoding} with encoding_errors='replace'")
            return df
        except TypeError:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                errors="replace",
                low_memory=False,
            )
            print(f"Loaded CSV using encoding: {encoding} with errors='replace'")
            return df
        except UnicodeDecodeError as error:
            last_error = error

    raise UnicodeDecodeError(
        last_error.encoding,
        last_error.object,
        last_error.start,
        last_error.end,
        last_error.reason,
    )


def validate_columns(df):
    missing_columns = [column for column in REQUIRED_RAW_COLUMNS if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Missing required columns: {missing_text}")


def clean_text(text):
    """Clean Indonesian review text while keeping common Latin letters and spaces."""
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sentiment_from_rating(value):
    rating = pd.to_numeric(value, errors="coerce")
    if pd.isna(rating):
        return None
    if rating <= 2:
        return "Negative"
    if rating == 3:
        return "Neutral"
    if rating >= 4:
        return "Positive"
    return None


def normalize_indonesian_date_text(value):
    if pd.isna(value):
        return value

    date_text = str(value).strip().lower()
    for indonesian_month, english_month in INDONESIAN_MONTHS.items():
        date_text = re.sub(rf"\b{indonesian_month}\b", english_month, date_text)
    return date_text


def extract_year_month(date_series):
    normalized_dates = date_series.apply(normalize_indonesian_date_text)
    parsed_dates = pd.to_datetime(
        normalized_dates,
        format="%Y/%m/%d %H:%M",
        errors="coerce",
    )
    return parsed_dates.dt.to_period("M").astype(str).replace("NaT", "Unknown")


def print_sentiment_counts(df, title):
    print(title)
    print(df[LABEL_COLUMN].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0))


def stratified_sample(df, sample_size):
    if len(df) <= sample_size:
        return df

    class_counts = df[LABEL_COLUMN].value_counts()
    if df[LABEL_COLUMN].nunique() > 1 and class_counts.min() >= 2:
        sampled_df, _ = train_test_split(
            df,
            train_size=sample_size,
            random_state=RANDOM_SEED,
            stratify=df[LABEL_COLUMN],
        )
        return sampled_df

    return df.sample(n=sample_size, random_state=RANDOM_SEED)


def load_and_clean_data():
    df = read_csv_with_fallback(RAW_DATA_PATH)
    print(f"Raw data rows: {len(df)}")

    validate_columns(df)
    df = df[REQUIRED_RAW_COLUMNS].copy()

    df[RAW_APP_VERSION_COLUMN] = df[RAW_APP_VERSION_COLUMN].fillna("Unknown")
    df[TEXT_COLUMN] = df[RAW_TEXT_COLUMN]
    df[CLEANED_TEXT_COLUMN] = df[RAW_TEXT_COLUMN].apply(clean_text)
    df[LABEL_COLUMN] = df[RAW_RATING_COLUMN].apply(sentiment_from_rating)
    df[YEAR_MONTH_COLUMN] = extract_year_month(df[RAW_DATE_COLUMN])

    df = df[df[CLEANED_TEXT_COLUMN].str.len() > 0]
    print(f"Rows after removing empty reviews: {len(df)}")

    df = df[df[LABEL_COLUMN].notna()]
    print_sentiment_counts(df, "Sentiment class counts after rating mapping:")

    df = df.drop_duplicates()
    print(f"Rows after removing duplicate rows: {len(df)}")

    df = stratified_sample(df, MAX_SAMPLE_SIZE)
    print_sentiment_counts(df, "Final sentiment class counts after sampling:")

    # Remove reviewer identifiers before saving or splitting the public dataset.
    df[RAW_USER_COLUMN] = "Pengguna Google"

    return df.reset_index(drop=True)


def split_data(df):
    preferred_labels = ["Positive", "Neutral", "Negative"]
    df = df[df[LABEL_COLUMN].isin(preferred_labels)].copy()

    class_counts = df[LABEL_COLUMN].value_counts()
    rare_classes = class_counts[class_counts < 2].index.tolist()

    if rare_classes:
        df = df[~df[LABEL_COLUMN].isin(rare_classes)].copy()
        print(f"Removed sentiment classes with fewer than 2 rows: {rare_classes}")
        class_counts = df[LABEL_COLUMN].value_counts()

    use_stratify = df[LABEL_COLUMN].nunique() > 1 and class_counts.min() >= 2
    stratify_labels = df[LABEL_COLUMN] if use_stratify else None

    train_df, temp_df = train_test_split(
        df,
        test_size=VALIDATION_SIZE + TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=stratify_labels,
    )

    temp_class_counts = temp_df[LABEL_COLUMN].value_counts()
    use_temp_stratify = temp_df[LABEL_COLUMN].nunique() > 1 and temp_class_counts.min() >= 2
    temp_stratify = temp_df[LABEL_COLUMN] if use_temp_stratify else None
    validation_ratio = VALIDATION_SIZE / (VALIDATION_SIZE + TEST_SIZE)

    validation_df, test_df = train_test_split(
        temp_df,
        test_size=1 - validation_ratio,
        random_state=RANDOM_SEED,
        stratify=temp_stratify,
    )

    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def save_processed_data(cleaned_df, train_df, validation_df, test_df):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(PROCESSED_DATA_DIR / "reviews_cleaned.csv", index=False)
    train_df.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    validation_df.to_csv(PROCESSED_DATA_DIR / "validation.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)


def main():
    cleaned_df = load_and_clean_data()
    train_df, validation_df, test_df = split_data(cleaned_df)
    save_processed_data(cleaned_df, train_df, validation_df, test_df)


if __name__ == "__main__":
    main()
