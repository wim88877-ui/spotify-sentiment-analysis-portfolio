import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from config import CLEANED_TEXT_COLUMN, LABEL_COLUMN, PROCESSED_DATA_DIR, TABLEAU_OUTPUT_DIR


INPUT_PATH = PROCESSED_DATA_DIR / "reviews_cleaned.csv"
OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "keyword_summary.csv"
MODEL_SOURCE = "TF-IDF + frequency"
TOP_N_PER_SENTIMENT = 50

STOPWORDS = {
    "yang",
    "dan",
    "di",
    "ke",
    "ini",
    "itu",
    "saya",
    "aku",
    "nya",
    "ga",
    "gak",
    "tidak",
    "ada",
    "bisa",
    "buat",
    "sama",
    "dengan",
    "untuk",
    "dari",
    "karena",
    "jadi",
    "kalau",
    "kalo",
    "kok",
    "dong",
    "aja",
    "saja",
    "lah",
    "pun",
    "para",
    "lagi",
    "lebih",
    "kurang",
    "sangat",
    "banget",
    "bgt",
    "aplikasi",
    "apk",
    "app",
    "spotify",
    "yg",
    "ya",
    "sih",
    "tapi",
    "juga",
    "udah",
    "sudah",
    "apa",
    "mau",
    "harus",
    "semua",
    "terus",
    "dulu",
    "sekarang",
    "padahal",
    "malah",
    "baru",
    "masa",
    "gw",
}

EXPERIENCE_KEYWORDS = {
    "iklan",
    "premium",
    "lirik",
    "lagu",
    "bayar",
    "mahal",
    "error",
    "bug",
    "ngelag",
    "shuffle",
    "download",
    "update",
    "playlist",
    "pelit",
    "kikir",
    "gabisa",
    "masuk",
    "putar",
}

SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]


def tokenize(text):
    if pd.isna(text):
        return []

    tokens = re.findall(r"\b[a-z]{2,}\b", str(text).lower())
    return [
        token
        for token in tokens
        if token not in STOPWORDS or token in EXPERIENCE_KEYWORDS
    ]


def identity_tokenizer(text):
    return tokenize(text)


def load_data():
    df = pd.read_csv(INPUT_PATH, low_memory=False)
    required_columns = [CLEANED_TEXT_COLUMN, LABEL_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Missing required columns: {missing_text}")

    df = df[df[CLEANED_TEXT_COLUMN].fillna("").astype(str).str.len() > 0].copy()
    df = df[df[LABEL_COLUMN].isin(SENTIMENT_ORDER)].copy()
    return df


def calculate_tfidf_scores(df):
    vectorizer = TfidfVectorizer(
        tokenizer=identity_tokenizer,
        token_pattern=None,
        lowercase=False,
        min_df=2,
        max_df=0.95,
        max_features=10000,
    )
    tfidf_matrix = vectorizer.fit_transform(df[CLEANED_TEXT_COLUMN].fillna(""))
    feature_names = vectorizer.get_feature_names_out()

    tfidf_by_sentiment = {}
    for sentiment in SENTIMENT_ORDER:
        sentiment_indices = df.index[df[LABEL_COLUMN] == sentiment].to_list()
        if not sentiment_indices:
            tfidf_by_sentiment[sentiment] = {}
            continue

        matrix_positions = [df.index.get_loc(index) for index in sentiment_indices]
        sentiment_scores = tfidf_matrix[matrix_positions].mean(axis=0).A1
        tfidf_by_sentiment[sentiment] = dict(zip(feature_names, sentiment_scores))

    return tfidf_by_sentiment


def calculate_frequency(tokens_by_sentiment):
    return {
        sentiment: Counter(tokens)
        for sentiment, tokens in tokens_by_sentiment.items()
    }


def build_keyword_summary(df):
    tokens_by_sentiment = {
        sentiment: []
        for sentiment in SENTIMENT_ORDER
    }

    for sentiment in SENTIMENT_ORDER:
        sentiment_text = df.loc[df[LABEL_COLUMN] == sentiment, CLEANED_TEXT_COLUMN].fillna("")
        for text in sentiment_text:
            tokens_by_sentiment[sentiment].extend(tokenize(text))

    frequency_by_sentiment = calculate_frequency(tokens_by_sentiment)
    tfidf_by_sentiment = calculate_tfidf_scores(df)

    rows = []
    for sentiment in SENTIMENT_ORDER:
        candidate_keywords = set(frequency_by_sentiment[sentiment]) | EXPERIENCE_KEYWORDS
        ranked_keywords = sorted(
            candidate_keywords,
            key=lambda keyword: (
                tfidf_by_sentiment[sentiment].get(keyword, 0),
                frequency_by_sentiment[sentiment].get(keyword, 0),
            ),
            reverse=True,
        )

        for keyword in ranked_keywords[:TOP_N_PER_SENTIMENT]:
            rows.append(
                {
                    "sentiment": sentiment,
                    "keyword": keyword,
                    "frequency": frequency_by_sentiment[sentiment].get(keyword, 0),
                    "tfidf_score": tfidf_by_sentiment[sentiment].get(keyword, 0),
                    "model_source": MODEL_SOURCE,
                }
            )

    return pd.DataFrame(rows)


def main():
    df = load_data()
    keyword_summary = build_keyword_summary(df)

    TABLEAU_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    keyword_summary.to_csv(OUTPUT_PATH, index=False)


if __name__ == "__main__":
    main()
