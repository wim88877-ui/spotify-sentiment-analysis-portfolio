import pickle
from datetime import datetime

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from config import (
    CLEANED_TEXT_COLUMN,
    LABEL_COLUMN,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TABLEAU_COLUMNS,
    TABLEAU_OUTPUT_DIR,
    TEXT_COLUMN,
)


MODEL_NAME = "TF-IDF + Logistic Regression"
MODEL_OUTPUT_PATH = MODELS_DIR / "tfidf_logreg.pkl"
METRICS_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "model_metrics.csv"
CONFUSION_MATRIX_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "confusion_matrix.csv"
PREDICTIONS_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "sentiment_predictions.csv"
LABEL_ORDER = ["Positive", "Neutral", "Negative"]


def get_text_column(df):
    if CLEANED_TEXT_COLUMN in df.columns:
        return CLEANED_TEXT_COLUMN
    return TEXT_COLUMN


def load_processed_data():
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    validation_df = pd.read_csv(PROCESSED_DATA_DIR / "validation.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    return train_df, validation_df, test_df


def build_model():
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def evaluate_model(model, df, split_name):
    text_column = get_text_column(df)
    y_true = df[LABEL_COLUMN]
    y_pred = model.predict(df[text_column].fillna(""))

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    return {
        "model_name": MODEL_NAME,
        "split": split_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "support": len(df),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def build_confusion_matrix(model, df, split_name):
    text_column = get_text_column(df)
    y_true = df[LABEL_COLUMN]
    y_pred = model.predict(df[text_column].fillna(""))

    labels = [label for label in LABEL_ORDER if label in set(y_true) or label in set(y_pred)]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    total = matrix.sum()

    rows = []
    for true_index, true_label in enumerate(labels):
        for pred_index, predicted_label in enumerate(labels):
            count = int(matrix[true_index, pred_index])
            rows.append(
                {
                    "model_name": MODEL_NAME,
                    "split": split_name,
                    "true_sentiment": true_label,
                    "predicted_sentiment": predicted_label,
                    "count": count,
                    "percentage": count / total if total else 0,
                }
            )

    return pd.DataFrame(rows)


def build_prediction_output(model, test_df):
    text_column = get_text_column(test_df)
    prediction_df = test_df.copy()

    predicted_labels = model.predict(prediction_df[text_column].fillna(""))
    prediction_df["predicted_sentiment"] = predicted_labels
    prediction_df["true_sentiment"] = prediction_df[LABEL_COLUMN]
    prediction_df["model_name"] = MODEL_NAME

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(prediction_df[text_column].fillna(""))
        prediction_df["prediction_confidence"] = probabilities.max(axis=1)
    else:
        prediction_df["prediction_confidence"] = None

    output_columns = (
        TABLEAU_COLUMNS
        + [
            TEXT_COLUMN,
            CLEANED_TEXT_COLUMN,
            "true_sentiment",
            "predicted_sentiment",
            "prediction_confidence",
            "model_name",
        ]
    )
    output_columns = [column for column in output_columns if column in prediction_df.columns]

    return prediction_df[output_columns]


def save_outputs(model, metrics_df, confusion_matrix_df, predictions_df):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLEAU_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_OUTPUT_PATH, "wb") as model_file:
        pickle.dump(model, model_file)

    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)
    confusion_matrix_df.to_csv(CONFUSION_MATRIX_OUTPUT_PATH, index=False)
    predictions_df.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)


def main():
    train_df, validation_df, test_df = load_processed_data()
    text_column = get_text_column(train_df)

    model = build_model()
    model.fit(train_df[text_column].fillna(""), train_df[LABEL_COLUMN])

    metrics_df = pd.DataFrame(
        [
            evaluate_model(model, validation_df, "validation"),
            evaluate_model(model, test_df, "test"),
        ]
    )
    confusion_matrix_df = pd.concat(
        [
            build_confusion_matrix(model, validation_df, "validation"),
            build_confusion_matrix(model, test_df, "test"),
        ],
        ignore_index=True,
    )
    predictions_df = build_prediction_output(model, test_df)

    save_outputs(model, metrics_df, confusion_matrix_df, predictions_df)


if __name__ == "__main__":
    main()
