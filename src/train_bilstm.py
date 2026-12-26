import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from config import (
    BATCH_SIZE,
    CLEANED_TEXT_COLUMN,
    EMBEDDING_DIM,
    EPOCHS,
    LABEL_COLUMN,
    LSTM_UNITS,
    MAX_LEN,
    MAX_WORDS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TABLEAU_COLUMNS,
    TABLEAU_OUTPUT_DIR,
    TEXT_COLUMN,
)


MODEL_NAME = "Embedding + BiLSTM"
MODEL_OUTPUT_PATH = MODELS_DIR / "bilstm_model.keras"
TOKENIZER_OUTPUT_PATH = MODELS_DIR / "tokenizer.pkl"
METRICS_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "model_metrics.csv"
CONFUSION_MATRIX_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "confusion_matrix.csv"
PREDICTIONS_OUTPUT_PATH = TABLEAU_OUTPUT_DIR / "bilstm_sentiment_predictions.csv"
LABEL_ORDER = ["Positive", "Neutral", "Negative"]


def set_random_seeds():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)


def get_text_column(df):
    if CLEANED_TEXT_COLUMN in df.columns:
        return CLEANED_TEXT_COLUMN
    return TEXT_COLUMN


def load_processed_data():
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv", low_memory=False)
    validation_df = pd.read_csv(PROCESSED_DATA_DIR / "validation.csv", low_memory=False)
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv", low_memory=False)
    return train_df, validation_df, test_df


def build_label_maps(train_df):
    labels = [label for label in LABEL_ORDER if label in set(train_df[LABEL_COLUMN])]
    if len(labels) < 2:
        raise ValueError("BiLSTM training requires at least two sentiment classes.")

    label_to_index = {label: index for index, label in enumerate(labels)}
    index_to_label = {index: label for label, index in label_to_index.items()}
    return labels, label_to_index, index_to_label


def encode_labels(df, label_to_index):
    encoded = df[LABEL_COLUMN].map(label_to_index)
    if encoded.isna().any():
        unknown_labels = sorted(df.loc[encoded.isna(), LABEL_COLUMN].dropna().unique())
        raise ValueError(f"Found labels not present in training data: {unknown_labels}")
    return encoded.astype(int).to_numpy()


def fit_tokenizer(train_texts):
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def texts_to_padded_sequences(tokenizer, texts):
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
    )


def build_model(num_classes):
    model = Sequential(
        [
            Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM),
            Bidirectional(LSTM(LSTM_UNITS)),
            Dropout(0.4),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_class_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    return {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}


def predict_labels(model, x_data, index_to_label):
    probabilities = model.predict(x_data, batch_size=BATCH_SIZE, verbose=0)
    predicted_indices = probabilities.argmax(axis=1)
    predicted_labels = [index_to_label[index] for index in predicted_indices]
    confidences = probabilities.max(axis=1)
    return predicted_labels, confidences


def evaluate_model(model, x_data, df, split_name, index_to_label):
    y_true = df[LABEL_COLUMN]
    y_pred, _ = predict_labels(model, x_data, index_to_label)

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


def build_confusion_matrix(model, x_data, df, split_name, labels, index_to_label):
    y_true = df[LABEL_COLUMN]
    y_pred, _ = predict_labels(model, x_data, index_to_label)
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


def build_prediction_output(model, x_test, test_df, index_to_label):
    prediction_df = test_df.copy()
    predicted_labels, confidences = predict_labels(model, x_test, index_to_label)

    prediction_df["true_sentiment"] = prediction_df[LABEL_COLUMN]
    prediction_df["predicted_sentiment"] = predicted_labels
    prediction_df["prediction_confidence"] = confidences
    prediction_df["model_name"] = MODEL_NAME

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


def append_csv(existing_path, new_df):
    if existing_path.exists():
        existing_df = pd.read_csv(existing_path, low_memory=False)
        output_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        output_df = new_df
    output_df.to_csv(existing_path, index=False)


def save_outputs(model, tokenizer, metrics_df, confusion_matrix_df, predictions_df):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLEAU_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save(MODEL_OUTPUT_PATH)
    with open(TOKENIZER_OUTPUT_PATH, "wb") as tokenizer_file:
        pickle.dump(tokenizer, tokenizer_file)

    append_csv(METRICS_OUTPUT_PATH, metrics_df)
    append_csv(CONFUSION_MATRIX_OUTPUT_PATH, confusion_matrix_df)
    predictions_df.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)


def main():
    set_random_seeds()
    train_df, validation_df, test_df = load_processed_data()
    text_column = get_text_column(train_df)

    labels, label_to_index, index_to_label = build_label_maps(train_df)

    train_texts = train_df[text_column].fillna("").astype(str)
    validation_texts = validation_df[text_column].fillna("").astype(str)
    test_texts = test_df[text_column].fillna("").astype(str)

    tokenizer = fit_tokenizer(train_texts)
    x_train = texts_to_padded_sequences(tokenizer, train_texts)
    x_validation = texts_to_padded_sequences(tokenizer, validation_texts)
    x_test = texts_to_padded_sequences(tokenizer, test_texts)

    y_train = encode_labels(train_df, label_to_index)
    y_validation = encode_labels(validation_df, label_to_index)

    model = build_model(num_classes=len(labels))
    class_weights = build_class_weights(y_train)
    model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        verbose=1,
    )

    metrics_df = pd.DataFrame(
        [
            evaluate_model(model, x_validation, validation_df, "validation", index_to_label),
            evaluate_model(model, x_test, test_df, "test", index_to_label),
        ]
    )
    confusion_matrix_df = pd.concat(
        [
            build_confusion_matrix(model, x_validation, validation_df, "validation", labels, index_to_label),
            build_confusion_matrix(model, x_test, test_df, "test", labels, index_to_label),
        ],
        ignore_index=True,
    )
    predictions_df = build_prediction_output(model, x_test, test_df, index_to_label)

    save_outputs(model, tokenizer, metrics_df, confusion_matrix_df, predictions_df)


if __name__ == "__main__":
    main()
