from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "reviews_raw.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLEAU_OUTPUT_DIR = PROJECT_ROOT / "data" / "tableau"
MODELS_DIR = PROJECT_ROOT / "models"

# Raw Spotify Google Play Store dataset columns.
RAW_USER_COLUMN = "Nama User"
RAW_TEXT_COLUMN = "Ulasan"
RAW_RATING_COLUMN = "Rating"
RAW_DATE_COLUMN = "Tanggal"
RAW_LIKES_COLUMN = "Likes"
RAW_APP_VERSION_COLUMN = "Versi App"

REQUIRED_RAW_COLUMNS = [
    RAW_USER_COLUMN,
    RAW_TEXT_COLUMN,
    RAW_RATING_COLUMN,
    RAW_DATE_COLUMN,
    RAW_LIKES_COLUMN,
    RAW_APP_VERSION_COLUMN,
]

# Internal modeling columns.
TEXT_COLUMN = "review_text"
CLEANED_TEXT_COLUMN = "cleaned_text"
LABEL_COLUMN = "sentiment"
YEAR_MONTH_COLUMN = "year_month"

# Tableau fields preserved for dashboard analysis only.
TABLEAU_COLUMNS = [
    RAW_USER_COLUMN,
    RAW_RATING_COLUMN,
    RAW_DATE_COLUMN,
    RAW_LIKES_COLUMN,
    RAW_APP_VERSION_COLUMN,
    YEAR_MONTH_COLUMN,
]

RANDOM_SEED = 42
MAX_SAMPLE_SIZE = 10000

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# CPU-friendly deep learning parameters.
MAX_WORDS = 10000
MAX_LEN = 100
EMBEDDING_DIM = 100
LSTM_UNITS = 64
BATCH_SIZE = 32
EPOCHS = 5
