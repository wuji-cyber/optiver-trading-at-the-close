from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TRAIN_CSV_PATH = DATA_DIR / "train.csv"
TRAIN_PARQUET_PATH = DATA_DIR / "train.parquet"

ID_COLS = ["stock_id", "date_id", "seconds_in_bucket", "time_id", "row_id"]
TARGET_COL = "target"

PRICE_COLS = [
    "reference_price",
    "far_price",
    "near_price",
    "bid_price",
    "ask_price",
    "wap",
]

SIZE_COLS = [
    "imbalance_size",
    "matched_size",
    "bid_size",
    "ask_size",
]

RAW_FEATURE_COLS = [
    "stock_id",
    "seconds_in_bucket",
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
]

# LightGBM 8GB-RAM friendly baseline hyperparameters
DEFAULT_LGB_PARAMS = {
    "objective": "mae",
    "metric": "mae",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1,
}
