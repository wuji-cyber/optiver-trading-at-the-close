from pathlib import Path
from typing import Optional

import polars as pl

from src.config import TARGET_COL, TRAIN_CSV_PATH, TRAIN_PARQUET_PATH

SCHEMA_OVERRIDES = {
    "stock_id": pl.Int16,
    "date_id": pl.Int16,
    "seconds_in_bucket": pl.Int16,
    "imbalance_size": pl.Float32,
    "imbalance_buy_sell_flag": pl.Int8,
    "reference_price": pl.Float32,
    "matched_size": pl.Float32,
    "far_price": pl.Float32,
    "near_price": pl.Float32,
    "bid_price": pl.Float32,
    "bid_size": pl.Float32,
    "ask_price": pl.Float32,
    "ask_size": pl.Float32,
    "wap": pl.Float32,
    "target": pl.Float32,
    "time_id": pl.Int32,
}


def ensure_parquet(
    csv_path: Path = TRAIN_CSV_PATH,
    parquet_path: Path = TRAIN_PARQUET_PATH,
) -> Path:
    """将原始 train.csv 转换为紧凑的 float32/int16 Parquet 文件，大幅降低 8GB Mac 的内存和 IO 开销。"""
    if parquet_path.exists():
        return parquet_path

    if not csv_path.exists():
        raise FileNotFoundError(
            f"未找到数据文件: {csv_path}\n"
            "请先参考 README.md 下载 Optiver 数据集并放入 data/train.csv。"
        )

    print(f"[Data] 首次加载，正在将 {csv_path.name} 压缩转换为 {parquet_path.name} ...")
    df = pl.read_csv(csv_path, schema_overrides=SCHEMA_OVERRIDES)
    if "row_id" in df.columns:
        df = df.drop("row_id")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet_path, compression="zstd")
    print(f"[Data] 转换完成，已保存至 {parquet_path} ({df.estimated_size('mb'):.1f} MB in RAM)")
    return parquet_path


def load_train_data(
    last_n_days: Optional[int] = None,
    drop_null_target: bool = True,
) -> pl.DataFrame:
    """加载训练数据；8GB 内存快速调试时可传入 last_n_days（如 120）仅读取最近交易日。"""
    parquet_path = ensure_parquet()
    lf = pl.scan_parquet(parquet_path)

    if drop_null_target:
        lf = lf.filter(pl.col(TARGET_COL).is_not_null() & pl.col(TARGET_COL).is_not_nan())

    if last_n_days is not None:
        max_date = (
            pl.scan_parquet(parquet_path)
            .select(pl.col("date_id").max())
            .collect()
            .item()
        )
        min_date = max_date - last_n_days + 1
        lf = lf.filter(pl.col("date_id") >= min_date)

    df = lf.sort(["date_id", "seconds_in_bucket", "stock_id"]).collect()
    return df
