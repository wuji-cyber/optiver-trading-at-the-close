from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import polars as pl


@dataclass
class FoldSplit:
    fold: int
    train_dates: Tuple[int, int]
    val_dates: Tuple[int, int]
    train_idx: np.ndarray
    val_idx: np.ndarray


def build_time_series_splits(
    date_ids: np.ndarray,
    n_splits: int = 5,
    val_days: int = 45,
    embargo_days: int = 0,
) -> List[FoldSplit]:
    """严格按 date_id 向前扩展（Expanding Window）切分，杜绝未来函数泄露。"""
    unique_dates = np.sort(np.unique(date_ids))
    total_days = len(unique_dates)

    max_val_days = max(5, (total_days // (n_splits + 2)))
    effective_val_days = min(val_days, max_val_days)

    splits: List[FoldSplit] = []
    for fold in range(n_splits):
        val_end_pos = total_days - (n_splits - 1 - fold) * effective_val_days
        val_start_pos = val_end_pos - effective_val_days
        train_end_pos = val_start_pos - embargo_days

        if train_end_pos <= 0:
            raise ValueError(
                f"训练集日期不足：total_days={total_days}, n_splits={n_splits}, "
                f"val_days={effective_val_days}, embargo_days={embargo_days}"
            )

        val_start_date = int(unique_dates[val_start_pos])
        val_end_date = int(unique_dates[val_end_pos - 1])
        train_end_date = int(unique_dates[train_end_pos - 1])
        train_start_date = int(unique_dates[0])

        train_idx = np.flatnonzero(date_ids <= train_end_date)
        val_idx = np.flatnonzero((date_ids >= val_start_date) & (date_ids <= val_end_date))

        splits.append(
            FoldSplit(
                fold=fold + 1,
                train_dates=(train_start_date, train_end_date),
                val_dates=(val_start_date, val_end_date),
                train_idx=train_idx,
                val_idx=val_idx,
            )
        )

    return splits


def calc_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def zero_sum_postprocess(
    preds: np.ndarray,
    date_ids: np.ndarray,
    seconds_in_bucket: np.ndarray,
    stock_ids: Optional[np.ndarray] = None,
    stock_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Zero-Sum 后处理：
    - 若传入 stock_ids 与 OLS 反解出的 stock_weights，则执行冠军同款【加权 Zero-Sum】；
    - 否则退化为等权截面均值扣除。
    """
    if stock_ids is not None and stock_weights is not None:
        w = stock_weights[stock_ids].astype(np.float32)
        tmp = pl.DataFrame(
            {
                "date_id": date_ids,
                "seconds_in_bucket": seconds_in_bucket,
                "pred": preds.astype(np.float32),
                "w": w,
            }
        )
        adjusted = tmp.select(
            (
                pl.col("pred")
                - (pl.col("pred") * pl.col("w")).sum().over(["date_id", "seconds_in_bucket"])
                / (pl.col("w").sum().over(["date_id", "seconds_in_bucket"]) + 1e-8)
            ).alias("pred_adj")
        )["pred_adj"].to_numpy()
        return adjusted

    tmp = pl.DataFrame(
        {
            "date_id": date_ids,
            "seconds_in_bucket": seconds_in_bucket,
            "pred": preds.astype(np.float32),
        }
    )
    adjusted = tmp.select(
        (pl.col("pred") - pl.col("pred").mean().over(["date_id", "seconds_in_bucket"])).alias(
            "pred_adj"
        )
    )["pred_adj"].to_numpy()
    return adjusted
