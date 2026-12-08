from typing import Dict

import numpy as np
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def fit_index_weights_ols(
    df_train: pl.DataFrame,
    num_stocks: int = 200,
) -> tuple[np.ndarray, float]:
    """仅利用训练集历史数据，通过无截距线性回归（OLS/Ridge）逆向反解合成指数中 200 只股票的权重。

    数学原理：
      Target_{i,t} = StockRet_{i,t} - IndexRet_t
      => IndexRet_t = StockRet_{i,t} - Target_{i,t} = sum_{j=0}^{199} w_j * StockRet_{j,t}
    在历史训练集中，对于 seconds_in_bucket <= 480 的时刻，60 秒后的 wap_{t+60} 已知，
    因此可以精确算出 StockRet_{i,t} 与 IndexRet_t，进而反解出静态权重 w_j（全程不触碰验证集，零泄露）。
    """
    sub = (
        df_train.sort(["date_id", "stock_id", "seconds_in_bucket"])
        .with_columns(
            [
                pl.col("wap").shift(-6).over(["date_id", "stock_id"]).alias("wap_t6"),
                pl.col("seconds_in_bucket")
                .shift(-6)
                .over(["date_id", "stock_id"])
                .alias("sec_t6"),
            ]
        )
        .filter(
            (pl.col("sec_t6") == pl.col("seconds_in_bucket") + 60)
            & pl.col("wap").is_not_null()
            & pl.col("wap_t6").is_not_null()
            & pl.col("target").is_not_null()
            & pl.col("target").is_not_nan()
        )
        .with_columns(
            (((pl.col("wap_t6") / pl.col("wap")) - 1.0) * 10000.0)
            .cast(pl.Float64)
            .alias("stock_ret")
        )
        .with_columns((pl.col("stock_ret") - pl.col("target")).alias("index_ret"))
        .select(["date_id", "seconds_in_bucket", "stock_id", "stock_ret", "index_ret"])
    )

    # 每个时间截面 (date_id, seconds_in_bucket) 编一个唯一行号
    ts_df = (
        sub.group_by(["date_id", "seconds_in_bucket"])
        .agg(pl.col("index_ret").median().alias("y_index"))
        .sort(["date_id", "seconds_in_bucket"])
        .with_row_index("ts_idx")
    )

    joined = sub.join(ts_df.select(["date_id", "seconds_in_bucket", "ts_idx"]), on=["date_id", "seconds_in_bucket"])
    n_ts = ts_df.height

    X = np.zeros((n_ts, num_stocks), dtype=np.float64)
    ts_indices = joined["ts_idx"].to_numpy()
    stock_ids = joined["stock_id"].to_numpy()
    stock_rets = joined["stock_ret"].to_numpy()
    X[ts_indices, stock_ids] = stock_rets

    y = ts_df["y_index"].to_numpy()
    valid_mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X_fit, y_fit = X[valid_mask], y[valid_mask]

    reg = Ridge(alpha=1e-2, fit_intercept=False, positive=True)
    reg.fit(X_fit, y_fit)
    r2 = float(r2_score(y_fit, reg.predict(X_fit)))

    weights = reg.coef_.astype(np.float32)
    w_sum = float(weights.sum())
    if w_sum > 0:
        weights = weights / w_sum
    else:
        weights = np.full(num_stocks, 1.0 / num_stocks, dtype=np.float32)

    return weights, r2


def weights_to_df(weights: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "stock_id": np.arange(len(weights), dtype=np.int16),
            "stock_weight": weights.astype(np.float32),
        }
    )
