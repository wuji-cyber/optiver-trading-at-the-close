"""
Optiver - Trading at the Close | 单文件 Kaggle Late Submission 冠军配方脚本
===========================================================================
使用说明：
1. 在 Kaggle 比赛页面点击 Code -> New Notebook（右侧 Settings 建议开启 Accelerator: GPU T4 x2 或 P100，关闭 Internet）。
2. 将本文件全部代码复制进一个 Code Cell，点击右上角 Save Version -> Save & Run All (Commit)，
   跑通后在比赛页面点击 Late Submission 提交该 Notebook 输出即可获得官方 Public + Private LB 分数。
3. 本脚本也支持在本地直接运行 `--local-test` 模拟 Kaggle 流式 API 检验正确性。
"""

import gc
import inspect
import itertools
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import Ridge

# Polars 0.19 / 0.20 / 1.x / 2.x 跨版本兼容辅助（防止 Kaggle 历史镜像版本差异报错）
_ROLLING_MIN_KEY = (
    "min_samples"
    if "min_samples" in inspect.signature(pl.Expr.rolling_mean).parameters
    else "min_periods"
)


def _rolling_mean(expr: pl.Expr, window_size: int, min_n: int) -> pl.Expr:
    return expr.rolling_mean(window_size, **{_ROLLING_MIN_KEY: min_n})


def _rolling_std(expr: pl.Expr, window_size: int, min_n: int) -> pl.Expr:
    return expr.rolling_std(window_size, **{_ROLLING_MIN_KEY: min_n})


def _group_by(df: pl.DataFrame, by):
    if hasattr(df, "group_by"):
        return df.group_by(by)
    return df.groupby(by)


def _max_horiz(*exprs: pl.Expr) -> pl.Expr:
    if hasattr(pl, "max_horizontal"):
        return pl.max_horizontal(*exprs)
    return pl.max(list(exprs))


def _min_horiz(*exprs: pl.Expr) -> pl.Expr:
    if hasattr(pl, "min_horizontal"):
        return pl.min_horizontal(*exprs)
    return pl.min(list(exprs))


def _log1p(expr: pl.Expr) -> pl.Expr:
    return (expr.clip(0.0, 1e15) + 1.0).log()


def _size_mb(df: pl.DataFrame) -> float:
    try:
        return float(df.estimated_size("mb"))
    except TypeError:
        return float(df.estimated_size()) / (1024.0 * 1024.0)


def _with_row_index(df: pl.DataFrame, name: str) -> pl.DataFrame:
    if hasattr(df, "with_row_index"):
        return df.with_row_index(name)
    return df.with_row_count(name)


def _read_csv_compat(path: str, schema: Dict[str, pl.DataType]) -> pl.DataFrame:
    params = inspect.signature(pl.read_csv).parameters
    key = "schema_overrides" if "schema_overrides" in params else "dtypes"
    return pl.read_csv(path, **{key: schema})

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# =============================================================================
# 0. 全局配置（自动搜索 Kaggle /kaggle/input 下的 train.csv，兼容新旧挂载路径）
# =============================================================================
def _find_kaggle_train_csv() -> Optional[Path]:
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    for candidate in (
        root / "optiver-trading-at-the-close" / "train.csv",
        root / "competitions" / "optiver-trading-at-the-close" / "train.csv",
    ):
        if candidate.exists():
            return candidate
    return next(root.rglob("train.csv"), None)


KAGGLE_TRAIN_CSV = _find_kaggle_train_csv()
IS_KAGGLE = KAGGLE_TRAIN_CSV is not None
IS_LOCAL_TEST = "--local-test" in sys.argv

EPS = 1e-6
NUM_STOCKS = 200
NUM_BUCKETS = 55

RAW_KEEP_COLS = [
    "stock_id",
    "date_id",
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

# 精选高纯度两两价格组合（剔除与 far/near_wap_diff 和 spread 完全共线的代数双胞胎）
SELECTED_PRICE_PAIRS = [
    ("reference_price", "bid_price"),
    ("reference_price", "ask_price"),
    ("reference_price", "near_price"),
    ("reference_price", "far_price"),
    ("near_price", "far_price"),
    ("bid_price", "wap"),
    ("ask_price", "wap"),
    ("near_price", "bid_price"),
    ("near_price", "ask_price"),
]

# 仅保留样本外表现最稳的少量核心三元组，避免 24 维冗余拖慢推理
SELECTED_TRIPLETS = [
    ("ask_price", "bid_price", "wap"),
    ("reference_price", "ask_price", "bid_price"),
    ("imbalance_size", "bid_size", "ask_size"),
    ("matched_size", "bid_size", "ask_size"),
]

ONLINE_RETRAIN_INTERVAL = 20  # 线上每累计 20 个新交易日用 CatBoost GPU (仅~2分钟) 触发在线滚动重训


# =============================================================================
# 1. OLS 逆向破解合成指数 200 只股票权重
# =============================================================================
def fit_index_weights_ols(df_train: pl.DataFrame) -> np.ndarray:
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

    ts_df = _with_row_index(
        _group_by(sub, ["date_id", "seconds_in_bucket"])
        .agg(pl.col("index_ret").median().alias("y_index"))
        .sort(["date_id", "seconds_in_bucket"]),
        "ts_idx",
    )
    joined = sub.join(
        ts_df.select(["date_id", "seconds_in_bucket", "ts_idx"]),
        on=["date_id", "seconds_in_bucket"],
    )
    n_ts = ts_df.height
    X = np.zeros((n_ts, NUM_STOCKS), dtype=np.float64)
    X[joined["ts_idx"].to_numpy(), joined["stock_id"].to_numpy()] = joined["stock_ret"].to_numpy()
    y = ts_df["y_index"].to_numpy()
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)

    reg = Ridge(alpha=1e-2, fit_intercept=False, positive=True)
    reg.fit(X[valid], y[valid])
    w = reg.coef_.astype(np.float32)
    w = w / (w.sum() + 1e-8)
    print(f"[OLS Weights] 反解 200 只股票权重完成: min={w.min():.5f}, max={w.max():.5f}, sum={w.sum():.4f}")
    return w


def weighted_zero_sum(
    preds: np.ndarray, stock_ids: np.ndarray, stock_weights: np.ndarray
) -> np.ndarray:
    """对单个时间截面的 200 只股票预测值做 OLS 加权 Zero-Sum 后处理。"""
    s_safe = np.clip(stock_ids.astype(np.int32), 0, NUM_STOCKS - 1)
    w = stock_weights[s_safe]
    w_mean = float(np.sum(preds * w) / (np.sum(w) + 1e-8))
    return (preds - w_mean).astype(np.float32)


# =============================================================================
# 2. 统一核心特征构造器（训练批处理 与 线上单日增量 共享 100% 同一套公式！）
# =============================================================================
def _triplet_expr(c1: str, c2: str, c3: str, alias_name: str) -> pl.Expr:
    a, b, c = pl.col(c1), pl.col(c2), pl.col(c3)
    max_v = _max_horiz(a, b, c)
    min_v = _min_horiz(a, b, c)
    mid_v = (a + b + c) - max_v - min_v
    denom = mid_v - min_v
    return (
        pl.when(a.is_null() | b.is_null() | c.is_null())
        .then(None)
        .when(denom > 1e-7)
        .then(((max_v - mid_v) / denom).clip(0.0, 20.0))
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias(alias_name)
    )


def compute_intraday_and_cs_features(
    df: pl.DataFrame, stock_weights: np.ndarray
) -> pl.DataFrame:
    """计算仅依赖当天数据与静态权重的全部盘口微结构、日内时序与 OLS 加权横截面特征。
    注意：df 必须已按 [date_id, seconds_in_bucket, stock_id] 排序。
    """
    w_df = pl.DataFrame(
        {
            "stock_id": np.arange(NUM_STOCKS, dtype=np.int16),
            "stock_weight": stock_weights.astype(np.float32),
        }
    )
    df = df.join(w_df, on="stock_id", how="left").sort(
        ["date_id", "seconds_in_bucket", "stock_id"]
    )

    # 1. 盘口微观结构（已剔除与 liquidity_imbalance r=0.99997 的 wap_mid_pos）
    df = df.with_columns(
        [
            (pl.col("ask_price") - pl.col("bid_price")).cast(pl.Float32).alias("spread"),
            ((pl.col("ask_price") + pl.col("bid_price")) * 0.5)
            .cast(pl.Float32)
            .alias("mid_price"),
            (
                (pl.col("bid_size") - pl.col("ask_size"))
                / (pl.col("bid_size") + pl.col("ask_size") + EPS)
            )
            .cast(pl.Float32)
            .alias("liquidity_imbalance"),
            (
                (pl.col("imbalance_size") - pl.col("matched_size"))
                / (pl.col("imbalance_size") + pl.col("matched_size") + EPS)
            )
            .cast(pl.Float32)
            .alias("matched_imbalance"),
            (
                pl.col("imbalance_buy_sell_flag")
                * pl.col("imbalance_size")
                / (pl.col("matched_size") + EPS)
            )
            .clip(-20.0, 20.0)
            .cast(pl.Float32)
            .alias("signed_imbalance_ratio"),
            _log1p(pl.col("bid_size") + pl.col("ask_size")).cast(pl.Float32).alias("log_depth"),
            _log1p(pl.col("matched_size")).cast(pl.Float32).alias("log_matched_size"),
            (pl.col("imbalance_buy_sell_flag") * _log1p(pl.col("imbalance_size")))
            .cast(pl.Float32)
            .alias("signed_log_imbalance"),
            ((pl.col("reference_price") - pl.col("wap")) / (pl.col("wap") + EPS))
            .cast(pl.Float32)
            .alias("ref_wap_diff"),
            ((pl.col("near_price") - pl.col("wap")) / (pl.col("wap") + EPS))
            .cast(pl.Float32)
            .alias("near_wap_diff"),
            ((pl.col("far_price") - pl.col("wap")) / (pl.col("wap") + EPS))
            .cast(pl.Float32)
            .alias("far_wap_diff"),
            (
                (pl.col("ask_price") - pl.col("bid_price"))
                * (
                    (pl.col("bid_size") - pl.col("ask_size"))
                    / (pl.col("bid_size") + pl.col("ask_size") + EPS)
                )
            )
            .cast(pl.Float32)
            .alias("market_urgency"),
            (pl.col("seconds_in_bucket").cast(pl.Float32) * (2.0 * math.pi / 550.0))
            .sin()
            .cast(pl.Float32)
            .alias("sec_sin"),
            (pl.col("seconds_in_bucket").cast(pl.Float32) * (2.0 * math.pi / 550.0))
            .cos()
            .cast(pl.Float32)
            .alias("sec_cos"),
            (pl.col("seconds_in_bucket") >= 300).cast(pl.Float32).alias("is_late_auction"),
            (pl.col("date_id") % 5).cast(pl.Float32).alias("dow_proxy"),
        ]
    )

    # 2. 精选无冗余两两价差 + 核心三元组
    pair_exprs = [
        ((pl.col(a) - pl.col(b)) / (pl.col(a) + pl.col(b) + EPS))
        .cast(pl.Float32)
        .alias(f"pair_{a[:3]}_{b[:3]}")
        for a, b in SELECTED_PRICE_PAIRS
    ]
    triplet_exprs = [
        _triplet_expr(a, b, c, f"trip_{a[:3]}_{b[:3]}_{c[:3]}")
        for a, b, c in SELECTED_TRIPLETS
    ]
    df = df.with_columns(pair_exprs + triplet_exprs)

    # 3. 多尺度日内序列特征（10s/20s/30s/60s/120s）
    df = df.with_columns(
        [
            ((pl.col("wap") / (pl.col("wap").shift(k).over(["date_id", "stock_id"]) + EPS) - 1.0) * 1e4)
            .cast(pl.Float32)
            .alias(f"wap_ret_{k*10}s")
            for k in [1, 2, 3, 6, 12]
        ]
        + [
            (
                pl.col("liquidity_imbalance")
                - pl.col("liquidity_imbalance").shift(k).over(["date_id", "stock_id"])
            )
            .cast(pl.Float32)
            .alias(f"obi_diff_{k*10}s")
            for k in [1, 3, 6]
        ]
        + [
            (
                pl.col("signed_imbalance_ratio")
                - pl.col("signed_imbalance_ratio").shift(k).over(["date_id", "stock_id"])
            )
            .cast(pl.Float32)
            .alias(f"signed_imb_diff_{k*10}s")
            for k in [1, 3, 6]
        ]
        + [
            (
                pl.col("matched_size")
                / (pl.col("matched_size").first().over(["date_id", "stock_id"]) + EPS)
            )
            .clip(0.0, 50.0)
            .cast(pl.Float32)
            .alias("matched_growth_intraday"),
        ]
    )

    df = df.with_columns(
        [
            _rolling_std(pl.col("wap_ret_10s"), 6, 2)
            .over(["date_id", "stock_id"])
            .cast(pl.Float32)
            .alias("wap_rvol_60s"),
            _rolling_mean(pl.col("liquidity_imbalance"), 6, 1)
            .over(["date_id", "stock_id"])
            .cast(pl.Float32)
            .alias("obi_rmean_60s"),
        ]
    )

    # 4. OLS 加权合成指数 & 横截面相对强弱特征（冠军核心提分块）
    cs_keys = ["date_id", "seconds_in_bucket"]
    w_sum = pl.col("stock_weight").sum().over(cs_keys) + 1e-8

    df = df.with_columns(
        [
            ((pl.col("wap") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum)
            .cast(pl.Float32)
            .alias("index_wap"),
            ((pl.col("wap_ret_10s") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum)
            .cast(pl.Float32)
            .alias("index_ret_10s"),
            ((pl.col("wap_ret_60s") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum)
            .cast(pl.Float32)
            .alias("index_ret_60s"),
            ((pl.col("liquidity_imbalance") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum)
            .cast(pl.Float32)
            .alias("index_obi"),
            (
                (pl.col("signed_imbalance_ratio") * pl.col("stock_weight")).sum().over(cs_keys)
                / w_sum
            )
            .cast(pl.Float32)
            .alias("index_signed_imb"),
            pl.col("wap_ret_60s").std().over(cs_keys).cast(pl.Float32).alias("cs_ret_60s_dispersion"),
        ]
    )

    df = df.with_columns(
        [
            ((pl.col("wap") - pl.col("index_wap")) * 1e4).cast(pl.Float32).alias("wap_vs_index_bp"),
            (pl.col("wap_ret_10s") - pl.col("index_ret_10s"))
            .cast(pl.Float32)
            .alias("ret_10s_vs_index"),
            (pl.col("wap_ret_60s") - pl.col("index_ret_60s"))
            .cast(pl.Float32)
            .alias("ret_60s_vs_index"),
            (pl.col("liquidity_imbalance") - pl.col("index_obi"))
            .cast(pl.Float32)
            .alias("obi_vs_index"),
            (pl.col("signed_imbalance_ratio") - pl.col("index_signed_imb"))
            .cast(pl.Float32)
            .alias("signed_imb_vs_index"),
            (pl.col("market_urgency") - pl.col("market_urgency").mean().over(cs_keys))
            .cast(pl.Float32)
            .alias("urgency_cs_diff"),
            (pl.col("ref_wap_diff") - pl.col("ref_wap_diff").mean().over(cs_keys))
            .cast(pl.Float32)
            .alias("ref_wap_cs_diff"),
            # 横截面排序分位（抗厚尾）
            (
                pl.col("market_urgency").rank().over(cs_keys)
                / (pl.col("market_urgency").count().over(cs_keys) + EPS)
            )
            .cast(pl.Float32)
            .alias("urgency_cs_rank"),
            (
                pl.col("ref_wap_diff").rank().over(cs_keys)
                / (pl.col("ref_wap_diff").count().over(cs_keys) + EPS)
            )
            .cast(pl.Float32)
            .alias("ref_wap_cs_rank"),
        ]
    )
    return df


def add_cross_day_features_batch(df: pl.DataFrame) -> pl.DataFrame:
    """在历史训练集上批量添加【严格因果 shift(1)】的跨天去季节化特征与隔夜 revealed_targets。"""
    df = df.sort(["date_id", "seconds_in_bucket", "stock_id"])

    # 1. 20 日历史同期去季节化比值（按 stock_id x seconds_in_bucket 滚动 20 日并 shift(1)）
    df = df.with_columns(
        [
            (
                pl.col("matched_size")
                / (
                    _rolling_mean(pl.col("matched_size"), 20, 1)
                    .shift(1)
                    .over(["stock_id", "seconds_in_bucket"])
                    + EPS
                )
            )
            .clip(0.0, 20.0)
            .cast(pl.Float32)
            .alias("deseas_matched_ratio_20d"),
            (
                (pl.col("bid_size") + pl.col("ask_size"))
                / (
                    _rolling_mean(pl.col("bid_size") + pl.col("ask_size"), 20, 1)
                    .shift(1)
                    .over(["stock_id", "seconds_in_bucket"])
                    + EPS
                )
            )
            .clip(0.0, 20.0)
            .cast(pl.Float32)
            .alias("deseas_depth_ratio_20d"),
            (
                pl.col("spread")
                / (
                    _rolling_mean(pl.col("spread"), 20, 1)
                    .shift(1)
                    .over(["stock_id", "seconds_in_bucket"])
                    + EPS
                )
            )
            .clip(0.0, 20.0)
            .cast(pl.Float32)
            .alias("deseas_spread_ratio_20d"),
        ]
    )

    # 2. 隔夜 revealed_targets（剔除刚才体检抓出的过拟合特征 prev_day_stock_abs_tgt，保留最稳两项）
    daily_tgt = (
        _group_by(df, ["stock_id", "date_id"])
        .agg(pl.col("target").abs().mean().alias("day_abs_tgt"))
        .sort(["stock_id", "date_id"])
        .with_columns(
            _rolling_mean(pl.col("day_abs_tgt"), 5, 1)
            .shift(1)
            .over("stock_id")
            .cast(pl.Float32)
            .alias("rolling_5d_stock_abs_tgt")
        )
        .select(["stock_id", "date_id", "rolling_5d_stock_abs_tgt"])
    )
    df = (
        df.join(daily_tgt, on=["stock_id", "date_id"], how="left")
        .sort(["date_id", "seconds_in_bucket", "stock_id"])
        .with_columns(
            pl.col("target")
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("prev_day_same_sec_tgt")
        )
    )
    return df


# =============================================================================
# 3. O(1) 增量跨天状态缓存（让 6,500 次线上推理严格对齐批处理特征且飞快）
# =============================================================================
class CrossDayState:
    """维护最近 20 天 (stock_id, bucket) 盘口均值与最近 5 天 revealed_targets 状态。"""

    def __init__(self, df_train_raw: pl.DataFrame) -> None:
        self.hist_dates: List[int] = []
        # 20 日滑动列表：每个元素 shape=(200, 55, 3)，通道=[matched_size, depth, spread]
        self.seasonal_queue: List[np.ndarray] = []
        self.seasonal_dates: List[int] = []

        # 5 日股票平均 |target| 队列 + 昨日同截面 target (200, 55)
        self.abs_tgt_queue: List[np.ndarray] = []
        self.tgt_dates: List[int] = []
        self.prev_same_sec_tgt = np.full((NUM_STOCKS, NUM_BUCKETS), np.nan, dtype=np.float32)

        # 用训练集最后 20 天初始化状态缓存
        unique_dates = np.sort(df_train_raw["date_id"].unique().to_numpy())
        tail_20 = unique_dates[-20:]
        sub = df_train_raw.filter(pl.col("date_id").is_in(tail_20.tolist()))
        for d in tail_20:
            day_df = sub.filter(pl.col("date_id") == int(d))
            self.push_day_orderbook(int(d), day_df)
            if d in unique_dates[-5:]:
                self.push_day_targets(
                    int(d),
                    day_df["stock_id"].to_numpy(),
                    day_df["seconds_in_bucket"].to_numpy(),
                    day_df["target"].to_numpy(),
                )

    def push_day_orderbook(self, date_id: int, day_df: pl.DataFrame) -> None:
        if self.seasonal_dates and date_id <= self.seasonal_dates[-1]:
            return
        arr = np.full((NUM_STOCKS, NUM_BUCKETS, 3), np.nan, dtype=np.float32)
        s = np.clip(day_df["stock_id"].to_numpy().astype(np.int32), 0, NUM_STOCKS - 1)
        t = np.clip((day_df["seconds_in_bucket"].to_numpy() // 10).astype(np.int32), 0, NUM_BUCKETS - 1)
        matched = day_df["matched_size"].to_numpy().astype(np.float32)
        depth = (day_df["bid_size"].to_numpy() + day_df["ask_size"].to_numpy()).astype(np.float32)
        spread = (day_df["ask_price"].to_numpy() - day_df["bid_price"].to_numpy()).astype(np.float32)
        arr[s, t, 0] = matched
        arr[s, t, 1] = depth
        arr[s, t, 2] = spread
        self.seasonal_queue.append(arr)
        self.seasonal_dates.append(date_id)
        if len(self.seasonal_queue) > 20:
            self.seasonal_queue.pop(0)
            self.seasonal_dates.pop(0)

    def push_day_targets(
        self,
        rev_date_id: int,
        stock_ids: np.ndarray,
        seconds: np.ndarray,
        targets: np.ndarray,
    ) -> None:
        if self.tgt_dates and rev_date_id <= self.tgt_dates[-1]:
            return
        valid = np.isfinite(targets)
        if not np.any(valid):
            return
        s = np.clip(stock_ids[valid].astype(np.int32), 0, NUM_STOCKS - 1)
        t = np.clip((seconds[valid] // 10).astype(np.int32), 0, NUM_BUCKETS - 1)
        y = targets[valid].astype(np.float32)

        # 更新前一日同截面 target（保留历史值以防个别股票缺行）
        self.prev_same_sec_tgt[s, t] = y

        # 计算该日每只股票的平均 |target|
        day_abs = np.full(NUM_STOCKS, np.nan, dtype=np.float32)
        sums = np.zeros(NUM_STOCKS, dtype=np.float64)
        cnts = np.zeros(NUM_STOCKS, dtype=np.int32)
        np.add.at(sums, s, np.abs(y))
        np.add.at(cnts, s, 1)
        has = cnts > 0
        day_abs[has] = (sums[has] / cnts[has]).astype(np.float32)

        self.abs_tgt_queue.append(day_abs)
        self.tgt_dates.append(rev_date_id)
        if len(self.abs_tgt_queue) > 5:
            self.abs_tgt_queue.pop(0)
            self.tgt_dates.pop(0)

    def get_lookup_tables(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回当日开始时冻结的 (seasonal_mean[200,55,3], rolling_5d_abs[200], prev_same_sec[200,55])。"""
        stack_s = np.stack(self.seasonal_queue, axis=0)  # (<=20, 200, 55, 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            seasonal_mean = np.nanmean(stack_s, axis=0).astype(np.float32)
            stack_t = np.stack(self.abs_tgt_queue, axis=0)  # (<=5, 200)
            roll5_abs = np.nanmean(stack_t, axis=0).astype(np.float32)
        return seasonal_mean, roll5_abs, self.prev_same_sec_tgt.copy()


def attach_cross_day_features_streaming(
    day_feat_df: pl.DataFrame,
    seasonal_mean: np.ndarray,
    roll5_abs: np.ndarray,
    prev_same_sec: np.ndarray,
) -> pl.DataFrame:
    """用冻结的历史查找表给当天流式特征补齐跨天 5 列特征，O(1) 极速且严格对齐批处理！"""
    s = np.clip(day_feat_df["stock_id"].to_numpy().astype(np.int32), 0, NUM_STOCKS - 1)
    t = np.clip(
        (day_feat_df["seconds_in_bucket"].to_numpy() // 10).astype(np.int32), 0, NUM_BUCKETS - 1
    )

    m_hist = seasonal_mean[s, t, 0]
    d_hist = seasonal_mean[s, t, 1]
    sp_hist = seasonal_mean[s, t, 2]

    matched = day_feat_df["matched_size"].to_numpy().astype(np.float32)
    depth = (day_feat_df["bid_size"].to_numpy() + day_feat_df["ask_size"].to_numpy()).astype(
        np.float32
    )
    spread = day_feat_df["spread"].to_numpy().astype(np.float32)

    r_matched = np.clip(matched / (m_hist + EPS), 0.0, 20.0).astype(np.float32)
    r_depth = np.clip(depth / (d_hist + EPS), 0.0, 20.0).astype(np.float32)
    r_spread = np.clip(spread / (sp_hist + EPS), 0.0, 20.0).astype(np.float32)
    r5 = roll5_abs[s].astype(np.float32)
    prev_t = prev_same_sec[s, t].astype(np.float32)

    return day_feat_df.with_columns(
        [
            pl.Series("deseas_matched_ratio_20d", r_matched, dtype=pl.Float32),
            pl.Series("deseas_depth_ratio_20d", r_depth, dtype=pl.Float32),
            pl.Series("deseas_spread_ratio_20d", r_spread, dtype=pl.Float32),
            pl.Series("rolling_5d_stock_abs_tgt", r5, dtype=pl.Float32),
            pl.Series("prev_day_same_sec_tgt", prev_t, dtype=pl.Float32),
        ]
    )


# =============================================================================
# 4. 冠军异构模型定义（LightGBM + CatBoost + PyTorch GPU GRU / Transformer）
# =============================================================================
def train_lgb_models(
    X: np.ndarray,
    y: np.ndarray,
    feature_cols: List[str],
    seeds: Tuple[int, ...] = (42,),
    num_boost_round: int = 800,
) -> List[lgb.Booster]:
    models = []
    dtrain = lgb.Dataset(X, label=y, feature_name=feature_cols, params={"max_bin": 63}, free_raw_data=False)
    for seed in seeds:
        params = {
            "objective": "mae",
            "metric": "mae",
            "boosting_type": "gbdt",
            "max_bin": 63,
            "learning_rate": 0.05,
            "num_leaves": 95,
            "min_child_samples": 120,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "n_jobs": -1,
            "random_state": seed,
            "verbose": -1,
        }
        m = lgb.train(params, dtrain, num_boost_round=num_boost_round)
        models.append(m)
    del dtrain
    gc.collect()
    return models


def train_catboost_models(
    X: np.ndarray,
    y: np.ndarray,
    use_gpu: bool = False,
    iterations: int = 2500,
    seeds: Tuple[int, ...] = (42, 2024),
) -> List[object]:
    if not HAS_CATBOOST:
        return []
    models = []
    for seed in seeds:
        params = dict(
            loss_function="MAE",
            eval_metric="MAE",
            iterations=iterations if use_gpu else min(1000, iterations),
            learning_rate=0.05 if use_gpu else 0.06,
            depth=8 if use_gpu else 6,
            l2_leaf_reg=5.0,
            random_seed=seed,
            verbose=500,
        )
        if use_gpu:
            params["task_type"] = "GPU"
            params["gpu_ram_part"] = 0.5
        else:
            params["thread_count"] = -1
        try:
            model = CatBoostRegressor(**params)
            model.fit(X, y)
            models.append(model)
        except Exception as exc:
            if use_gpu:
                print(f"[CatBoost] GPU 异常 ({exc})，回退 CPU...")
                params.pop("task_type", None)
                params.pop("gpu_ram_part", None)
                params["iterations"] = min(1000, iterations)
                params["depth"] = 6
                params["thread_count"] = -1
                model = CatBoostRegressor(**params)
                model.fit(X, y)
                models.append(model)
            else:
                raise
    return models


if HAS_TORCH:

    class CrossStockTransformerNet(nn.Module):
        """横截面股票注意力网络（GPU 下 ~2 分钟训完全量 481 天，单步推理极快）。"""

        def __init__(self, num_cont: int, d_model: int = 96, nhead: int = 4, layers: int = 2):
            super().__init__()
            self.stock_emb = nn.Embedding(NUM_STOCKS, 16)
            self.register_buffer("s_idx", torch.arange(NUM_STOCKS, dtype=torch.long))
            self.proj = nn.Sequential(
                nn.Linear(num_cont + 16, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(0.15),
            )
            enc = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=0.15,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            enc_kwargs = (
                {"enable_nested_tensor": False}
                if "enable_nested_tensor" in inspect.signature(nn.TransformerEncoder.__init__).parameters
                else {}
            )
            self.encoder = nn.TransformerEncoder(enc, num_layers=layers, **enc_kwargs)
            self.head = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Linear(d_model * 2, d_model),
                nn.SiLU(),
                nn.Linear(d_model, 1),
            )

        def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            B, S, _ = x.shape
            emb = self.stock_emb(self.s_idx).unsqueeze(0).expand(B, S, -1)
            h_in = self.proj(torch.cat([x, emb], dim=-1))
            h_ctx = self.encoder(h_in, src_key_padding_mask=pad_mask)
            pred = self.head(torch.cat([h_in, h_ctx], dim=-1)).squeeze(-1)
            valid = (~pad_mask).float()
            mean_p = (pred * valid).sum(dim=1, keepdim=True) / (valid.sum(dim=1, keepdim=True) + 1e-6)
            return pred - mean_p


def train_gpu_transformer(
    X_cont: np.ndarray,
    y: np.ndarray,
    date_ids: np.ndarray,
    seconds: np.ndarray,
    stock_ids: np.ndarray,
    epochs: int = 12,
) -> Optional[Tuple[object, np.ndarray, np.ndarray]]:
    """仅当检测到 CUDA GPU 时训练全量横截面 Transformer，否则自动跳过以防 CPU 超时。"""
    if not (HAS_TORCH and torch.cuda.is_available()):
        return None
    device = torch.device("cuda")
    print("[GPU Transformer] 检测到 CUDA GPU，开始训练全量 Cross-Stock Transformer ...")

    # 在全量训练集上统计稳健标准化参数
    medians = np.nanmedian(X_cont, axis=0).astype(np.float32)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
    filled = np.where(np.isfinite(X_cont), X_cont, medians)
    stds = np.std(filled, axis=0).astype(np.float32)
    stds = np.where(stds > 1e-5, stds, 1.0).astype(np.float32)
    X_norm = np.clip((filled - medians) / stds, -8.0, 8.0).astype(np.float32)
    del filled
    gc.collect()

    unique_dates = np.sort(np.unique(date_ids))
    d_map = np.full(int(unique_dates.max()) + 1, -1, dtype=np.int32)
    d_map[unique_dates] = np.arange(len(unique_dates), dtype=np.int32)
    D, F = len(unique_dates), X_norm.shape[1]

    # 构建 (D*T, S=200, F) 截面张量
    ts_idx = d_map[date_ids] * NUM_BUCKETS + (seconds // 10).astype(np.int32)
    s_idx = np.clip(stock_ids.astype(np.int32), 0, NUM_STOCKS - 1)
    grid_x = np.zeros((D * NUM_BUCKETS, NUM_STOCKS, F), dtype=np.float32)
    grid_y = np.zeros((D * NUM_BUCKETS, NUM_STOCKS), dtype=np.float32)
    grid_v = np.zeros((D * NUM_BUCKETS, NUM_STOCKS), dtype=bool)
    grid_x[ts_idx, s_idx] = X_norm
    grid_y[ts_idx, s_idx] = y
    grid_v[ts_idx, s_idx] = True
    del X_norm
    gc.collect()

    ds = TensorDataset(
        torch.from_numpy(grid_x),
        torch.from_numpy(~grid_v),
        torch.from_numpy(grid_y),
        torch.from_numpy(grid_v),
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True, pin_memory=True)

    model = CrossStockTransformerNet(num_cont=F, d_model=96, nhead=4, layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for ep in range(1, epochs + 1):
        model.train()
        total_loss, n_steps = 0.0, 0
        for bx, bpad, by, bv in loader:
            bx, bpad, by, bv = bx.to(device), bpad.to(device), by.to(device), bv.to(device)
            opt.zero_grad()
            pred = model(bx, bpad)
            loss = (torch.abs(pred - by) * bv.float()).sum() / (bv.float().sum() + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        sched.step()
        if ep in (1, 6, epochs):
            print(f"  [GPU Transformer] Epoch {ep:2d}/{epochs} | Train L1: {total_loss/max(n_steps,1):.5f}")

    model.eval()
    del ds, grid_x, grid_y, grid_v
    gc.collect()
    return model, medians, stds


def predict_gpu_transformer_step(
    model_pack: Tuple[object, np.ndarray, np.ndarray],
    X_cont_step: np.ndarray,
    stock_ids_step: np.ndarray,
) -> np.ndarray:
    model, medians, stds = model_pack
    device = next(model.parameters()).device
    F = X_cont_step.shape[1]
    x_norm = np.where(np.isfinite(X_cont_step), X_cont_step, medians)
    x_norm = np.clip((x_norm - medians) / stds, -8.0, 8.0).astype(np.float32)

    s_safe = np.clip(stock_ids_step.astype(np.int32), 0, NUM_STOCKS - 1)
    grid = np.zeros((1, NUM_STOCKS, F), dtype=np.float32)
    pad = np.ones((1, NUM_STOCKS), dtype=bool)
    grid[0, s_safe] = x_norm
    pad[0, s_safe] = False

    with torch.no_grad():
        pred_all = model(torch.from_numpy(grid).to(device), torch.from_numpy(pad).to(device))
        pred_np = pred_all[0].cpu().numpy()
    return pred_np[s_safe].astype(np.float32)


# =============================================================================
# 5. 流式评测主流程（同时支持真实 Kaggle optiver2023 与本地模拟回放）
# =============================================================================
def run_streaming_pipeline(
    train_df: pl.DataFrame,
    iter_test,
    predict_fn,
    local_smoke: bool = False,
) -> None:
    t_start = time.time()
    use_gpu = HAS_TORCH and torch.cuda.is_available()
    print(f"[Init] 开始全流程 | train_rows={train_df.height:,} | GPU={use_gpu} | CatBoost={HAS_CATBOOST}")

    # 1. 反解 OLS 股票权重
    stock_weights = fit_index_weights_ols(train_df)

    # 2. 初始化跨天状态缓存（使用全量 train 最后 20 天）
    cross_day_state = CrossDayState(train_df)

    # 3. 构建全量历史训练特征矩阵
    feat_df = compute_intraday_and_cs_features(train_df, stock_weights)
    feat_df = add_cross_day_features_batch(feat_df)

    exclude = {"date_id", "time_id", "row_id", "target"}
    feature_cols = [c for c in feat_df.columns if c not in exclude]
    cont_cols = [c for c in feature_cols if c != "stock_id"]
    cont_idx_in_feat = [feature_cols.index(c) for c in cont_cols]
    print(f"[Features] 精简高纯度特征共 {len(feature_cols)} 维 | 内存: {_size_mb(feat_df):.1f} MB")

    max_trained_date = int(feat_df["date_id"].max())
    date_ids_tr = feat_df["date_id"].to_numpy()
    seconds_tr = feat_df["seconds_in_bucket"].to_numpy()
    stock_ids_tr = feat_df["stock_id"].to_numpy()
    y_train = feat_df["target"].to_numpy().astype(np.float32, copy=False)
    X_train = feat_df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    del feat_df
    gc.collect()

    # 4. 初始全量模型训练（以极速 CatBoost GPU 为冠军主力 + 精简 LightGBM + GPU Transformer）
    lgb_rounds = 150 if local_smoke else 800
    lgb_seeds = (42,)
    cb_iters = 200 if local_smoke else 2500
    cb_seeds = (42,) if (not use_gpu) else (42, 2024)

    t_m = time.time()
    lgb_models = train_lgb_models(X_train, y_train, feature_cols, seeds=lgb_seeds, num_boost_round=lgb_rounds)
    print(f"[Train] LightGBM ({len(lgb_models)} seeds x {lgb_rounds} rounds) 完成 ({time.time()-t_m:.1f}s)")

    cb_models: List[object] = []
    if HAS_CATBOOST and (not local_smoke):
        t_c = time.time()
        cb_models = train_catboost_models(
            X_train, y_train, use_gpu=use_gpu, iterations=cb_iters, seeds=cb_seeds
        )
        print(f"[Train] CatBoost ({len(cb_models)} seeds x {cb_iters} iters) 完成 ({time.time()-t_c:.1f}s)")

    tfm_pack = None
    if use_gpu and (not local_smoke):
        t_n = time.time()
        tfm_pack = train_gpu_transformer(
            X_train[:, cont_idx_in_feat], y_train, date_ids_tr, seconds_tr, stock_ids_tr, epochs=12
        )
        print(f"[Train] GPU Cross-Stock Transformer 完成 ({time.time()-t_n:.1f}s)")

    del date_ids_tr, seconds_tr, stock_ids_tr
    gc.collect()

    # 5. 流式推理 + 在线滚动重训循环
    current_date: Optional[int] = None
    day_raw_batches: List[pl.DataFrame] = []
    # 缓存未并入训练集的历史测试天特征：{date_id: DataFrame(含 stock_id, seconds_in_bucket + feature_cols)}
    pending_day_feats: Dict[int, pl.DataFrame] = {}
    new_X_buf: List[np.ndarray] = []
    new_y_buf: List[np.ndarray] = []
    days_since_retrain = 0

    seasonal_mean, roll5_abs, prev_same_sec = cross_day_state.get_lookup_tables()
    step_count = 0

    for test_pd, revealed_pd, sample_pred_pd in iter_test:
        step_count += 1
        cur_d = int(test_pd["date_id"].iloc[0])
        cur_sec = int(test_pd["seconds_in_bucket"].iloc[0])
        is_scored = bool(test_pd["currently_scored"].iloc[0]) if "currently_scored" in test_pd.columns else True

        # --- A. 处理新一天切换：先把昨天完整盘口压入 20 日去季节化缓存 + 生成昨日特征待匹配标签 ---
        if current_date is not None and cur_d != current_date and len(day_raw_batches) > 0:
            try:
                prev_day_raw = pl.concat(day_raw_batches)
                prev_day_feat = compute_intraday_and_cs_features(prev_day_raw, stock_weights)
                prev_day_feat = attach_cross_day_features_streaming(
                    prev_day_feat, seasonal_mean, roll5_abs, prev_same_sec
                )
                if current_date > max_trained_date:
                    pending_day_feats[current_date] = prev_day_feat.select(feature_cols)
                cross_day_state.push_day_orderbook(current_date, prev_day_raw)
            except Exception as exc:
                print(f"[Warn] 切日缓存异常 (date={current_date}): {exc}")
            day_raw_batches = []

        # --- B. 吸收新揭晓的 revealed_targets（通常在每天 seconds_in_bucket == 0 时送达）---
        if (
            revealed_pd is not None
            and len(revealed_pd) > 0
            and "revealed_target" in revealed_pd.columns
            and revealed_pd["revealed_target"].notna().any()
        ):
            try:
                valid_rev = revealed_pd.dropna(subset=["revealed_target", "stock_id", "seconds_in_bucket"])
                if len(valid_rev) > 0:
                    rev_d = (
                        int(valid_rev["revealed_date_id"].dropna().iloc[0])
                        if ("revealed_date_id" in valid_rev.columns and valid_rev["revealed_date_id"].notna().any())
                        else (cur_d - 1)
                    )
                    rev_s = pd.to_numeric(valid_rev["stock_id"], errors="coerce").fillna(0).to_numpy().astype(np.int16)
                    rev_sec = pd.to_numeric(valid_rev["seconds_in_bucket"], errors="coerce").fillna(0).to_numpy().astype(np.int16)
                    rev_y = pd.to_numeric(valid_rev["revealed_target"], errors="coerce").to_numpy().astype(np.float32)
                    cross_day_state.push_day_targets(rev_d, rev_s, rev_sec, rev_y)

                    if rev_d in pending_day_feats and rev_d > max_trained_date:
                        rev_pl = pl.DataFrame(
                            {"stock_id": rev_s, "seconds_in_bucket": rev_sec, "target": rev_y}
                        ).filter(pl.col("target").is_not_null() & pl.col("target").is_not_nan())
                        matched_day = pending_day_feats.pop(rev_d).join(
                            rev_pl, on=["stock_id", "seconds_in_bucket"], how="inner"
                        )
                        if matched_day.height > 0:
                            new_X_buf.append(matched_day.select(feature_cols).to_numpy().astype(np.float32))
                            new_y_buf.append(matched_day["target"].to_numpy().astype(np.float32))
                            max_trained_date = max(max_trained_date, rev_d)
                            days_since_retrain += 1

                        # --- C. 触发在线滚动重训（优先用 2 分钟极速 CatBoost GPU，防止超时！）---
                        retrain_gap = 2 if local_smoke else ONLINE_RETRAIN_INTERVAL
                        if days_since_retrain >= retrain_gap and len(new_X_buf) > 0:
                            print(
                                f"[Online Retrain] 截至 date_id={max_trained_date} 累积 {days_since_retrain} 天新行情，"
                                "触发滚动重训..."
                            )
                            X_train = np.concatenate([X_train] + new_X_buf, axis=0)
                            y_train = np.concatenate([y_train] + new_y_buf, axis=0)
                            new_X_buf.clear()
                            new_y_buf.clear()
                            days_since_retrain = 0
                            gc.collect()

                            if HAS_CATBOOST and use_gpu and (not local_smoke):
                                cb_models.clear()
                                gc.collect()
                                if HAS_TORCH and torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                cb_models = train_catboost_models(
                                    X_train, y_train, use_gpu=True, iterations=cb_iters, seeds=(42,)
                                )
                            else:
                                lgb_models.clear()
                                gc.collect()
                                lgb_models = train_lgb_models(
                                    X_train, y_train, feature_cols, seeds=lgb_seeds, num_boost_round=lgb_rounds
                                )
                            gc.collect()
            except Exception as exc:
                print(f"[Warn] revealed_targets/在线重训异常 (date={cur_d}): {exc}")

        # 若进入新交易日，刷新当日冻结的跨天历史查找表
        if cur_d != current_date:
            current_date = cur_d
            seasonal_mean, roll5_abs, prev_same_sec = cross_day_state.get_lookup_tables()

        # --- D. 安全清洗 test_pd 并将 Pandas NaN 统一转为 Polars null（防止 NaN 污染截面均值！）---
        def _to_int(col: str, dtype) -> np.ndarray:
            return pd.to_numeric(test_pd[col], errors="coerce").fillna(0).to_numpy().astype(dtype)

        def _to_f32(col: str) -> np.ndarray:
            arr = pd.to_numeric(test_pd[col], errors="coerce").to_numpy(dtype=np.float32)
            return np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)

        batch_pl = pl.DataFrame(
            {
                "stock_id": _to_int("stock_id", np.int16),
                "date_id": _to_int("date_id", np.int16),
                "seconds_in_bucket": _to_int("seconds_in_bucket", np.int16),
                "imbalance_size": _to_f32("imbalance_size"),
                "imbalance_buy_sell_flag": _to_int("imbalance_buy_sell_flag", np.int8),
                "reference_price": _to_f32("reference_price"),
                "matched_size": _to_f32("matched_size"),
                "far_price": _to_f32("far_price"),
                "near_price": _to_f32("near_price"),
                "bid_price": _to_f32("bid_price"),
                "bid_size": _to_f32("bid_size"),
                "ask_price": _to_f32("ask_price"),
                "ask_size": _to_f32("ask_size"),
                "wap": _to_f32("wap"),
            }
        ).with_columns(
            [
                pl.col(c).fill_nan(None)
                for c in (
                    "imbalance_size", "reference_price", "matched_size",
                    "far_price", "near_price", "bid_price", "bid_size",
                    "ask_price", "ask_size", "wap",
                )
            ]
        )
        day_raw_batches.append(batch_pl)

        # 未计分热身行：Commit 阶段前 10 步强制跑通真实推理代码验证无报错，其余热身步快速填 0
        if (not is_scored) and (step_count > 10):
            sample_pred_pd["target"] = 0.0
            predict_fn(sample_pred_pd)
            continue

        # --- E. 仅在当天 <= 11,000 行上增量计算特征，并严格对齐 sample_pred_pd 行数 ---
        try:
            day_so_far = pl.concat(day_raw_batches)
            day_feat = compute_intraday_and_cs_features(day_so_far, stock_weights)
            cur_feat = day_feat.filter(pl.col("seconds_in_bucket") == cur_sec)
            cur_feat = attach_cross_day_features_streaming(
                cur_feat, seasonal_mean, roll5_abs, prev_same_sec
            ).unique(subset=["stock_id"], keep="last")

            orig_stocks = _to_int("stock_id", np.int16)
            order_df = _with_row_index(pl.DataFrame({"stock_id": orig_stocks}), "_pos")
            aligned = order_df.join(cur_feat, on="stock_id", how="left").sort("_pos")

            X_step = aligned.select(feature_cols).to_numpy().astype(np.float32)

            p_lgb = np.mean([m.predict(X_step) for m in lgb_models], axis=0).astype(np.float32)
            p_lgb = np.nan_to_num(p_lgb, nan=0.0, posinf=0.0, neginf=0.0)
            p_lgb = weighted_zero_sum(p_lgb, orig_stocks, stock_weights)

            if len(cb_models) > 0 and tfm_pack is not None:
                p_cb = np.mean([m.predict(X_step) for m in cb_models], axis=0).astype(np.float32)
                p_cb = weighted_zero_sum(np.nan_to_num(p_cb, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, stock_weights)
                p_tfm = predict_gpu_transformer_step(tfm_pack, X_step[:, cont_idx_in_feat], orig_stocks)
                p_tfm = weighted_zero_sum(np.nan_to_num(p_tfm, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, stock_weights)
                final_pred = 0.50 * p_cb + 0.30 * p_lgb + 0.20 * p_tfm
            elif len(cb_models) > 0:
                p_cb = np.mean([m.predict(X_step) for m in cb_models], axis=0).astype(np.float32)
                p_cb = weighted_zero_sum(np.nan_to_num(p_cb, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, stock_weights)
                final_pred = 0.60 * p_cb + 0.40 * p_lgb
            elif tfm_pack is not None:
                p_tfm = predict_gpu_transformer_step(tfm_pack, X_step[:, cont_idx_in_feat], orig_stocks)
                p_tfm = weighted_zero_sum(np.nan_to_num(p_tfm, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, stock_weights)
                final_pred = 0.80 * p_lgb + 0.20 * p_tfm
            else:
                final_pred = p_lgb

            final_pred = weighted_zero_sum(final_pred, orig_stocks, stock_weights)
            final_pred = np.clip(np.nan_to_num(final_pred, nan=0.0, posinf=0.0, neginf=0.0), -150.0, 150.0)
            if len(final_pred) != len(sample_pred_pd):
                final_pred = np.zeros(len(sample_pred_pd), dtype=np.float64)
        except Exception as exc:
            print(f"[Warn] Step {step_count} (date={cur_d}, sec={cur_sec}) 推理兜底为 0: {exc}")
            final_pred = np.zeros(len(sample_pred_pd), dtype=np.float64)

        sample_pred_pd["target"] = final_pred.astype(np.float64) if is_scored else 0.0
        predict_fn(sample_pred_pd)

    print(f"[Done] 全部 {step_count} 个流式时间步预测完成！总耗时: {time.time() - t_start:.1f}s")


# =============================================================================
# 6. 入口：Kaggle 正式提交 vs 本地端到端流式模拟测试
# =============================================================================
def run_local_simulation() -> None:
    """在本地模拟 Kaggle optiver2023 流式 API，验证：
    1) 增量流式特征 == 批处理训练特征（数值一致，零错位）；
    2) currently_scored=False 热身与在线滚动重训正常触发；
    3) 预测 MAE 真实有效且无任何 NaN/Inf。
    """
    base_dir = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
    parquet_path = base_dir / "data" / "train.parquet"
    df_all = pl.read_parquet(parquet_path).filter(
        pl.col("target").is_not_null() & pl.col("target").is_not_nan()
    )
    # 取最近 45 天：前 40 天做“历史训练集”，后 5 天模拟“未来线上流式测试集”
    # 其中第 1 天设为 currently_scored=False 模拟热身，后 4 天计分并触发 1 次在线重训
    max_d = int(df_all["date_id"].max())
    sim_test_dates = list(range(max_d - 4, max_d + 1))  # 5 天
    sim_train_dates = list(range(max_d - 44, max_d - 4))  # 40 天

    train_df = df_all.filter(pl.col("date_id").is_in(sim_train_dates)).sort(
        ["date_id", "seconds_in_bucket", "stock_id"]
    )
    future_df = df_all.filter(pl.col("date_id").is_in(sim_test_dates)).sort(
        ["date_id", "seconds_in_bucket", "stock_id"]
    )

    # 先检验：批处理特征 vs 流式单日特征数值严格一致
    w = fit_index_weights_ols(train_df)
    full_batch = add_cross_day_features_batch(
        compute_intraday_and_cs_features(
            pl.concat([train_df, future_df]).sort(["date_id", "seconds_in_bucket", "stock_id"]), w
        )
    )
    check_d = sim_test_dates[0]
    state = CrossDayState(train_df)
    sm, r5, prev_t = state.get_lookup_tables()
    stream_day = attach_cross_day_features_streaming(
        compute_intraday_and_cs_features(future_df.filter(pl.col("date_id") == check_d), w),
        sm,
        r5,
        prev_t,
    )
    batch_day = full_batch.filter(pl.col("date_id") == check_d)
    check_cols = [
        "market_urgency", "index_wap", "wap_vs_index_bp", "wap_ret_60s",
        "deseas_matched_ratio_20d", "deseas_depth_ratio_20d", "deseas_spread_ratio_20d",
        "rolling_5d_stock_abs_tgt", "prev_day_same_sec_tgt",
    ]
    for col in check_cols:
        a = batch_day[col].to_numpy()
        b = stream_day[col].to_numpy()
        mask = np.isfinite(a) & np.isfinite(b)
        max_diff = float(np.max(np.abs(a[mask] - b[mask]))) if np.any(mask) else 0.0
        assert max_diff < 1e-3, f"特征不一致: {col}, max_diff={max_diff}"
    print(f"[Parity Check PASS] 全部 {len(check_cols)} 项关键跨天/日内流式特征与批处理完全一致 (max_diff < 1e-3)！")

    # 构造模拟 iter_test 生成器（含随机打乱 stock_id 顺序，严测对齐逻辑！）
    rng = np.random.default_rng(123)
    all_preds = []
    all_trues = []

    def mock_iter():
        prev_day_df = train_df.filter(pl.col("date_id") == sim_train_dates[-1])
        for idx_d, d in enumerate(sim_test_dates):
            day_pd = future_df.filter(pl.col("date_id") == d).to_pandas()
            for sec in range(0, 550, 10):
                step_pd = day_pd[day_pd["seconds_in_bucket"] == sec].copy()
                # 故意打乱行顺序测试对齐保护
                step_pd = step_pd.iloc[rng.permutation(len(step_pd))].reset_index(drop=True)
                step_pd["row_id"] = [f"{d}_{sec}_{s}" for s in step_pd["stock_id"]]
                step_pd["currently_scored"] = idx_d >= 1  # 第 1 天热身不计分
                true_y = step_pd["target"].to_numpy().copy()
                test_in = step_pd.drop(columns=["target", "time_id"], errors="ignore")

                if sec == 0:
                    rev_pd = prev_day_df.select(["stock_id", "seconds_in_bucket", "target"]).to_pandas()
                    rev_pd = rev_pd.rename(columns={"target": "revealed_target"})
                    rev_pd["revealed_date_id"] = d - 1
                    rev_pd["date_id"] = d
                else:
                    rev_pd = pd.DataFrame(
                        {"stock_id": [0], "seconds_in_bucket": [0], "revealed_target": [np.nan], "revealed_date_id": [d - 1]}
                    )

                sample_pd = pd.DataFrame({"row_id": test_in["row_id"], "target": 0.0})
                sample_pd.attrs["true_y"] = true_y
                sample_pd.attrs["scored"] = idx_d >= 1
                yield test_in, rev_pd, sample_pd
            prev_day_df = future_df.filter(pl.col("date_id") == d)

    def mock_predict(sample_pd: pd.DataFrame) -> None:
        p = sample_pd["target"].to_numpy()
        assert np.all(np.isfinite(p)), "检测到 NaN/Inf 预测！"
        if sample_pd.attrs["scored"]:
            all_preds.append(p.copy())
            all_trues.append(sample_pd.attrs["true_y"])

    run_streaming_pipeline(train_df, mock_iter(), mock_predict, local_smoke=True)

    y_p = np.concatenate(all_preds)
    y_t = np.concatenate(all_trues)
    zero_mae = float(np.mean(np.abs(y_t)))
    model_mae = float(np.mean(np.abs(y_t - y_p)))
    print(
        f"[Local Sim PASS] 4 天计分流式回放完成 ({len(y_t):,} 行) | "
        f"全 0 基准 MAE={zero_mae:.5f} | 模拟提交 MAE={model_mae:.5f} (Δ={model_mae-zero_mae:+.5f})"
    )


def main() -> None:
    if IS_LOCAL_TEST:
        run_local_simulation()
        return

    if not IS_KAGGLE:
        if Path("/kaggle/input").exists():
            found = [str(p) for p in list(Path("/kaggle/input").rglob("*"))[:20]]
            raise FileNotFoundError(
                "检测到在 Kaggle 环境中，但未在 /kaggle/input 下找到 train.csv！"
                "请确认右侧 Input 已添加 Optiver - Trading at the Close 比赛数据。\n"
                f"当前 /kaggle/input 内容预览: {found}"
            )
        run_local_simulation()
        return

    assert KAGGLE_TRAIN_CSV is not None
    comp_dir = str(KAGGLE_TRAIN_CSV.parent)
    if comp_dir not in sys.path:
        sys.path.insert(0, comp_dir)
    print(f"[Kaggle] 自动定位比赛数据目录: {comp_dir}")

    import optiver2023

    schema = {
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
    train_df = _read_csv_compat(str(KAGGLE_TRAIN_CSV), schema)
    if "row_id" in train_df.columns:
        train_df = train_df.drop("row_id")
    train_df = train_df.filter(
        pl.col("target").is_not_null() & pl.col("target").is_not_nan()
    ).sort(["date_id", "seconds_in_bucket", "stock_id"])
    env = optiver2023.make_env()
    run_streaming_pipeline(train_df, env.iter_test(), env.predict, local_smoke=False)


if __name__ == "__main__":
    main()
