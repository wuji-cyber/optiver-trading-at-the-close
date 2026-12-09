"""
Optiver - Trading at the Close | 单文件 Kaggle Late Submission 冠军配方脚本 (V3 纯 GPU 自动早停校准版)
====================================================================================================
相比 V2（Private MAE = 5.4613，Commit 耗时 2 小时、私榜总等待 5 小时）的 5 项核心重构：
1. [全 GPU 架构，提速 4 倍] 砍掉占用 100 分钟的慢速 CPU LightGBM，将全部算力集中给 GPU 黄金四模：
   42% CatBoost GPU + 18% XGBoost GPU + 22% Cross-Stock Transformer + 18% Causal Temporal GRU
   （60% 双异构 GPU 树 + 40% 双轴深度 NN，Commit 从 2h 降至 ~25min，私榜总耗时 <2h！）。
2. [特征升级 92 -> 117 维] 经本地严格 3 折时序 CV 消融（07_v3_ablation.py），淘汰冗余稀释的 Block F，
   收编冠军 hyd 核心 Block E（纳斯达克 300s/480s 制度三阶段相对起点与零泄露 rolling_mean(100) 因果均值，
   正数用比值、可正可负用差值杜绝 /0 爆 inf），无 Time-Decay 单模型 3 折 CV 再降 Δ=-0.00358 至 5.72147 (3/3 折全胜！)。
3. [彻底根治“硬猜树的棵数”] 训练前自动留最后 45 天做严格时序 Holdout 考官，对 CatBoost GPU 和 XGBoost GPU
   各自挂 Early Stopping 实测验证集最低拐点 best_iteration，再按 best_iter * 1.12 全量 100% 拟合！
4. [温和 Time-Decay (min_w=0.70)] 缓解 V2 (min_w=0.40) 过度压低历史体制权重导致的跨期泛化损失。
5. [高质量 12 日全族在线重训] 对齐第 1 名 hyd 的 12 日更新节奏：动态刷新 120 日滑窗 OLS 后处理权重 +
   保持 2-seed CatBoost GPU & 2-seed XGBoost GPU 重训（消除 V2 退化为单 seed 的方差反噬！）+
   Transformer & GRU 混合回放缓存 3-Epoch 增量微调。

使用说明：
1. 在 Kaggle 复刻 2023 官方环境 Notebook（Pin to original environment 2023-09-01，Accelerator: GPU T4 x2，Internet off）。
2. 将本文件全部代码贴入一个 Code Cell，Save & Run All (Commit) 后提交 Late Submission。
3. 本地运行 `python3 scripts/kaggle_late_submission.py --local-test` 可验证全部 117 维特征批流一致性与端到端回放。
"""

import gc
import inspect
import math
import sys
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import Ridge

# =============================================================================
# Polars 0.18 / 0.19 / 0.20 / 1.x / 2.x 跨版本兼容辅助（防止 Kaggle 2023 镜像报错）
# =============================================================================
_ROLLING_MIN_KEY = (
    "min_samples"
    if "min_samples" in inspect.signature(pl.Expr.rolling_mean).parameters
    else "min_periods"
)


def _rolling_mean(expr: pl.Expr, window_size: int, min_n: int) -> pl.Expr:
    return expr.rolling_mean(window_size, **{_ROLLING_MIN_KEY: min_n})


def _rolling_std(expr: pl.Expr, window_size: int, min_n: int) -> pl.Expr:
    return expr.rolling_std(window_size, **{_ROLLING_MIN_KEY: min_n})


def _cum_min(expr: pl.Expr) -> pl.Expr:
    return expr.cum_min() if hasattr(expr, "cum_min") else expr.cummin()


def _cum_max(expr: pl.Expr) -> pl.Expr:
    return expr.cum_max() if hasattr(expr, "cum_max") else expr.cummax()


def _cum_sum(expr: pl.Expr) -> pl.Expr:
    return expr.cum_sum() if hasattr(expr, "cum_sum") else expr.cumsum()


def _group_by(df: pl.DataFrame, by):
    return df.group_by(by) if hasattr(df, "group_by") else df.groupby(by)


def _max_horiz(*exprs: pl.Expr) -> pl.Expr:
    return pl.max_horizontal(*exprs) if hasattr(pl, "max_horizontal") else pl.max(list(exprs))


def _min_horiz(*exprs: pl.Expr) -> pl.Expr:
    return pl.min_horizontal(*exprs) if hasattr(pl, "min_horizontal") else pl.min(list(exprs))


def _log1p(expr: pl.Expr) -> pl.Expr:
    return (expr.clip(0.0, 1e15) + 1.0).log()


def _size_mb(df: pl.DataFrame) -> float:
    try:
        return float(df.estimated_size("mb"))
    except TypeError:
        return float(df.estimated_size()) / (1024.0 * 1024.0)


def _with_row_index(df: pl.DataFrame, name: str) -> pl.DataFrame:
    return df.with_row_index(name) if hasattr(df, "with_row_index") else df.with_row_count(name)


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
    import xgboost as xgb

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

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

SELECTED_TRIPLETS = [
    ("ask_price", "bid_price", "wap"),
    ("reference_price", "ask_price", "bid_price"),
    ("imbalance_size", "bid_size", "ask_size"),
    ("matched_size", "bid_size", "ask_size"),
]

# V3 关键超参（彻底告别硬猜棵数：由最近 45 天时序 Holdout 自动早停实测！）
CALIBRATION_VAL_DAYS = 45       # 初始校准留最后 45 天当验证考官
ONLINE_RETRAIN_INTERVAL = 12    # 对齐第 1 名 hyd 的 12 日高频全族在线重训节奏
OLS_WINDOW_DAYS = 120           # 120 日滑窗 OLS 权重 (R²=1.000000)
TIME_DECAY_MIN_WEIGHT = 0.70    # 温和指数时间衰减（保护跨周期稳健性）


def compute_time_decay_weights(
    date_ids: np.ndarray, min_weight: float = TIME_DECAY_MIN_WEIGHT
) -> np.ndarray:
    """对训练集按 date_id 计算温和指数时间衰减权重：w(d) = exp(-lam * (d_max - d) / span)。"""
    d = date_ids.astype(np.float32)
    d_min = float(d.min())
    d_max = float(d.max())
    span = max(d_max - d_min, 1.0)
    lam = -math.log(max(min_weight, 1e-3))
    return np.exp(-lam * (d_max - d) / span).astype(np.float32)


# =============================================================================
# 1. OLS 逆向破解合成指数 200 只股票权重（支持初始拟合与线上 120 天滑窗动态刷新）
# =============================================================================
def fit_index_weights_ols(
    df_train: pl.DataFrame, recent_days: Optional[int] = OLS_WINDOW_DAYS, verbose: bool = True
) -> np.ndarray:
    work = df_train
    if recent_days is not None:
        max_d = int(df_train["date_id"].max())
        work = df_train.filter(pl.col("date_id") > max_d - recent_days)
        if work.height < 50_000:
            work = df_train

    sub = (
        work.sort(["date_id", "stock_id", "seconds_in_bucket"])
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
    s_clip = np.clip(joined["stock_id"].to_numpy().astype(np.int32), 0, NUM_STOCKS - 1)
    X[joined["ts_idx"].to_numpy(), s_clip] = joined["stock_ret"].to_numpy()
    y = ts_df["y_index"].to_numpy()
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)

    reg = Ridge(alpha=1e-2, fit_intercept=False, positive=True)
    reg.fit(X[valid], y[valid])
    w = reg.coef_.astype(np.float32)
    w_sum = float(w.sum())
    if w_sum <= 1e-6:
        w = np.full(NUM_STOCKS, 1.0 / NUM_STOCKS, dtype=np.float32)
    else:
        w = w / w_sum
    if verbose:
        pred_y = X[valid] @ w.astype(np.float64)
        ss_res = float(np.sum((y[valid] - pred_y) ** 2))
        ss_tot = float(np.sum((y[valid] - np.mean(y[valid])) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        print(
            f"[OLS Weights] 反解 200 股权重完成 (n_ts={int(valid.sum()):,}, R²={r2:.6f}): "
            f"min={w.min():.5f}, max={w.max():.5f}, sum={w.sum():.4f}"
        )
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
# 2. V3 统一特征构造器（117 维：V2 92 维 + 冠军 hyd 300s/480s 三阶段 Block E 25 维）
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
    """计算仅依赖当天数据与固定特征权重的全部 109 维盘口、日内时序、OLS 截面与 300s/480s 三阶段特征。"""
    w_df = pl.DataFrame(
        {
            "stock_id": np.arange(NUM_STOCKS, dtype=np.int16),
            "stock_weight": stock_weights.astype(np.float32),
        }
    )
    df = df.join(w_df, on="stock_id", how="left").sort(
        ["date_id", "seconds_in_bucket", "stock_id"]
    )

    # 1. 盘口微观结构（V1 精简底座）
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
            # 纳斯达克尾盘三阶段制度编码：0(<300s 预热) / 1(300-470s 15:55截单) / 2(>=480s 15:58冲刺)
            pl.when(pl.col("seconds_in_bucket") < 300)
            .then(0)
            .when(pl.col("seconds_in_bucket") < 480)
            .then(1)
            .otherwise(2)
            .cast(pl.Int8)
            .alias("sec_stage_group"),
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

    # 3. 多尺度日内序列特征 + V2 Block A 日内开盘锚点 & 极值通道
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
            (
                (pl.col("wap") / (pl.col("wap").first().over(["date_id", "stock_id"]) + EPS) - 1.0)
                * 1e4
            )
            .cast(pl.Float32)
            .alias("wap_vs_open_bp"),
            (
                (pl.col("wap") - _cum_min(pl.col("wap")).over(["date_id", "stock_id"]))
                / (
                    _cum_max(pl.col("wap")).over(["date_id", "stock_id"])
                    - _cum_min(pl.col("wap")).over(["date_id", "stock_id"])
                    + 1e-6
                )
            )
            .clip(0.0, 1.0)
            .cast(pl.Float32)
            .alias("wap_intraday_pos"),
            (
                _cum_sum(pl.col("signed_imbalance_ratio").fill_null(0.0)).over(["date_id", "stock_id"])
                / (pl.col("seconds_in_bucket").cast(pl.Float32) / 10.0 + 1.0)
            )
            .cast(pl.Float32)
            .alias("cum_mean_signed_imb"),
            (
                (pl.col("matched_size") - pl.col("matched_size").shift(1).over(["date_id", "stock_id"]))
                / (pl.col("matched_size") + EPS)
            )
            .clip(-5.0, 5.0)
            .cast(pl.Float32)
            .alias("matched_surge_10s"),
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
            (pl.col("wap_ret_10s") - pl.col("wap_ret_60s") / 6.0)
            .cast(pl.Float32)
            .alias("wap_accel_10s_60s"),
        ]
    )

    # 4. OLS 加权合成指数 & 横截面相对强弱特征 + V2 Block C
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
            ((pl.col("wap_vs_open_bp") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum)
            .cast(pl.Float32)
            .alias("index_wap_vs_open_bp"),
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
            (
                (pl.col("imbalance_buy_sell_flag") * pl.col("imbalance_size"))
                / (pl.col("bid_size") + pl.col("ask_size") + EPS)
            )
            .clip(-50.0, 50.0)
            .cast(pl.Float32)
            .alias("imbalance_to_depth"),
            (_log1p(pl.col("bid_size")) - _log1p(pl.col("ask_size")))
            .cast(pl.Float32)
            .alias("log_bid_ask_size_diff"),
            (((pl.col("mid_price") / (pl.col("reference_price") + EPS)) - 1.0) * 1e4)
            .clip(-500.0, 500.0)
            .cast(pl.Float32)
            .alias("mid_vs_ref_bp"),
            (pl.col("imbalance_size") / (pl.col("imbalance_size").sum().over(cs_keys) + EPS))
            .cast(pl.Float32)
            .alias("imbalance_market_share"),
            (pl.col("matched_size") / (pl.col("matched_size").sum().over(cs_keys) + EPS))
            .cast(pl.Float32)
            .alias("matched_market_share"),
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
            (pl.col("wap_vs_open_bp") - pl.col("index_wap_vs_open_bp"))
            .cast(pl.Float32)
            .alias("wap_vs_open_rel_index"),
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

    # 5. V3 Block E：冠军 hyd 纳斯达克 300s/480s 三阶段特征（本地严格 3 折 CV 再降 Δ=-0.00358, 3/3 折全胜！）
    # 严格零泄露：rolling_mean(100, min_periods=1) 在最大长度 30 的阶段内即为严格因果 Expanding Mean
    stage_keys = ["date_id", "sec_stage_group", "stock_id"]
    pos_stage_cols = [
        "wap", "bid_price", "ask_price", "reference_price",
        "spread", "log_depth", "log_matched_size",
    ]
    signed_stage_cols = [
        "wap_vs_index_bp", "liquidity_imbalance",
        "signed_imbalance_ratio", "market_urgency", "ref_wap_diff",
    ]
    stage_exprs: List[pl.Expr] = []
    for col in pos_stage_cols:
        stage_exprs.append(
            (pl.col(col).first().over(stage_keys) / (pl.col(col) + EPS))
            .clip(0.0, 10.0)
            .cast(pl.Float32)
            .alias(f"{col}_stg_first_ratio")
        )
        stage_exprs.append(
            (_rolling_mean(pl.col(col), 100, 1).over(stage_keys) / (pl.col(col) + EPS))
            .clip(0.0, 10.0)
            .cast(pl.Float32)
            .alias(f"{col}_stg_expmean_ratio")
        )
    for col in signed_stage_cols:
        stage_exprs.append(
            (pl.col(col) - pl.col(col).first().over(stage_keys))
            .cast(pl.Float32)
            .alias(f"{col}_stg_first_diff")
        )
        stage_exprs.append(
            (pl.col(col) - _rolling_mean(pl.col(col), 100, 1).over(stage_keys))
            .cast(pl.Float32)
            .alias(f"{col}_stg_expmean_diff")
        )
    df = df.with_columns(stage_exprs)
    return df


def add_cross_day_features_batch(df: pl.DataFrame) -> pl.DataFrame:
    """在历史训练集上批量添加【严格因果 shift(1)】的 8 维跨天特征。"""
    df = df.sort(["date_id", "seconds_in_bucket", "stock_id"])

    df = df.with_columns(
        [
            _rolling_mean(pl.col("matched_size"), 20, 1)
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("_hist20_matched"),
            _rolling_mean(pl.col("bid_size") + pl.col("ask_size"), 20, 1)
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("_hist20_depth"),
            _rolling_mean(pl.col("spread"), 20, 1)
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("hist_20d_spread_mean"),
            _rolling_mean(pl.col("log_depth"), 20, 1)
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("hist_20d_log_depth_mean"),
        ]
    ).with_columns(
        [
            (pl.col("matched_size") / (pl.col("_hist20_matched") + EPS))
            .clip(0.0, 20.0)
            .cast(pl.Float32)
            .alias("deseas_matched_ratio_20d"),
            ((pl.col("bid_size") + pl.col("ask_size")) / (pl.col("_hist20_depth") + EPS))
            .clip(0.0, 20.0)
            .cast(pl.Float32)
            .alias("deseas_depth_ratio_20d"),
            (pl.col("spread") / (pl.col("hist_20d_spread_mean") + EPS))
            .clip(0.0, 20.0)
            .cast(pl.Float32)
            .alias("deseas_spread_ratio_20d"),
        ]
    ).drop(["_hist20_matched", "_hist20_depth"])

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
            [
                pl.col("target")
                .shift(1)
                .over(["stock_id", "seconds_in_bucket"])
                .cast(pl.Float32)
                .alias("prev_day_same_sec_tgt"),
                _rolling_mean(pl.col("target"), 5, 1)
                .shift(1)
                .over(["stock_id", "seconds_in_bucket"])
                .cast(pl.Float32)
                .alias("roll5_same_sec_tgt"),
            ]
        )
    )
    return df


# =============================================================================
# 3. O(1) 增量跨天状态缓存（严格对齐批处理全部 8 维跨天特征！）
# =============================================================================
class CrossDayState:
    """维护最近 20 天 (stock_id, bucket) 4 通道盘口均值与最近 5 天 revealed_targets 状态。"""

    def __init__(self, df_train_raw: pl.DataFrame) -> None:
        self.seasonal_queue: List[np.ndarray] = []
        self.seasonal_dates: List[int] = []

        self.abs_tgt_queue: List[np.ndarray] = []
        self.same_sec_tgt_queue: List[np.ndarray] = []
        self.tgt_dates: List[int] = []
        self.prev_same_sec_tgt = np.full((NUM_STOCKS, NUM_BUCKETS), np.nan, dtype=np.float32)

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
        arr = np.full((NUM_STOCKS, NUM_BUCKETS, 4), np.nan, dtype=np.float32)
        s = np.clip(day_df["stock_id"].to_numpy().astype(np.int32), 0, NUM_STOCKS - 1)
        t = np.clip((day_df["seconds_in_bucket"].to_numpy() // 10).astype(np.int32), 0, NUM_BUCKETS - 1)
        matched = day_df["matched_size"].to_numpy().astype(np.float32)
        depth = (day_df["bid_size"].to_numpy() + day_df["ask_size"].to_numpy()).astype(np.float32)
        spread = (day_df["ask_price"].to_numpy() - day_df["bid_price"].to_numpy()).astype(np.float32)
        log_depth = np.log(np.clip(depth, 0.0, 1e15) + 1.0).astype(np.float32)
        arr[s, t, 0] = matched
        arr[s, t, 1] = depth
        arr[s, t, 2] = spread
        arr[s, t, 3] = log_depth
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

        self.prev_same_sec_tgt[s, t] = y

        day_sec_grid = np.full((NUM_STOCKS, NUM_BUCKETS), np.nan, dtype=np.float32)
        day_sec_grid[s, t] = y
        self.same_sec_tgt_queue.append(day_sec_grid)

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
            self.same_sec_tgt_queue.pop(0)
            self.tgt_dates.pop(0)

    def get_lookup_tables(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        stack_s = np.stack(self.seasonal_queue, axis=0)
        stack_t = np.stack(self.abs_tgt_queue, axis=0)
        stack_sec = np.stack(self.same_sec_tgt_queue, axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            seasonal_mean = np.nanmean(stack_s, axis=0).astype(np.float32)
            roll5_abs = np.nanmean(stack_t, axis=0).astype(np.float32)
            roll5_same_sec = np.nanmean(stack_sec, axis=0).astype(np.float32)
        return seasonal_mean, roll5_abs, self.prev_same_sec_tgt.copy(), roll5_same_sec


def attach_cross_day_features_streaming(
    day_feat_df: pl.DataFrame,
    seasonal_mean: np.ndarray,
    roll5_abs: np.ndarray,
    prev_same_sec: np.ndarray,
    roll5_same_sec: np.ndarray,
) -> pl.DataFrame:
    s = np.clip(day_feat_df["stock_id"].to_numpy().astype(np.int32), 0, NUM_STOCKS - 1)
    t = np.clip(
        (day_feat_df["seconds_in_bucket"].to_numpy() // 10).astype(np.int32), 0, NUM_BUCKETS - 1
    )

    m_hist = seasonal_mean[s, t, 0]
    d_hist = seasonal_mean[s, t, 1]
    sp_hist = seasonal_mean[s, t, 2]
    ld_hist = seasonal_mean[s, t, 3]

    matched = day_feat_df["matched_size"].to_numpy().astype(np.float32)
    depth = (day_feat_df["bid_size"].to_numpy() + day_feat_df["ask_size"].to_numpy()).astype(
        np.float32
    )
    spread = day_feat_df["spread"].to_numpy().astype(np.float32)

    r_matched = np.clip(matched / (m_hist + EPS), 0.0, 20.0).astype(np.float32)
    r_depth = np.clip(depth / (d_hist + EPS), 0.0, 20.0).astype(np.float32)
    r_spread = np.clip(spread / (sp_hist + EPS), 0.0, 20.0).astype(np.float32)

    return day_feat_df.with_columns(
        [
            pl.Series("hist_20d_spread_mean", sp_hist.astype(np.float32), dtype=pl.Float32),
            pl.Series("hist_20d_log_depth_mean", ld_hist.astype(np.float32), dtype=pl.Float32),
            pl.Series("deseas_matched_ratio_20d", r_matched, dtype=pl.Float32),
            pl.Series("deseas_depth_ratio_20d", r_depth, dtype=pl.Float32),
            pl.Series("deseas_spread_ratio_20d", r_spread, dtype=pl.Float32),
            pl.Series("rolling_5d_stock_abs_tgt", roll5_abs[s].astype(np.float32), dtype=pl.Float32),
            pl.Series("prev_day_same_sec_tgt", prev_same_sec[s, t].astype(np.float32), dtype=pl.Float32),
            pl.Series("roll5_same_sec_tgt", roll5_same_sec[s, t].astype(np.float32), dtype=pl.Float32),
        ]
    )


# =============================================================================
# 4. 自动 Holdout 早停校准 + 纯 GPU 冠军四模（CatBoost + XGBoost + Transformer + GRU）
# =============================================================================
def _build_xgb_params(use_gpu: bool, seed: int) -> Dict:
    xgb_major = int(str(getattr(xgb, "__version__", "1")).split(".")[0])
    params = {
        "objective": "reg:absoluteerror",
        "eval_metric": "mae",
        "learning_rate": 0.04,
        "max_depth": 7 if use_gpu else 6,
        "min_child_weight": 150,
        "subsample": 0.80,
        "colsample_bytree": 0.65,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "max_bin": 128,
        "seed": seed,
        "verbosity": 0,
    }
    if use_gpu:
        if xgb_major >= 2:
            params["tree_method"] = "hist"
            params["device"] = "cuda"
        else:
            params["tree_method"] = "gpu_hist"
    else:
        params["tree_method"] = "hist"
        params["nthread"] = -1
    return params


def calibrate_tree_iterations(
    X: np.ndarray,
    y: np.ndarray,
    date_ids: np.ndarray,
    use_gpu: bool = True,
    val_days: int = CALIBRATION_VAL_DAYS,
    fallback_cb: int = 3200,
    fallback_xgb: int = 1000,
) -> Tuple[int, int]:
    """用最后 45 天当严格时序 Holdout 验证考官，自动早停实测 CatBoost 和 XGBoost 的真实最优棵数！"""
    max_d = int(date_ids.max())
    val_mask = date_ids > (max_d - val_days)
    tr_mask = ~val_mask
    if int(tr_mask.sum()) < 50_000 or int(val_mask.sum()) < 10_000:
        return fallback_cb, fallback_xgb

    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_va, y_va = X[val_mask], y[val_mask]
    sw_tr = compute_time_decay_weights(date_ids[tr_mask], min_weight=TIME_DECAY_MIN_WEIGHT)

    cb_iters = fallback_cb
    if HAS_CATBOOST:
        t0 = time.time()
        params = dict(
            loss_function="MAE",
            eval_metric="MAE",
            iterations=5000 if use_gpu else 1200,
            learning_rate=0.045 if use_gpu else 0.06,
            depth=8 if use_gpu else 6,
            l2_leaf_reg=6.0,
            random_seed=42,
            allow_writing_files=False,
            early_stopping_rounds=150,
            verbose=1000,
        )
        if use_gpu:
            params["task_type"] = "GPU"
            params["gpu_ram_part"] = 0.45
        else:
            params["thread_count"] = -1
        try:
            m = CatBoostRegressor(**params)
            try:
                m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=(X_va, y_va), use_best_model=True)
            except Exception as exc_w:
                print(f"[Calibrate CB] 带权重早停异常 ({exc_w})，改无权重 GPU 早停...")
                m = CatBoostRegressor(**params)
                m.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
            best_raw = int(m.get_best_iteration()) + 1
            va_mae = float(np.mean(np.abs(y_va - m.predict(X_va))))
            cb_iters = int(np.clip(round(best_raw * 1.12), 1200, 4500))
            print(
                f"[Calibrate CB] Holdout({val_days}d) best_iter={best_raw} (val_MAE={va_mae:.5f}) "
                f"-> 全量 Refit iters={cb_iters} ({time.time()-t0:.1f}s)"
            )
            del m
        except Exception as exc:
            print(f"[Calibrate CB] 校准异常 ({exc})，使用安全回退 iters={fallback_cb}")
        gc.collect()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()

    xgb_rounds = fallback_xgb
    if HAS_XGBOOST:
        t0 = time.time()
        try:
            dtr = xgb.DMatrix(X_tr, label=y_tr, weight=sw_tr)
            dva = xgb.DMatrix(X_va, label=y_va)
            params = _build_xgb_params(use_gpu=use_gpu, seed=42)
            bst = xgb.train(
                params,
                dtr,
                num_boost_round=3000 if use_gpu else 800,
                evals=[(dva, "val")],
                early_stopping_rounds=120,
                verbose_eval=False,
            )
            best_raw = int(getattr(bst, "best_iteration", fallback_xgb - 1)) + 1
            va_mae = float(getattr(bst, "best_score", float("nan")))
            xgb_rounds = int(np.clip(round(best_raw * 1.12), 400, 2200))
            print(
                f"[Calibrate XGB] Holdout({val_days}d) best_iter={best_raw} (val_MAE={va_mae:.5f}) "
                f"-> 全量 Refit rounds={xgb_rounds} ({time.time()-t0:.1f}s)"
            )
            del dtr, dva, bst
        except Exception as exc:
            print(f"[Calibrate XGB] 校准异常 ({exc})，使用安全回退 rounds={fallback_xgb}")
        gc.collect()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()

    del X_tr, y_tr, X_va, y_va, sw_tr
    gc.collect()
    return cb_iters, xgb_rounds


def train_catboost_models(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    use_gpu: bool = False,
    iterations: int = 3200,
    seeds: Tuple[int, ...] = (42, 2024),
) -> List[object]:
    if not HAS_CATBOOST:
        return []
    models = []
    for seed in seeds:
        params = dict(
            loss_function="MAE",
            eval_metric="MAE",
            iterations=iterations if use_gpu else min(800, iterations),
            learning_rate=0.045 if use_gpu else 0.06,
            depth=8 if use_gpu else 6,
            l2_leaf_reg=6.0,
            random_seed=seed,
            allow_writing_files=False,
            verbose=1000,
        )
        if use_gpu:
            params["task_type"] = "GPU"
            params["gpu_ram_part"] = 0.45
        else:
            params["thread_count"] = -1
        try:
            model = CatBoostRegressor(**params)
            model.fit(X, y, sample_weight=sample_weight)
            models.append(model)
        except Exception as exc:
            if use_gpu:
                print(f"[CatBoost] GPU+权重 异常 ({exc})，尝试无权重 GPU 训练...")
                try:
                    model = CatBoostRegressor(**params)
                    model.fit(X, y)
                    models.append(model)
                except Exception as exc2:
                    print(f"[CatBoost] GPU 异常 ({exc2})，回退 CPU...")
                    params.pop("task_type", None)
                    params.pop("gpu_ram_part", None)
                    params["iterations"] = min(800, iterations)
                    params["depth"] = 6
                    params["thread_count"] = -1
                    model = CatBoostRegressor(**params)
                    model.fit(X, y, sample_weight=sample_weight)
                    models.append(model)
            else:
                raise
    return models


def train_xgb_models(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    use_gpu: bool = False,
    num_boost_round: int = 1000,
    seeds: Tuple[int, ...] = (42, 2024),
) -> List[object]:
    if not HAS_XGBOOST:
        return []
    models = []
    dtrain = xgb.DMatrix(X, label=y, weight=sample_weight)
    for seed in seeds:
        params = _build_xgb_params(use_gpu=use_gpu, seed=seed)
        try:
            bst = xgb.train(params, dtrain, num_boost_round=num_boost_round)
            models.append(bst)
        except Exception as exc:
            print(f"[XGBoost] GPU 训练异常 ({exc})，回退 CPU...")
            if use_gpu:
                params.pop("device", None)
                params["tree_method"] = "hist"
                params["nthread"] = -1
                try:
                    bst = xgb.train(params, dtrain, num_boost_round=min(400, num_boost_round))
                    models.append(bst)
                except Exception as exc2:
                    print(f"[XGBoost] CPU 回退也跳过: {exc2}")
            break
    del dtrain
    gc.collect()
    return models


def train_lgb_fallback(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    feature_cols: List[str],
    num_boost_round: int = 150,
) -> List[object]:
    """仅用于本地 CPU --local-test 或无 GPU 环境兜底；Kaggle GPU 环境不运行慢速 CPU LightGBM！"""
    if not HAS_LIGHTGBM:
        return []
    dtrain = lgb.Dataset(
        X, label=y, weight=sample_weight, feature_name=feature_cols,
        params={"max_bin": 127}, free_raw_data=True,
    )
    params = {
        "objective": "mae",
        "metric": "mae",
        "boosting_type": "gbdt",
        "max_bin": 127,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.70,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    }
    m = lgb.train(params, dtrain, num_boost_round=num_boost_round)
    del dtrain
    gc.collect()
    return [m]


if HAS_TORCH:

    class CrossStockTransformerNet(nn.Module):
        """横截面股票注意力网络：同一秒 200 只股票互相 Attention，捕捉跨股相对超额关系。"""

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

    class TemporalGRUNet(nn.Module):
        """单向因果时序 GRU：沿单股日内 55 步演化轨迹建模，支持 O(1) 隐状态增量流式推理！"""

        def __init__(self, num_cont: int, hidden_dim: int = 96, num_layers: int = 2, dropout: float = 0.15):
            super().__init__()
            self.stock_emb = nn.Embedding(NUM_STOCKS, 16)
            self.register_buffer("s_idx", torch.arange(NUM_STOCKS, dtype=torch.long))
            self.proj = nn.Sequential(
                nn.Linear(num_cont + 16, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=False,  # 严禁双向，杜绝未来泄露！
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, x_seq: torch.Tensor, stock_id: torch.Tensor) -> torch.Tensor:
            B, T, _ = x_seq.shape
            emb = self.stock_emb(stock_id).unsqueeze(1).expand(B, T, -1)
            h_in = self.proj(torch.cat([x_seq, emb], dim=-1))
            h_seq, _ = self.gru(h_in)
            return self.head(torch.cat([h_in, h_seq], dim=-1)).squeeze(-1)

        def forward_step(
            self, x_step: torch.Tensor, h_prev: Optional[torch.Tensor] = None
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            emb = self.stock_emb(self.s_idx)
            h_in = self.proj(torch.cat([x_step, emb], dim=-1)).unsqueeze(1)
            h_seq, h_new = self.gru(h_in, h_prev)
            pred = self.head(torch.cat([h_in, h_seq], dim=-1)).squeeze(-1).squeeze(-1)
            return pred, h_new


def fit_nn_scaler(X_cont: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    medians = np.nanmedian(X_cont, axis=0).astype(np.float32)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
    filled = np.where(np.isfinite(X_cont), X_cont, medians)
    stds = np.std(filled, axis=0).astype(np.float32)
    stds = np.where(stds > 1e-5, stds, 1.0).astype(np.float32)
    return medians, stds


def apply_nn_scaler(X_cont: np.ndarray, medians: np.ndarray, stds: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(X_cont), X_cont, medians)
    return np.clip((filled - medians) / stds, -8.0, 8.0).astype(np.float32)


def _build_nn_day_tensors(
    X_norm: np.ndarray,
    y: np.ndarray,
    date_ids: np.ndarray,
    seconds: np.ndarray,
    stock_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_dates = np.sort(np.unique(date_ids))
    d_map = np.full(int(unique_dates.max()) + 1, -1, dtype=np.int32)
    d_map[unique_dates] = np.arange(len(unique_dates), dtype=np.int32)
    D, F = len(unique_dates), X_norm.shape[1]

    d_idx = d_map[date_ids]
    t_idx = np.clip((seconds // 10).astype(np.int32), 0, NUM_BUCKETS - 1)
    s_idx = np.clip(stock_ids.astype(np.int32), 0, NUM_STOCKS - 1)

    grid_x = np.zeros((D, NUM_BUCKETS, NUM_STOCKS, F), dtype=np.float32)
    grid_y = np.zeros((D, NUM_BUCKETS, NUM_STOCKS), dtype=np.float32)
    grid_v = np.zeros((D, NUM_BUCKETS, NUM_STOCKS), dtype=bool)
    grid_x[d_idx, t_idx, s_idx] = X_norm
    grid_y[d_idx, t_idx, s_idx] = y
    grid_v[d_idx, t_idx, s_idx] = True
    return grid_x, grid_y, grid_v


def train_gpu_transformer(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_v: np.ndarray,
    epochs: int = 18,
    lr: float = 2e-3,
    model: Optional[object] = None,
) -> object:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D, T, S, F = grid_x.shape
    ds = TensorDataset(
        torch.from_numpy(grid_x.reshape(D * T, S, F)),
        torch.from_numpy(~grid_v.reshape(D * T, S)),
        torch.from_numpy(grid_y.reshape(D * T, S)),
        torch.from_numpy(grid_v.reshape(D * T, S)),
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True, pin_memory=(device.type == "cuda"))

    if model is None:
        model = CrossStockTransformerNet(num_cont=F, d_model=96, nhead=4, layers=2)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.08)

    for ep in range(1, epochs + 1):
        model.train()
        total_loss, n_steps = 0.0, 0
        for bx, bpad, by, bv in loader:
            bx = bx.to(device, non_blocking=True)
            bpad = bpad.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bv = bv.to(device, non_blocking=True)
            opt.zero_grad()
            pred = model(bx, bpad)
            loss = (torch.abs(pred - by) * bv.float()).sum() / (bv.float().sum() + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        sched.step()
        if ep in (1, max(epochs // 2, 1), epochs):
            print(f"  [GPU Transformer] Epoch {ep:2d}/{epochs} | Train L1: {total_loss/max(n_steps,1):.5f}")

    model.eval()
    del ds, loader
    gc.collect()
    return model


def train_gpu_gru(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_v: np.ndarray,
    epochs: int = 16,
    lr: float = 2e-3,
    model: Optional[object] = None,
) -> object:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D, T, S, F = grid_x.shape
    x_seq = np.ascontiguousarray(np.transpose(grid_x, (0, 2, 1, 3)).reshape(D * S, T, F))
    y_seq = np.ascontiguousarray(np.transpose(grid_y, (0, 2, 1)).reshape(D * S, T))
    v_seq = np.ascontiguousarray(np.transpose(grid_v, (0, 2, 1)).reshape(D * S, T))
    s_ids = np.tile(np.arange(S, dtype=np.int64), D)

    has_obs = v_seq.any(axis=1)
    ds = TensorDataset(
        torch.from_numpy(x_seq[has_obs]),
        torch.from_numpy(s_ids[has_obs]),
        torch.from_numpy(y_seq[has_obs]),
        torch.from_numpy(v_seq[has_obs]),
    )
    loader = DataLoader(ds, batch_size=256, shuffle=True, pin_memory=(device.type == "cuda"))

    if model is None:
        model = TemporalGRUNet(num_cont=F, hidden_dim=96, num_layers=2, dropout=0.15)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.08)

    for ep in range(1, epochs + 1):
        model.train()
        total_loss, n_steps = 0.0, 0
        for bx, bs, by, bv in loader:
            bx = bx.to(device, non_blocking=True)
            bs = bs.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bv = bv.to(device, non_blocking=True)
            opt.zero_grad()
            pred = model(bx, bs)
            loss = (torch.abs(pred - by) * bv.float()).sum() / (bv.float().sum() + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        sched.step()
        if ep in (1, max(epochs // 2, 1), epochs):
            print(f"  [GPU Causal GRU]  Epoch {ep:2d}/{epochs} | Train L1: {total_loss/max(n_steps,1):.5f}")

    model.eval()
    del ds, loader, x_seq, y_seq, v_seq
    gc.collect()
    return model


def predict_gpu_transformer_step(
    model: object, x_norm_step: np.ndarray, stock_ids_step: np.ndarray
) -> np.ndarray:
    device = next(model.parameters()).device
    F = x_norm_step.shape[1]
    s_safe = np.clip(stock_ids_step.astype(np.int32), 0, NUM_STOCKS - 1)
    grid = np.zeros((1, NUM_STOCKS, F), dtype=np.float32)
    pad = np.ones((1, NUM_STOCKS), dtype=bool)
    grid[0, s_safe] = x_norm_step
    pad[0, s_safe] = False
    with torch.no_grad():
        pred_all = model(torch.from_numpy(grid).to(device), torch.from_numpy(pad).to(device))
        pred_np = pred_all[0].cpu().numpy()
    return pred_np[s_safe].astype(np.float32)


def predict_gpu_gru_step(
    model: object,
    x_norm_step: np.ndarray,
    stock_ids_step: np.ndarray,
    h_prev: Optional[object],
) -> Tuple[np.ndarray, object]:
    device = next(model.parameters()).device
    F = x_norm_step.shape[1]
    s_safe = np.clip(stock_ids_step.astype(np.int32), 0, NUM_STOCKS - 1)
    grid = np.zeros((NUM_STOCKS, F), dtype=np.float32)
    grid[s_safe] = x_norm_step
    with torch.no_grad():
        pred_all, h_new = model.forward_step(torch.from_numpy(grid).to(device), h_prev)
        pred_np = pred_all.cpu().numpy()
    return pred_np[s_safe].astype(np.float32), h_new


# =============================================================================
# 5. 流式评测主流程（纯 GPU 黄金四模 + 自动早停校准 + 12 日双 seed 全族在线重训）
# =============================================================================
def run_streaming_pipeline(
    train_df: pl.DataFrame,
    iter_test,
    predict_fn,
    local_smoke: bool = False,
) -> None:
    t_start = time.time()
    use_gpu = HAS_TORCH and torch.cuda.is_available()
    print(
        f"[Init V3 Pure-GPU] 开始全流程 | train_rows={train_df.height:,} | GPU={use_gpu} "
        f"| CatBoost={HAS_CATBOOST} | XGBoost={HAS_XGBOOST} | Torch={HAS_TORCH}"
    )

    # 1. 用最近 120 天高精度反解特征基准 OLS 权重，并初始化动态 w_live 滑窗缓存
    w_feat = fit_index_weights_ols(train_df, recent_days=OLS_WINDOW_DAYS, verbose=True)
    w_live = w_feat.copy()

    ols_cols = ["date_id", "seconds_in_bucket", "stock_id", "wap", "target"]
    max_tr_d = int(train_df["date_id"].max())
    ols_day_buf: Deque[pl.DataFrame] = deque(maxlen=OLS_WINDOW_DAYS)
    init_ols_tail = train_df.filter(pl.col("date_id") > max_tr_d - OLS_WINDOW_DAYS).select(ols_cols)
    for d_val in np.sort(init_ols_tail["date_id"].unique().to_numpy()):
        ols_day_buf.append(init_ols_tail.filter(pl.col("date_id") == int(d_val)))
    del init_ols_tail

    # 2. 初始化跨天状态缓存（使用全量 train 最后 20 天）
    cross_day_state = CrossDayState(train_df)

    # 3. 构建全量历史 117 维 V3 特征矩阵（V2 92 维 + 冠军 hyd 三阶段 Block E 25 维）
    feat_df = compute_intraday_and_cs_features(train_df, w_feat)
    feat_df = add_cross_day_features_batch(feat_df)

    exclude = {"date_id", "time_id", "row_id", "target"}
    feature_cols = [c for c in feat_df.columns if c not in exclude]
    cont_cols = [c for c in feature_cols if c != "stock_id"]
    cont_idx_in_feat = [feature_cols.index(c) for c in cont_cols]
    print(f"[Features V3] 消融验证高纯度特征共 {len(feature_cols)} 维 | 内存: {_size_mb(feat_df):.1f} MB")

    max_trained_date = int(feat_df["date_id"].max())
    date_ids_tr = feat_df["date_id"].to_numpy().astype(np.int16, copy=False)
    seconds_tr = feat_df["seconds_in_bucket"].to_numpy().astype(np.int16, copy=False)
    stock_ids_tr = feat_df["stock_id"].to_numpy().astype(np.int16, copy=False)
    y_train = feat_df["target"].to_numpy().astype(np.float32, copy=False)
    X_train = feat_df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    del feat_df
    gc.collect()

    sw_train = compute_time_decay_weights(date_ids_tr, min_weight=TIME_DECAY_MIN_WEIGHT)

    # 4. 自动 Holdout 早停校准最优棵数 + 纯 GPU 四模初始训练（彻底弃用耗时 100 分钟的 CPU LightGBM！）
    cb_models: List[object] = []
    xgb_models: List[object] = []
    lgb_models: List[object] = []
    tfm_model = None
    gru_model = None
    nn_medians: Optional[np.ndarray] = None
    nn_stds: Optional[np.ndarray] = None

    if use_gpu and (not local_smoke):
        cb_iters, xgb_rounds = calibrate_tree_iterations(
            X_train, y_train, date_ids_tr, use_gpu=True, val_days=CALIBRATION_VAL_DAYS
        )
        t_c = time.time()
        cb_models = train_catboost_models(
            X_train, y_train, sw_train, use_gpu=True, iterations=cb_iters, seeds=(42, 2024)
        )
        print(f"[Train] CatBoost GPU (2 seeds x {cb_iters}) 完成 ({time.time()-t_c:.1f}s)")
        torch.cuda.empty_cache()

        t_x = time.time()
        xgb_models = train_xgb_models(
            X_train, y_train, sw_train, use_gpu=True, num_boost_round=xgb_rounds, seeds=(42, 2024)
        )
        print(f"[Train] XGBoost GPU (2 seeds x {xgb_rounds}) 完成 ({time.time()-t_x:.1f}s)")
        torch.cuda.empty_cache()

        t_n = time.time()
        X_cont_tr = X_train[:, cont_idx_in_feat]
        nn_medians, nn_stds = fit_nn_scaler(X_cont_tr)
        X_norm_tr = apply_nn_scaler(X_cont_tr, nn_medians, nn_stds)
        del X_cont_tr
        grid_x, grid_y, grid_v = _build_nn_day_tensors(
            X_norm_tr, y_train, date_ids_tr, seconds_tr, stock_ids_tr
        )
        del X_norm_tr
        gc.collect()

        print("[GPU NN] 开始训练 Cross-Stock Transformer (18 epochs) ...")
        tfm_model = train_gpu_transformer(grid_x, grid_y, grid_v, epochs=18, lr=2e-3)
        print("[GPU NN] 开始训练单向因果 Temporal GRU (16 epochs) ...")
        gru_model = train_gpu_gru(grid_x, grid_y, grid_v, epochs=16, lr=2e-3)
        del grid_x, grid_y, grid_v
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Train] 双 GPU 神经网络 (Transformer + Causal GRU) 完成 ({time.time()-t_n:.1f}s)")
    else:
        # 本地 CPU 烟雾测试 / 无 GPU 兜底
        cb_iters, xgb_rounds = 150, 150
        t_m = time.time()
        lgb_models = train_lgb_fallback(X_train, y_train, sw_train, feature_cols, num_boost_round=150)
        print(f"[Local/CPU Fallback] LightGBM (150 rounds) 完成 ({time.time()-t_m:.1f}s)")

    # 5. 流式推理 + 12 日双 seed 全族在线滚动更新
    current_date: Optional[int] = None
    day_raw_batches: List[pl.DataFrame] = []
    pending_day_feats: Dict[int, pl.DataFrame] = {}
    pending_day_wap: Dict[int, pl.DataFrame] = {}
    new_X_buf: List[np.ndarray] = []
    new_y_buf: List[np.ndarray] = []
    new_d_buf: List[np.ndarray] = []
    new_sec_buf: List[np.ndarray] = []
    new_s_buf: List[np.ndarray] = []
    days_since_retrain = 0

    seasonal_mean, roll5_abs, prev_same_sec, roll5_same_sec = cross_day_state.get_lookup_tables()
    gru_hidden = None
    step_count = 0
    rng_replay = np.random.default_rng(2024)

    for test_pd, revealed_pd, sample_pred_pd in iter_test:
        step_count += 1
        cur_d = int(test_pd["date_id"].iloc[0])
        cur_sec = int(test_pd["seconds_in_bucket"].iloc[0])
        is_scored = bool(test_pd["currently_scored"].iloc[0]) if "currently_scored" in test_pd.columns else True

        # --- A. 新交易日切换：冻结昨日盘口入 20 日状态，并暂存昨日特征与 wap 等待 revealed_targets ---
        if current_date is not None and cur_d != current_date and len(day_raw_batches) > 0:
            try:
                prev_day_raw = pl.concat(day_raw_batches)
                prev_day_feat = compute_intraday_and_cs_features(prev_day_raw, w_feat)
                prev_day_feat = attach_cross_day_features_streaming(
                    prev_day_feat, seasonal_mean, roll5_abs, prev_same_sec, roll5_same_sec
                )
                if current_date > max_trained_date:
                    pending_day_feats[current_date] = prev_day_feat.select(feature_cols)
                    pending_day_wap[current_date] = prev_day_raw.select(
                        ["date_id", "seconds_in_bucket", "stock_id", "wap"]
                    )
                cross_day_state.push_day_orderbook(current_date, prev_day_raw)
            except Exception as exc:
                print(f"[Warn] 切日缓存异常 (date={current_date}): {exc}")
            day_raw_batches = []
            gru_hidden = None

        # --- B. 吸收新揭晓的 revealed_targets ---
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
                        if rev_d in pending_day_wap:
                            ols_matched = pending_day_wap.pop(rev_d).join(
                                rev_pl, on=["stock_id", "seconds_in_bucket"], how="inner"
                            ).select(ols_cols)
                            if ols_matched.height > 1000:
                                ols_day_buf.append(ols_matched)

                        if matched_day.height > 0:
                            n_m = matched_day.height
                            new_X_buf.append(matched_day.select(feature_cols).to_numpy().astype(np.float32))
                            new_y_buf.append(matched_day["target"].to_numpy().astype(np.float32))
                            new_d_buf.append(np.full(n_m, rev_d, dtype=np.int16))
                            new_sec_buf.append(matched_day["seconds_in_bucket"].to_numpy().astype(np.int16))
                            new_s_buf.append(matched_day["stock_id"].to_numpy().astype(np.int16))
                            max_trained_date = max(max_trained_date, rev_d)
                            days_since_retrain += 1

                        # --- C. 触发每 12 天双 seed 全族 GPU 在线滚动更新 ---
                        retrain_gap = 2 if local_smoke else ONLINE_RETRAIN_INTERVAL
                        if days_since_retrain >= retrain_gap and len(new_X_buf) > 0:
                            t_rt = time.time()
                            print(
                                f"[Online Retrain V3] 截至 date_id={max_trained_date} 累积 {days_since_retrain} 天新行情，"
                                "刷新动态 OLS + 2-seed 双 GPU 树重训 + 双 NN 3-Epoch 回放微调..."
                            )
                            if len(ols_day_buf) >= 20:
                                try:
                                    w_live = fit_index_weights_ols(
                                        pl.concat(list(ols_day_buf)), recent_days=None, verbose=True
                                    )
                                except Exception as exc_ols:
                                    print(f"[Warn] 动态 OLS 刷新跳过: {exc_ols}")

                            X_train = np.concatenate([X_train] + new_X_buf, axis=0)
                            y_train = np.concatenate([y_train] + new_y_buf, axis=0)
                            date_ids_tr = np.concatenate([date_ids_tr] + new_d_buf, axis=0)
                            seconds_tr = np.concatenate([seconds_tr] + new_sec_buf, axis=0)
                            stock_ids_tr = np.concatenate([stock_ids_tr] + new_s_buf, axis=0)
                            new_X_buf.clear()
                            new_y_buf.clear()
                            new_d_buf.clear()
                            new_sec_buf.clear()
                            new_s_buf.clear()
                            days_since_retrain = 0
                            sw_train = compute_time_decay_weights(date_ids_tr, min_weight=TIME_DECAY_MIN_WEIGHT)
                            gc.collect()

                            if use_gpu and (not local_smoke):
                                if tfm_model is not None:
                                    tfm_model.to("cpu")
                                if gru_model is not None:
                                    gru_model.to("cpu")
                                torch.cuda.empty_cache()

                                # 保持 2 seeds 重训，彻底消除单 seed 方差反噬！
                                if HAS_CATBOOST:
                                    cb_models.clear()
                                    gc.collect()
                                    cb_models = train_catboost_models(
                                        X_train, y_train, sw_train, use_gpu=True,
                                        iterations=cb_iters, seeds=(42, 2024),
                                    )
                                    torch.cuda.empty_cache()

                                if HAS_XGBOOST:
                                    xgb_models.clear()
                                    gc.collect()
                                    xgb_models = train_xgb_models(
                                        X_train, y_train, sw_train, use_gpu=True,
                                        num_boost_round=xgb_rounds, seeds=(42, 2024),
                                    )
                                    torch.cuda.empty_cache()

                                if tfm_model is not None and gru_model is not None and nn_medians is not None:
                                    all_u_dates = np.sort(np.unique(date_ids_tr))
                                    recent_35 = all_u_dates[-35:]
                                    older = all_u_dates[:-35]
                                    anchor_35 = (
                                        rng_replay.choice(older, size=min(35, len(older)), replace=False)
                                        if len(older) > 0
                                        else np.array([], dtype=all_u_dates.dtype)
                                    )
                                    ft_dates = np.concatenate([recent_35, anchor_35])
                                    ft_mask = np.isin(date_ids_tr, ft_dates)
                                    X_ft_norm = apply_nn_scaler(
                                        X_train[ft_mask][:, cont_idx_in_feat], nn_medians, nn_stds
                                    )
                                    gx, gy, gv = _build_nn_day_tensors(
                                        X_ft_norm,
                                        y_train[ft_mask],
                                        date_ids_tr[ft_mask],
                                        seconds_tr[ft_mask],
                                        stock_ids_tr[ft_mask],
                                    )
                                    del X_ft_norm
                                    tfm_model = train_gpu_transformer(gx, gy, gv, epochs=3, lr=2e-4, model=tfm_model)
                                    gru_model = train_gpu_gru(gx, gy, gv, epochs=3, lr=2e-4, model=gru_model)
                                    del gx, gy, gv
                                    torch.cuda.empty_cache()
                            else:
                                lgb_models.clear()
                                gc.collect()
                                lgb_models = train_lgb_fallback(
                                    X_train, y_train, sw_train, feature_cols, num_boost_round=150
                                )
                            gc.collect()
                            print(f"[Online Retrain V3] 全族更新完成 ({time.time()-t_rt:.1f}s)")
            except Exception as exc:
                print(f"[Warn] revealed_targets/在线重训异常 (date={cur_d}): {exc}")

        if cur_d != current_date:
            current_date = cur_d
            gru_hidden = None
            seasonal_mean, roll5_abs, prev_same_sec, roll5_same_sec = cross_day_state.get_lookup_tables()

        # --- D. 安全清洗 test_pd 并将 Pandas NaN 统一转为 Polars null ---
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

        # 未计分热身行：Commit 阶段前 10 步强制跑通全四模推理验证无报错，其余热身步快速填 0
        if (not is_scored) and (step_count > 10):
            sample_pred_pd["target"] = 0.0
            predict_fn(sample_pred_pd)
            continue

        # --- E. 当天增量特征构造 + 纯 GPU 黄金四模融合 + 动态 w_live 加权 Zero-Sum ---
        try:
            day_so_far = pl.concat(day_raw_batches)
            day_feat = compute_intraday_and_cs_features(day_so_far, w_feat)
            cur_feat = day_feat.filter(pl.col("seconds_in_bucket") == cur_sec)
            cur_feat = attach_cross_day_features_streaming(
                cur_feat, seasonal_mean, roll5_abs, prev_same_sec, roll5_same_sec
            ).unique(subset=["stock_id"], keep="last")

            orig_stocks = _to_int("stock_id", np.int16)
            order_df = _with_row_index(pl.DataFrame({"stock_id": orig_stocks}), "_pos")
            aligned = order_df.join(cur_feat, on="stock_id", how="left").sort("_pos")
            X_step = aligned.select(feature_cols).to_numpy().astype(np.float32)

            # 目标冠军纯 GPU 四模配比：42% CatBoost + 18% XGBoost + 22% Transformer + 18% GRU (60% 树 + 40% NN)
            pred_parts: List[Tuple[float, np.ndarray]] = []

            if len(cb_models) > 0:
                p_cb = np.mean([m.predict(X_step) for m in cb_models], axis=0).astype(np.float32)
                p_cb = weighted_zero_sum(
                    np.nan_to_num(p_cb, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, w_live
                )
                pred_parts.append((0.42, p_cb))

            if len(xgb_models) > 0:
                dstep = xgb.DMatrix(X_step)
                p_xgb = np.mean([m.predict(dstep) for m in xgb_models], axis=0).astype(np.float32)
                p_xgb = weighted_zero_sum(
                    np.nan_to_num(p_xgb, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, w_live
                )
                pred_parts.append((0.18, p_xgb))

            if len(lgb_models) > 0:
                p_lgb = np.mean([m.predict(X_step) for m in lgb_models], axis=0).astype(np.float32)
                p_lgb = weighted_zero_sum(
                    np.nan_to_num(p_lgb, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, w_live
                )
                pred_parts.append((0.40, p_lgb))

            if nn_medians is not None and nn_stds is not None and (tfm_model is not None or gru_model is not None):
                x_norm_step = apply_nn_scaler(X_step[:, cont_idx_in_feat], nn_medians, nn_stds)
                if tfm_model is not None:
                    p_tfm = predict_gpu_transformer_step(tfm_model, x_norm_step, orig_stocks)
                    p_tfm = weighted_zero_sum(
                        np.nan_to_num(p_tfm, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, w_live
                    )
                    pred_parts.append((0.22, p_tfm))
                if gru_model is not None:
                    p_gru, gru_hidden = predict_gpu_gru_step(gru_model, x_norm_step, orig_stocks, gru_hidden)
                    p_gru = weighted_zero_sum(
                        np.nan_to_num(p_gru, nan=0.0, posinf=0.0, neginf=0.0), orig_stocks, w_live
                    )
                    pred_parts.append((0.18, p_gru))

            w_total = sum(w for w, _ in pred_parts)
            final_pred = sum((w / w_total) * p for w, p in pred_parts)
            final_pred = weighted_zero_sum(final_pred, orig_stocks, w_live)
            final_pred = np.clip(np.nan_to_num(final_pred, nan=0.0, posinf=0.0, neginf=0.0), -150.0, 150.0)
            if len(final_pred) != len(sample_pred_pd):
                final_pred = np.zeros(len(sample_pred_pd), dtype=np.float64)
        except Exception as exc:
            print(f"[Warn] Step {step_count} (date={cur_d}, sec={cur_sec}) 推理兜底为 0: {exc}")
            final_pred = np.zeros(len(sample_pred_pd), dtype=np.float64)

        sample_pred_pd["target"] = final_pred.astype(np.float64) if is_scored else 0.0
        predict_fn(sample_pred_pd)

    print(f"[Done V3] 全部 {step_count} 个流式时间步预测完成！总耗时: {time.time() - t_start:.1f}s")


# =============================================================================
# 6. 入口：Kaggle 正式提交 vs 本地端到端流式与 117 维特征批流一致性校验
# =============================================================================
def run_local_simulation() -> None:
    base_dir = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
    parquet_path = base_dir / "data" / "train.parquet"
    df_all = pl.read_parquet(parquet_path).filter(
        pl.col("target").is_not_null() & pl.col("target").is_not_nan()
    )

    max_d = int(df_all["date_id"].max())
    sim_test_dates = list(range(max_d - 4, max_d + 1))
    sim_train_dates = list(range(max_d - 44, max_d - 4))

    train_df = df_all.filter(pl.col("date_id").is_in(sim_train_dates)).sort(
        ["date_id", "seconds_in_bucket", "stock_id"]
    )
    future_df = df_all.filter(pl.col("date_id").is_in(sim_test_dates)).sort(
        ["date_id", "seconds_in_bucket", "stock_id"]
    )

    # 1) 批流特征一致性校验（含 V3 新增全部 300s/480s 三阶段特征！）
    w = fit_index_weights_ols(train_df, recent_days=40, verbose=False)
    full_batch = add_cross_day_features_batch(
        compute_intraday_and_cs_features(
            pl.concat([train_df, future_df]).sort(["date_id", "seconds_in_bucket", "stock_id"]), w
        )
    )
    check_d = sim_test_dates[0]
    state = CrossDayState(train_df)
    sm, r5, prev_t, r5_sec = state.get_lookup_tables()
    stream_day = attach_cross_day_features_streaming(
        compute_intraday_and_cs_features(future_df.filter(pl.col("date_id") == check_d), w),
        sm, r5, prev_t, r5_sec,
    )
    batch_day = full_batch.filter(pl.col("date_id") == check_d)
    check_cols = [
        "market_urgency", "index_wap", "wap_vs_index_bp", "wap_ret_60s",
        "wap_vs_open_bp", "wap_vs_open_rel_index", "wap_intraday_pos", "cum_mean_signed_imb",
        "sec_stage_group",
        "wap_stg_first_ratio", "wap_stg_expmean_ratio",
        "spread_stg_first_ratio", "log_matched_size_stg_expmean_ratio",
        "wap_vs_index_bp_stg_first_diff", "wap_vs_index_bp_stg_expmean_diff",
        "liquidity_imbalance_stg_first_diff", "market_urgency_stg_expmean_diff",
        "hist_20d_spread_mean", "hist_20d_log_depth_mean", "roll5_same_sec_tgt",
        "deseas_matched_ratio_20d", "deseas_depth_ratio_20d", "deseas_spread_ratio_20d",
        "rolling_5d_stock_abs_tgt", "prev_day_same_sec_tgt",
    ]
    for col in check_cols:
        a = batch_day[col].to_numpy()
        b = stream_day[col].to_numpy()
        mask = np.isfinite(a) & np.isfinite(b)
        max_diff = float(np.max(np.abs(a[mask] - b[mask]))) if np.any(mask) else 0.0
        assert max_diff < 1e-3, f"特征不一致: {col}, max_diff={max_diff}"
    print(f"[Parity Check PASS] 全部 {len(check_cols)} 项 V3 特征（含 300s/480s 三阶段）批流严格一致 (max_diff < 1e-3)！")

    # 2) 端到端流式模拟
    rng = np.random.default_rng(123)
    all_preds = []
    all_trues = []

    def mock_iter():
        prev_day_df = train_df.filter(pl.col("date_id") == sim_train_dates[-1])
        for idx_d, d in enumerate(sim_test_dates):
            day_pd = future_df.filter(pl.col("date_id") == d).to_pandas()
            for sec in range(0, 550, 10):
                step_pd = day_pd[day_pd["seconds_in_bucket"] == sec].copy()
                step_pd = step_pd.iloc[rng.permutation(len(step_pd))].reset_index(drop=True)
                step_pd["row_id"] = [f"{d}_{sec}_{s}" for s in step_pd["stock_id"]]
                step_pd["currently_scored"] = idx_d >= 1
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
        f"[Local Sim PASS] V3 4 天计分流式回放完成 ({len(y_t):,} 行) | "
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
                f"\n当前 /kaggle/input 内容预览: {found}"
            )
        run_local_simulation()
        return

    assert KAGGLE_TRAIN_CSV is not None
    comp_dir = str(KAGGLE_TRAIN_CSV.parent)
    if comp_dir not in sys.path:
        sys.path.insert(0, comp_dir)
    print(f"[Kaggle V3 Pure-GPU] 自动定位比赛数据目录: {comp_dir}")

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
