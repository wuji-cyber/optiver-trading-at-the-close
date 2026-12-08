import itertools
import math
from typing import List, Optional, Tuple

import numpy as np
import polars as pl

from src.config import ID_COLS, PRICE_COLS, SIZE_COLS, TARGET_COL
from src.weights import weights_to_df

EPS = 1e-6


def _triplet_expr(c1: str, c2: str, c3: str, alias_name: str) -> pl.Expr:
    """纯 Polars 向量化计算前排经典的 Triplet Imbalance: (max - mid) / (mid - min)。
    无需 Numba 双层循环，且利用 mid = (a + b + c) - max - min 自动传播缺失值并裁剪极端比值。
    """
    a, b, c = pl.col(c1), pl.col(c2), pl.col(c3)
    max_v = pl.max_horizontal(a, b, c)
    min_v = pl.min_horizontal(a, b, c)
    # 若任一列为 null，a + b + c 会自动得到 null，避免部分缺失时算出伪造的 mid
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


def build_features(
    df: pl.DataFrame,
    feature_set: str = "v1",
    stock_weights: Optional[np.ndarray] = None,
) -> Tuple[pl.DataFrame, List[str]]:
    """基于 Polars 构建量化特征，全部保持 float32 以适配 8GB 内存。

    feature_set:
      - "raw":    仅原始特征（13 维）
      - "v1":     基础盘口微结构 + 简单日内滞后 + 等权横截面（31 维）
      - "top_v1": 复现冠军与金牌区完整特征体系（两两价差 + Triplet 三元组 + 多尺度时序
                  + 隔夜 revealed_targets + 日内去季节化 + OLS 加权合成指数，约 98 维）
    """
    if feature_set == "raw":
        feature_cols = [c for c in df.columns if c not in ID_COLS and c != TARGET_COL]
        feature_cols = ["stock_id", "seconds_in_bucket"] + feature_cols
        return df, feature_cols

    if feature_set not in ("v1", "top_v1"):
        raise ValueError(f"不支持的 feature_set: {feature_set}")

    # =========================================================================
    # 1. 基础盘口微观结构特征（v1 与 top_v1 共有）
    # =========================================================================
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
            (pl.col("bid_size") + pl.col("ask_size")).log1p().cast(pl.Float32).alias("log_depth"),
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
        ]
    )

    if feature_set == "v1":
        df = df.with_columns(
            [
                (pl.col("wap") / (pl.col("wap").shift(1).over(["date_id", "stock_id"]) + EPS) - 1.0)
                .cast(pl.Float32)
                .alias("wap_ret_10s"),
                (pl.col("wap") / (pl.col("wap").shift(6).over(["date_id", "stock_id"]) + EPS) - 1.0)
                .cast(pl.Float32)
                .alias("wap_ret_60s"),
                (
                    pl.col("liquidity_imbalance")
                    - pl.col("liquidity_imbalance").shift(1).over(["date_id", "stock_id"])
                )
                .cast(pl.Float32)
                .alias("obi_diff_10s"),
            ]
        )
        cs_cols = ["wap", "wap_ret_10s", "wap_ret_60s", "liquidity_imbalance", "spread"]
        df = df.with_columns(
            [
                (pl.col(c) - pl.col(c).mean().over(["date_id", "seconds_in_bucket"]))
                .cast(pl.Float32)
                .alias(f"{c}_cs_diff")
                for c in cs_cols
            ]
        )
        exclude = set(ID_COLS + [TARGET_COL])
        feature_cols = ["stock_id", "seconds_in_bucket"] + [c for c in df.columns if c not in exclude]
        return df, feature_cols

    # =========================================================================
    # 以下为 top_v1：冠军与金牌方案高阶特征块
    # =========================================================================

    # 2. 量能对数变换与精细价格压力
    df = df.with_columns(
        [
            pl.col("matched_size").log1p().cast(pl.Float32).alias("log_matched_size"),
            pl.col("imbalance_size").log1p().cast(pl.Float32).alias("log_imbalance_size"),
            (pl.col("imbalance_buy_sell_flag") * pl.col("imbalance_size").log1p())
            .cast(pl.Float32)
            .alias("signed_log_imbalance"),
            # WAP 偏离盘口中间价的程度（反映挂单失衡造成的即时微价格偏移）
            ((pl.col("wap") - pl.col("mid_price")) / (pl.col("spread") + EPS))
            .clip(-1.0, 1.0)
            .cast(pl.Float32)
            .alias("wap_mid_pos"),
        ]
    )

    # 3. 15 个两两价格归一化偏离 + 20 个价格 Triplet + 4 个量能 Triplet
    pair_exprs = [
        ((pl.col(a) - pl.col(b)) / (pl.col(a) + pl.col(b) + EPS))
        .cast(pl.Float32)
        .alias(f"pair_{a[:3]}_{b[:3]}")
        for a, b in itertools.combinations(PRICE_COLS, 2)
    ]
    price_triplet_exprs = [
        _triplet_expr(a, b, c, f"trip_p_{a[:3]}_{b[:3]}_{c[:3]}")
        for a, b, c in itertools.combinations(PRICE_COLS, 3)
    ]
    size_triplet_exprs = [
        _triplet_expr(a, b, c, f"trip_s_{a[:3]}_{b[:3]}_{c[:3]}")
        for a, b, c in itertools.combinations(SIZE_COLS, 3)
    ]
    df = df.with_columns(pair_exprs + price_triplet_exprs + size_triplet_exprs)

    # 4. 多尺度日内序列特征（10s/20s/30s/60s/120s 动量、失衡变化、日内短期波动率、竞价累积扩张）
    lag_steps = [1, 2, 3, 6, 12]
    temporal_exprs = [
        ((pl.col("wap") / (pl.col("wap").shift(k).over(["date_id", "stock_id"]) + EPS) - 1.0) * 1e4)
        .cast(pl.Float32)
        .alias(f"wap_ret_{k*10}s")
        for k in lag_steps
    ] + [
        (
            pl.col("liquidity_imbalance")
            - pl.col("liquidity_imbalance").shift(k).over(["date_id", "stock_id"])
        )
        .cast(pl.Float32)
        .alias(f"obi_diff_{k*10}s")
        for k in [1, 3, 6]
    ] + [
        (
            pl.col("signed_imbalance_ratio")
            - pl.col("signed_imbalance_ratio").shift(k).over(["date_id", "stock_id"])
        )
        .cast(pl.Float32)
        .alias(f"signed_imb_diff_{k*10}s")
        for k in [1, 3, 6]
    ] + [
        # 日内开局以来的累积撮合量扩张倍数（冠军分段竞价行为特征）
        (
            pl.col("matched_size")
            / (pl.col("matched_size").first().over(["date_id", "stock_id"]) + EPS)
        )
        .clip(0.0, 50.0)
        .cast(pl.Float32)
        .alias("matched_growth_intraday"),
    ]
    df = df.with_columns(temporal_exprs)

    # 基于 10s 收益率计算过去 60s 日内实现波动率与盘口失衡均值
    df = df.with_columns(
        [
            pl.col("wap_ret_10s")
            .rolling_std(window_size=6, min_samples=2)
            .over(["date_id", "stock_id"])
            .cast(pl.Float32)
            .alias("wap_rvol_60s"),
            pl.col("liquidity_imbalance")
            .rolling_mean(window_size=6, min_samples=1)
            .over(["date_id", "stock_id"])
            .cast(pl.Float32)
            .alias("obi_rmean_60s"),
        ]
    )

    # 5. 季节性 / 制度周期编码 + 严格无泄露的 20 日历史同期去季节化（Deseasonalization）
    df = df.with_columns(
        [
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
            # 在 ["stock_id", "seconds_in_bucket"] 内按 date_id 顺序滚动求前 20 日均值并 shift(1)，绝不偷看当天或未来！
            (
                pl.col("matched_size")
                / (
                    pl.col("matched_size")
                    .rolling_mean(window_size=20, min_samples=1)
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
                    (pl.col("bid_size") + pl.col("ask_size"))
                    .rolling_mean(window_size=20, min_samples=1)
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
                    pl.col("spread")
                    .rolling_mean(window_size=20, min_samples=1)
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

    # 6. 隔夜 revealed_targets 特征（严格 shift(1) 取前一日或前 5 日，完全对齐线上推理 API）
    daily_tgt = (
        df.group_by(["stock_id", "date_id"])
        .agg(pl.col(TARGET_COL).abs().mean().alias("day_abs_tgt"))
        .sort(["stock_id", "date_id"])
        .with_columns(
            [
                pl.col("day_abs_tgt")
                .shift(1)
                .over("stock_id")
                .cast(pl.Float32)
                .alias("prev_day_stock_abs_tgt"),
                pl.col("day_abs_tgt")
                .rolling_mean(window_size=5, min_samples=1)
                .shift(1)
                .over("stock_id")
                .cast(pl.Float32)
                .alias("rolling_5d_stock_abs_tgt"),
            ]
        )
        .select(["stock_id", "date_id", "prev_day_stock_abs_tgt", "rolling_5d_stock_abs_tgt"])
    )
    df = (
        df.join(daily_tgt, on=["stock_id", "date_id"], how="left")
        .sort(["date_id", "seconds_in_bucket", "stock_id"])
        .with_columns(
            pl.col(TARGET_COL)
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("prev_day_same_sec_tgt")
        )
    )

    # 7. OLS 股票指数权重 & 加权合成指数（Synthetic Index）横截面特征
    if stock_weights is None:
        stock_weights = np.full(200, 1.0 / 200.0, dtype=np.float32)
    w_df = weights_to_df(stock_weights)
    df = df.join(w_df, on="stock_id", how="left").sort(["date_id", "seconds_in_bucket", "stock_id"])

    cs_keys = ["date_id", "seconds_in_bucket"]
    w_sum_expr = pl.col("stock_weight").sum().over(cs_keys) + 1e-8

    df = df.with_columns(
        [
            ((pl.col("wap") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum_expr)
            .cast(pl.Float32)
            .alias("index_wap"),
            ((pl.col("wap_ret_10s") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum_expr)
            .cast(pl.Float32)
            .alias("index_ret_10s"),
            ((pl.col("wap_ret_60s") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum_expr)
            .cast(pl.Float32)
            .alias("index_ret_60s"),
            (
                (pl.col("liquidity_imbalance") * pl.col("stock_weight")).sum().over(cs_keys)
                / w_sum_expr
            )
            .cast(pl.Float32)
            .alias("index_obi"),
            (
                (pl.col("signed_imbalance_ratio") * pl.col("stock_weight")).sum().over(cs_keys)
                / w_sum_expr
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
        ]
    )

    exclude = set(ID_COLS + [TARGET_COL])
    feature_cols = ["stock_id", "seconds_in_bucket"] + [c for c in df.columns if c not in exclude]
    return df, feature_cols
