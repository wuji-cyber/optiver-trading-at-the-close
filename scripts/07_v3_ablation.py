"""Optiver V3 升级前本地严格消融实验：
在 V2 (92 维) 基础上，独立检验冠军 hyd 的两大核心特征块在严格 3 折时序 CV 上的真实收益：
1) Block E (纳斯达克 300s / 480s 三阶段特征)：
   - 严格正数价格/量：阶段内相对起点比值 (first / col) + 阶段内零泄露因果累计均值比 (rolling_mean(100) / col)
   - 可正可负指标（失衡/紧迫度/收益）：阶段内相对起点差值 + 阶段内因果累计均值差值（修复 /0 爆 inf 隐患！）
2) Block F (全量核心特征批量横截面百分位 Rank + 均值差/比)：
   - 覆盖全部 16 个核心盘口/价差/动量/失衡指标，抗跨期波动率漂移！
"""

import gc
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import lightgbm as lgb
import numpy as np
import polars as pl

from src.config import DEFAULT_LGB_PARAMS, TARGET_COL
from src.cv import build_time_series_splits, calc_mae, zero_sum_postprocess
from src.data import load_train_data
from src.weights import fit_index_weights_ols

EPS = 1e-6
NUM_STOCKS = 200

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


def _log1p(expr: pl.Expr) -> pl.Expr:
    return (expr.clip(0.0, 1e15) + 1.0).log()


def _triplet_expr(c1: str, c2: str, c3: str, alias_name: str) -> pl.Expr:
    a, b, c = pl.col(c1), pl.col(c2), pl.col(c3)
    max_v = pl.max_horizontal(a, b, c)
    min_v = pl.min_horizontal(a, b, c)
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


def build_v2_92_features(df: pl.DataFrame, stock_weights: np.ndarray) -> Tuple[pl.DataFrame, List[str]]:
    w_df = pl.DataFrame(
        {
            "stock_id": np.arange(NUM_STOCKS, dtype=np.int16),
            "stock_weight": stock_weights.astype(np.float32),
        }
    )
    df = df.join(w_df, on="stock_id", how="left").sort(
        ["date_id", "seconds_in_bucket", "stock_id"]
    )

    df = df.with_columns(
        [
            (pl.col("ask_price") - pl.col("bid_price")).cast(pl.Float32).alias("spread"),
            ((pl.col("ask_price") + pl.col("bid_price")) * 0.5).cast(pl.Float32).alias("mid_price"),
            ((pl.col("bid_size") - pl.col("ask_size")) / (pl.col("bid_size") + pl.col("ask_size") + EPS))
            .cast(pl.Float32)
            .alias("liquidity_imbalance"),
            ((pl.col("imbalance_size") - pl.col("matched_size")) / (pl.col("imbalance_size") + pl.col("matched_size") + EPS))
            .cast(pl.Float32)
            .alias("matched_imbalance"),
            (pl.col("imbalance_buy_sell_flag") * pl.col("imbalance_size") / (pl.col("matched_size") + EPS))
            .clip(-20.0, 20.0)
            .cast(pl.Float32)
            .alias("signed_imbalance_ratio"),
            _log1p(pl.col("bid_size") + pl.col("ask_size")).cast(pl.Float32).alias("log_depth"),
            _log1p(pl.col("matched_size")).cast(pl.Float32).alias("log_matched_size"),
            (pl.col("imbalance_buy_sell_flag") * _log1p(pl.col("imbalance_size")))
            .cast(pl.Float32)
            .alias("signed_log_imbalance"),
            ((pl.col("reference_price") - pl.col("wap")) / (pl.col("wap") + EPS)).cast(pl.Float32).alias("ref_wap_diff"),
            ((pl.col("near_price") - pl.col("wap")) / (pl.col("wap") + EPS)).cast(pl.Float32).alias("near_wap_diff"),
            ((pl.col("far_price") - pl.col("wap")) / (pl.col("wap") + EPS)).cast(pl.Float32).alias("far_wap_diff"),
            (
                (pl.col("ask_price") - pl.col("bid_price"))
                * ((pl.col("bid_size") - pl.col("ask_size")) / (pl.col("bid_size") + pl.col("ask_size") + EPS))
            )
            .cast(pl.Float32)
            .alias("market_urgency"),
            (pl.col("seconds_in_bucket").cast(pl.Float32) * (2.0 * math.pi / 550.0)).sin().cast(pl.Float32).alias("sec_sin"),
            (pl.col("seconds_in_bucket").cast(pl.Float32) * (2.0 * math.pi / 550.0)).cos().cast(pl.Float32).alias("sec_cos"),
            (pl.col("seconds_in_bucket") >= 300).cast(pl.Float32).alias("is_late_auction"),
            (pl.col("date_id") % 5).cast(pl.Float32).alias("dow_proxy"),
        ]
    )

    df = df.with_columns(
        [
            ((pl.col(a) - pl.col(b)) / (pl.col(a) + pl.col(b) + EPS)).cast(pl.Float32).alias(f"pair_{a[:3]}_{b[:3]}")
            for a, b in SELECTED_PRICE_PAIRS
        ]
        + [_triplet_expr(a, b, c, f"trip_{a[:3]}_{b[:3]}_{c[:3]}") for a, b, c in SELECTED_TRIPLETS]
    )

    df = df.with_columns(
        [
            ((pl.col("wap") / (pl.col("wap").shift(k).over(["date_id", "stock_id"]) + EPS) - 1.0) * 1e4)
            .cast(pl.Float32)
            .alias(f"wap_ret_{k*10}s")
            for k in [1, 2, 3, 6, 12]
        ]
        + [
            (pl.col("liquidity_imbalance") - pl.col("liquidity_imbalance").shift(k).over(["date_id", "stock_id"]))
            .cast(pl.Float32)
            .alias(f"obi_diff_{k*10}s")
            for k in [1, 3, 6]
        ]
        + [
            (pl.col("signed_imbalance_ratio") - pl.col("signed_imbalance_ratio").shift(k).over(["date_id", "stock_id"]))
            .cast(pl.Float32)
            .alias(f"signed_imb_diff_{k*10}s")
            for k in [1, 3, 6]
        ]
        + [
            (pl.col("matched_size") / (pl.col("matched_size").first().over(["date_id", "stock_id"]) + EPS))
            .clip(0.0, 50.0)
            .cast(pl.Float32)
            .alias("matched_growth_intraday"),
            ((pl.col("wap") / (pl.col("wap").first().over(["date_id", "stock_id"]) + EPS) - 1.0) * 1e4)
            .cast(pl.Float32)
            .alias("wap_vs_open_bp"),
            (
                (pl.col("wap") - pl.col("wap").cum_min().over(["date_id", "stock_id"]))
                / (pl.col("wap").cum_max().over(["date_id", "stock_id"]) - pl.col("wap").cum_min().over(["date_id", "stock_id"]) + 1e-6)
            )
            .clip(0.0, 1.0)
            .cast(pl.Float32)
            .alias("wap_intraday_pos"),
            (
                pl.col("signed_imbalance_ratio").fill_null(0.0).cum_sum().over(["date_id", "stock_id"])
                / (pl.col("seconds_in_bucket").cast(pl.Float32) / 10.0 + 1.0)
            )
            .cast(pl.Float32)
            .alias("cum_mean_signed_imb"),
            ((pl.col("matched_size") - pl.col("matched_size").shift(1).over(["date_id", "stock_id"])) / (pl.col("matched_size") + EPS))
            .clip(-5.0, 5.0)
            .cast(pl.Float32)
            .alias("matched_surge_10s"),
        ]
    )

    df = df.with_columns(
        [
            pl.col("wap_ret_10s").rolling_std(6, min_samples=2).over(["date_id", "stock_id"]).cast(pl.Float32).alias("wap_rvol_60s"),
            pl.col("liquidity_imbalance").rolling_mean(6, min_samples=1).over(["date_id", "stock_id"]).cast(pl.Float32).alias("obi_rmean_60s"),
            (pl.col("wap_ret_10s") - pl.col("wap_ret_60s") / 6.0).cast(pl.Float32).alias("wap_accel_10s_60s"),
        ]
    )

    cs_keys = ["date_id", "seconds_in_bucket"]
    w_sum = pl.col("stock_weight").sum().over(cs_keys) + 1e-8

    df = df.with_columns(
        [
            ((pl.col("wap") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum).cast(pl.Float32).alias("index_wap"),
            ((pl.col("wap_ret_10s") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum).cast(pl.Float32).alias("index_ret_10s"),
            ((pl.col("wap_ret_60s") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum).cast(pl.Float32).alias("index_ret_60s"),
            ((pl.col("wap_vs_open_bp") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum).cast(pl.Float32).alias("index_wap_vs_open_bp"),
            ((pl.col("liquidity_imbalance") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum).cast(pl.Float32).alias("index_obi"),
            ((pl.col("signed_imbalance_ratio") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum).cast(pl.Float32).alias("index_signed_imb"),
            pl.col("wap_ret_60s").std().over(cs_keys).cast(pl.Float32).alias("cs_ret_60s_dispersion"),
            ((pl.col("imbalance_buy_sell_flag") * pl.col("imbalance_size")) / (pl.col("bid_size") + pl.col("ask_size") + EPS))
            .clip(-50.0, 50.0)
            .cast(pl.Float32)
            .alias("imbalance_to_depth"),
            (_log1p(pl.col("bid_size")) - _log1p(pl.col("ask_size"))).cast(pl.Float32).alias("log_bid_ask_size_diff"),
            (((pl.col("mid_price") / (pl.col("reference_price") + EPS)) - 1.0) * 1e4).clip(-500.0, 500.0).cast(pl.Float32).alias("mid_vs_ref_bp"),
            (pl.col("imbalance_size") / (pl.col("imbalance_size").sum().over(cs_keys) + EPS)).cast(pl.Float32).alias("imbalance_market_share"),
            (pl.col("matched_size") / (pl.col("matched_size").sum().over(cs_keys) + EPS)).cast(pl.Float32).alias("matched_market_share"),
        ]
    )

    df = df.with_columns(
        [
            ((pl.col("wap") - pl.col("index_wap")) * 1e4).cast(pl.Float32).alias("wap_vs_index_bp"),
            (pl.col("wap_ret_10s") - pl.col("index_ret_10s")).cast(pl.Float32).alias("ret_10s_vs_index"),
            (pl.col("wap_ret_60s") - pl.col("index_ret_60s")).cast(pl.Float32).alias("ret_60s_vs_index"),
            (pl.col("wap_vs_open_bp") - pl.col("index_wap_vs_open_bp")).cast(pl.Float32).alias("wap_vs_open_rel_index"),
            (pl.col("liquidity_imbalance") - pl.col("index_obi")).cast(pl.Float32).alias("obi_vs_index"),
            (pl.col("signed_imbalance_ratio") - pl.col("index_signed_imb")).cast(pl.Float32).alias("signed_imb_vs_index"),
            (pl.col("market_urgency") - pl.col("market_urgency").mean().over(cs_keys)).cast(pl.Float32).alias("urgency_cs_diff"),
            (pl.col("ref_wap_diff") - pl.col("ref_wap_diff").mean().over(cs_keys)).cast(pl.Float32).alias("ref_wap_cs_diff"),
            (pl.col("market_urgency").rank().over(cs_keys) / (pl.col("market_urgency").count().over(cs_keys) + EPS)).cast(pl.Float32).alias("urgency_cs_rank"),
            (pl.col("ref_wap_diff").rank().over(cs_keys) / (pl.col("ref_wap_diff").count().over(cs_keys) + EPS)).cast(pl.Float32).alias("ref_wap_cs_rank"),
        ]
    )

    # 跨天 8 维（严格 shift(1)）
    df = df.with_columns(
        [
            pl.col("matched_size").rolling_mean(20, min_samples=1).shift(1).over(["stock_id", "seconds_in_bucket"]).cast(pl.Float32).alias("_h20_m"),
            (pl.col("bid_size") + pl.col("ask_size")).rolling_mean(20, min_samples=1).shift(1).over(["stock_id", "seconds_in_bucket"]).cast(pl.Float32).alias("_h20_d"),
            pl.col("spread").rolling_mean(20, min_samples=1).shift(1).over(["stock_id", "seconds_in_bucket"]).cast(pl.Float32).alias("hist_20d_spread_mean"),
            pl.col("log_depth").rolling_mean(20, min_samples=1).shift(1).over(["stock_id", "seconds_in_bucket"]).cast(pl.Float32).alias("hist_20d_log_depth_mean"),
        ]
    ).with_columns(
        [
            (pl.col("matched_size") / (pl.col("_h20_m") + EPS)).clip(0.0, 20.0).cast(pl.Float32).alias("deseas_matched_ratio_20d"),
            ((pl.col("bid_size") + pl.col("ask_size")) / (pl.col("_h20_d") + EPS)).clip(0.0, 20.0).cast(pl.Float32).alias("deseas_depth_ratio_20d"),
            (pl.col("spread") / (pl.col("hist_20d_spread_mean") + EPS)).clip(0.0, 20.0).cast(pl.Float32).alias("deseas_spread_ratio_20d"),
        ]
    ).drop(["_h20_m", "_h20_d"])

    daily_tgt = (
        df.group_by(["stock_id", "date_id"])
        .agg(pl.col("target").abs().mean().alias("day_abs_tgt"))
        .sort(["stock_id", "date_id"])
        .with_columns(
            pl.col("day_abs_tgt").rolling_mean(5, min_samples=1).shift(1).over("stock_id").cast(pl.Float32).alias("rolling_5d_stock_abs_tgt")
        )
        .select(["stock_id", "date_id", "rolling_5d_stock_abs_tgt"])
    )
    df = (
        df.join(daily_tgt, on=["stock_id", "date_id"], how="left")
        .sort(["date_id", "seconds_in_bucket", "stock_id"])
        .with_columns(
            [
                pl.col("target").shift(1).over(["stock_id", "seconds_in_bucket"]).cast(pl.Float32).alias("prev_day_same_sec_tgt"),
                pl.col("target").rolling_mean(5, min_samples=1).shift(1).over(["stock_id", "seconds_in_bucket"]).cast(pl.Float32).alias("roll5_same_sec_tgt"),
            ]
        )
    )
    exclude = {"date_id", "time_id", "row_id", "target"}
    v2_cols = [c for c in df.columns if c not in exclude]
    return df, v2_cols


def add_hyd_v3_blocks(df: pl.DataFrame) -> Tuple[pl.DataFrame, Dict[str, List[str]]]:
    """在 V2 92 维基础上添加冠军 hyd 两大核心特征块（完全因果零泄露 + 修复 /0 inf 隐患）。"""
    df = df.sort(["date_id", "seconds_in_bucket", "stock_id"])
    df = df.with_columns(
        pl.when(pl.col("seconds_in_bucket") < 300)
        .then(0)
        .when(pl.col("seconds_in_bucket") < 480)
        .then(1)
        .otherwise(2)
        .cast(pl.Int8)
        .alias("sec_stage_group")
    )

    stage_keys = ["date_id", "sec_stage_group", "stock_id"]
    cs_keys = ["date_id", "seconds_in_bucket"]

    # Block E: 纳斯达克 300s/480s 三阶段特征（正数用比值，可正可负用差值，绝不爆 inf！）
    pos_stage_cols = ["wap", "bid_price", "ask_price", "reference_price", "spread", "log_depth", "log_matched_size"]
    signed_stage_cols = ["wap_vs_index_bp", "liquidity_imbalance", "signed_imbalance_ratio", "market_urgency", "ref_wap_diff"]

    e_exprs: List[pl.Expr] = []
    block_e: List[str] = ["sec_stage_group"]

    for col in pos_stage_cols:
        n1 = f"{col}_stg_first_ratio"
        n2 = f"{col}_stg_expmean_ratio"
        e_exprs.append(
            (pl.col(col).first().over(stage_keys) / (pl.col(col) + EPS))
            .clip(0.0, 10.0)
            .cast(pl.Float32)
            .alias(n1)
        )
        e_exprs.append(
            (pl.col(col).rolling_mean(100, min_samples=1).over(stage_keys) / (pl.col(col) + EPS))
            .clip(0.0, 10.0)
            .cast(pl.Float32)
            .alias(n2)
        )
        block_e.extend([n1, n2])

    for col in signed_stage_cols:
        n1 = f"{col}_stg_first_diff"
        n2 = f"{col}_stg_expmean_diff"
        e_exprs.append(
            (pl.col(col) - pl.col(col).first().over(stage_keys)).cast(pl.Float32).alias(n1)
        )
        e_exprs.append(
            (pl.col(col) - pl.col(col).rolling_mean(100, min_samples=1).over(stage_keys))
            .cast(pl.Float32)
            .alias(n2)
        )
        block_e.extend([n1, n2])

    # Block F: 全量核心特征批量横截面百分位 Rank + 关键正数均值比（抗跨期波动漂移！）
    rank_cols = [
        "wap", "wap_vs_index_bp", "wap_ret_10s", "wap_ret_60s", "wap_vs_open_bp",
        "liquidity_imbalance", "signed_imbalance_ratio", "matched_imbalance",
        "spread", "log_depth", "log_matched_size", "imbalance_to_depth",
        "near_wap_diff", "far_wap_diff", "wap_rvol_60s", "deseas_matched_ratio_20d",
    ]
    ratio_cs_cols = ["spread", "log_depth", "log_matched_size", "matched_size", "wap_rvol_60s"]

    f_exprs: List[pl.Expr] = []
    block_f: List[str] = []
    for col in rank_cols:
        nr = f"{col}_cs_rank"
        f_exprs.append(
            (pl.col(col).rank().over(cs_keys) / (pl.col(col).count().over(cs_keys) + EPS))
            .cast(pl.Float32)
            .alias(nr)
        )
        block_f.append(nr)
    for col in ratio_cs_cols:
        nm = f"{col}_cs_mean_ratio"
        f_exprs.append(
            (pl.col(col) / (pl.col(col).mean().over(cs_keys) + EPS))
            .clip(0.0, 20.0)
            .cast(pl.Float32)
            .alias(nm)
        )
        block_f.append(nm)

    df = df.with_columns(e_exprs + f_exprs)
    return df, {"block_E_hyd_3stage": block_e, "block_F_hyd_full_cs_rank": block_f}


def eval_cv(
    X_all: np.ndarray,
    y: np.ndarray,
    date_ids: np.ndarray,
    seconds: np.ndarray,
    stock_ids: np.ndarray,
    stock_weights: np.ndarray,
    all_cols: List[str],
    keep_cols: List[str],
    splits,
    min_time_weight: float = 1.0,
) -> Dict:
    t0 = time.time()
    col_idx = [all_cols.index(c) for c in keep_cols]
    X_sub = np.ascontiguousarray(X_all[:, col_idx], dtype=np.float32)

    oof = np.full(len(y), np.nan, dtype=np.float32)
    mask = np.zeros(len(y), dtype=bool)
    fold_maes = []

    for sp in splits:
        if min_time_weight < 0.999:
            tr_d = date_ids[sp.train_idx].astype(np.float32)
            d_min, d_max = float(tr_d.min()), float(tr_d.max())
            lam = -np.log(min_time_weight)
            sw = np.exp(-lam * (d_max - tr_d) / max(d_max - d_min, 1.0)).astype(np.float32)
        else:
            sw = None

        dtrain = lgb.Dataset(X_sub[sp.train_idx], label=y[sp.train_idx], weight=sw, free_raw_data=True)
        dval = lgb.Dataset(X_sub[sp.val_idx], label=y[sp.val_idx], reference=dtrain, free_raw_data=True)
        model = lgb.train(
            params=DEFAULT_LGB_PARAMS.copy(),
            train_set=dtrain,
            num_boost_round=500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        vp = model.predict(X_sub[sp.val_idx], num_iteration=model.best_iteration).astype(np.float32)
        vp_zs = zero_sum_postprocess(
            vp, date_ids[sp.val_idx], seconds[sp.val_idx],
            stock_ids=stock_ids[sp.val_idx], stock_weights=stock_weights,
        )
        fold_maes.append(round(calc_mae(y[sp.val_idx], vp_zs), 5))
        oof[sp.val_idx] = vp
        mask[sp.val_idx] = True
        del dtrain, dval, model
        gc.collect()

    oof_zs = calc_mae(
        y[mask],
        zero_sum_postprocess(
            oof[mask], date_ids[mask], seconds[mask],
            stock_ids=stock_ids[mask], stock_weights=stock_weights,
        ),
    )
    del X_sub
    gc.collect()
    return {
        "n_feat": len(keep_cols),
        "oof_zs": round(oof_zs, 5),
        "folds": fold_maes,
        "sec": round(time.time() - t0, 1),
    }


def main() -> None:
    df = load_train_data(last_n_days=120, drop_null_target=True)
    splits = build_time_series_splits(df["date_id"].to_numpy(), n_splits=3, val_days=45)
    first_train_end = splits[0].train_dates[1]
    stock_weights, _ = fit_index_weights_ols(df.filter(pl.col("date_id") <= first_train_end))

    feat_df, v2_cols = build_v2_92_features(df, stock_weights)
    feat_df, blocks = add_hyd_v3_blocks(feat_df)
    exclude = {"date_id", "time_id", "row_id", "target"}
    all_cols = [c for c in feat_df.columns if c not in exclude]

    date_ids = feat_df["date_id"].to_numpy()
    seconds = feat_df["seconds_in_bucket"].to_numpy()
    stock_ids = feat_df["stock_id"].to_numpy()
    y = feat_df[TARGET_COL].to_numpy().astype(np.float32, copy=False)
    X_all = feat_df.select(all_cols).to_numpy().astype(np.float32, copy=False)
    del df, feat_df
    gc.collect()

    print(f"=== V3 冠军特征块消融 (V2 基线={len(v2_cols)} 维, Block E=+{len(blocks['block_E_hyd_3stage'])}, Block F=+{len(blocks['block_F_hyd_full_cs_rank'])}) ===")
    base = eval_cv(X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, v2_cols, splits)
    print(f"V2_base ({base['n_feat']} feat, unif): MAE_zs={base['oof_zs']:.5f} | folds={base['folds']} ({base['sec']}s)")

    for bname, bcols in blocks.items():
        res = eval_cv(X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, v2_cols + bcols, splits)
        delta = res["oof_zs"] - base["oof_zs"]
        pos_f = sum(a < b for a, b in zip(res["folds"], base["folds"]))
        print(
            f"+ {bname:<26s} ({res['n_feat']} feat): MAE_zs={res['oof_zs']:.5f} "
            f"(Δ={delta:+.5f}, 提分折={pos_f}/3) | folds={res['folds']} ({res['sec']}s)"
        )

    v3_all = v2_cols + blocks["block_E_hyd_3stage"] + blocks["block_F_hyd_full_cs_rank"]
    res_comb = eval_cv(X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, v3_all, splits)
    print(
        f"V3_comb (E+F, {res_comb['n_feat']} feat, unif): MAE_zs={res_comb['oof_zs']:.5f} "
        f"(Δ={res_comb['oof_zs']-base['oof_zs']:+.5f}) | folds={res_comb['folds']} ({res_comb['sec']}s)"
    )
    res_td = eval_cv(
        X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, v3_all, splits, min_time_weight=0.70
    )
    print(
        f"V3_comb (E+F, {res_td['n_feat']} feat, min_w=0.7): MAE_zs={res_td['oof_zs']:.5f} "
        f"(Δvs_V2unif={res_td['oof_zs']-base['oof_zs']:+.5f}) | folds={res_td['folds']} ({res_td['sec']}s)"
    )


if __name__ == "__main__":
    main()
