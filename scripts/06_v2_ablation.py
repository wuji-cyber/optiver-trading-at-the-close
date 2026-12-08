"""Optiver V2 升级前本地严格消融实验：
1) 检验 OLS 合成指数权重在前半年 vs 后半年是否发生漂移；
2) 对比 V1 (77 维基线) 与 V2 新增候选特征块在严格 3 折时序 CV 上的真实 ΔMAE；
3) 检验指数时间衰减样本权重 (Time-Decay) 在严格 3 折时序 CV 上是否提分。
"""

import gc
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import lightgbm as lgb
import numpy as np
import polars as pl

from src.config import DEFAULT_LGB_PARAMS, TARGET_COL
from src.cv import build_time_series_splits, calc_mae, zero_sum_postprocess
from src.data import load_train_data
from src.weights import fit_index_weights_ols
import kaggle_late_submission as kls

EPS = 1e-6


def add_v2_candidate_features(df: pl.DataFrame) -> Dict[str, List[str]]:
    """在 V1 77 维特征基础上，按 4 个独立逻辑块添加候选特征并返回 {block_name: cols}。"""
    cs_keys = ["date_id", "seconds_in_bucket"]
    w_sum = pl.col("stock_weight").sum().over(cs_keys) + 1e-8

    # Block A: 日内开盘锚点 & 极值通道 & 累计失衡压力（100% 因果单日）
    df = df.with_columns(
        [
            (
                (pl.col("wap") / (pl.col("wap").first().over(["date_id", "stock_id"]) + EPS) - 1.0)
                * 1e4
            )
            .cast(pl.Float32)
            .alias("wap_vs_open_bp"),
            (
                (pl.col("wap") - pl.col("wap").cum_min().over(["date_id", "stock_id"]))
                / (
                    pl.col("wap").cum_max().over(["date_id", "stock_id"])
                    - pl.col("wap").cum_min().over(["date_id", "stock_id"])
                    + 1e-6
                )
            )
            .clip(0.0, 1.0)
            .cast(pl.Float32)
            .alias("wap_intraday_pos"),
            (
                pl.col("signed_imbalance_ratio")
                .cum_sum()
                .over(["date_id", "stock_id"])
                / (pl.col("seconds_in_bucket") / 10.0 + 1.0)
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
            (pl.col("wap_ret_10s") - pl.col("wap_ret_60s") / 6.0)
            .cast(pl.Float32)
            .alias("wap_accel_10s_60s"),
        ]
    )
    df = df.with_columns(
        [
            ((pl.col("wap_vs_open_bp") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum)
            .cast(pl.Float32)
            .alias("index_wap_vs_open_bp"),
        ]
    ).with_columns(
        [
            (pl.col("wap_vs_open_bp") - pl.col("index_wap_vs_open_bp"))
            .cast(pl.Float32)
            .alias("wap_vs_open_rel_index"),
        ]
    )
    block_a = [
        "wap_vs_open_bp",
        "index_wap_vs_open_bp",
        "wap_vs_open_rel_index",
        "wap_intraday_pos",
        "cum_mean_signed_imb",
        "matched_surge_10s",
        "wap_accel_10s_60s",
    ]

    # Block B: 补充关键截面相对价差 & 30s 指数相对收益 & 截面排序
    df = df.with_columns(
        [
            ((pl.col("wap_ret_30s") * pl.col("stock_weight")).sum().over(cs_keys) / w_sum)
            .cast(pl.Float32)
            .alias("index_ret_30s"),
            (pl.col("near_wap_diff") - pl.col("near_wap_diff").mean().over(cs_keys))
            .cast(pl.Float32)
            .alias("near_wap_cs_diff"),
            (pl.col("far_wap_diff") - pl.col("far_wap_diff").mean().over(cs_keys))
            .cast(pl.Float32)
            .alias("far_wap_cs_diff"),
            (
                pl.col("wap_vs_index_bp").rank().over(cs_keys)
                / (pl.col("wap_vs_index_bp").count().over(cs_keys) + EPS)
            )
            .cast(pl.Float32)
            .alias("wap_vs_index_cs_rank"),
            (
                pl.col("wap_ret_60s").rank().over(cs_keys)
                / (pl.col("wap_ret_60s").count().over(cs_keys) + EPS)
            )
            .cast(pl.Float32)
            .alias("ret_60s_cs_rank"),
            (
                pl.col("signed_imbalance_ratio").rank().over(cs_keys)
                / (pl.col("signed_imbalance_ratio").count().over(cs_keys) + EPS)
            )
            .cast(pl.Float32)
            .alias("signed_imb_cs_rank"),
        ]
    ).with_columns(
        [
            (pl.col("wap_ret_30s") - pl.col("index_ret_30s"))
            .cast(pl.Float32)
            .alias("ret_30s_vs_index"),
        ]
    )
    block_b = [
        "index_ret_30s",
        "ret_30s_vs_index",
        "near_wap_cs_diff",
        "far_wap_cs_diff",
        "wap_vs_index_cs_rank",
        "ret_60s_cs_rank",
        "signed_imb_cs_rank",
    ]

    # Block C: 盘口冲击吸收率 & 对数买卖量差 & 中间价相对参考价
    df = df.with_columns(
        [
            (
                (pl.col("imbalance_buy_sell_flag") * pl.col("imbalance_size"))
                / (pl.col("bid_size") + pl.col("ask_size") + EPS)
            )
            .clip(-50.0, 50.0)
            .cast(pl.Float32)
            .alias("imbalance_to_depth"),
            (
                (pl.col("bid_size").clip(0.0, 1e15) + 1.0).log()
                - (pl.col("ask_size").clip(0.0, 1e15) + 1.0).log()
            )
            .cast(pl.Float32)
            .alias("log_bid_ask_size_diff"),
            (((pl.col("mid_price") / (pl.col("reference_price") + EPS)) - 1.0) * 1e4)
            .clip(-500.0, 500.0)
            .cast(pl.Float32)
            .alias("mid_vs_ref_bp"),
            (
                pl.col("imbalance_size")
                / (pl.col("imbalance_size").sum().over(cs_keys) + EPS)
            )
            .cast(pl.Float32)
            .alias("imbalance_market_share"),
            (
                pl.col("matched_size")
                / (pl.col("matched_size").sum().over(cs_keys) + EPS)
            )
            .cast(pl.Float32)
            .alias("matched_market_share"),
        ]
    )
    block_c = [
        "imbalance_to_depth",
        "log_bid_ask_size_diff",
        "mid_vs_ref_bp",
        "imbalance_market_share",
        "matched_market_share",
    ]

    # Block D: 跨天严格因果 5 日同截面 target 均值 & 20 日股票历史波动/价差锚点
    df = df.sort(["date_id", "seconds_in_bucket", "stock_id"]).with_columns(
        [
            kls._rolling_mean(pl.col("target"), 5, 1)
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("roll5_same_sec_tgt"),
            kls._rolling_mean(pl.col("spread"), 20, 1)
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("hist_20d_spread_mean"),
            kls._rolling_mean(pl.col("log_depth"), 20, 1)
            .shift(1)
            .over(["stock_id", "seconds_in_bucket"])
            .cast(pl.Float32)
            .alias("hist_20d_log_depth_mean"),
        ]
    )
    block_d = [
        "roll5_same_sec_tgt",
        "hist_20d_spread_mean",
        "hist_20d_log_depth_mean",
    ]

    return df, {
        "block_A_intraday_anchor": block_a,
        "block_B_cs_rank_30s": block_b,
        "block_C_book_impact": block_c,
        "block_D_cross_day_anchor": block_d,
    }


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
        tr_d = date_ids[sp.train_idx].astype(np.float32)
        if min_time_weight < 0.999:
            d_min, d_max = float(tr_d.min()), float(tr_d.max())
            frac = (d_max - tr_d) / max(d_max - d_min, 1.0)
            lam = -np.log(min_time_weight)
            sw = np.exp(-lam * frac).astype(np.float32)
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
    print("=== [1] 检查全量 481 天 OLS 指数权重是否随时间漂移 ===")
    df_full = load_train_data(last_n_days=None, drop_null_target=True)
    w_early, r2_e = fit_index_weights_ols(df_full.filter(pl.col("date_id") <= 240))
    w_late, r2_l = fit_index_weights_ols(df_full.filter(pl.col("date_id") > 240))
    w_last90, r2_90 = fit_index_weights_ols(df_full.filter(pl.col("date_id") >= 390))
    corr_el = float(np.corrcoef(w_early, w_late)[0, 1])
    max_diff_el = float(np.max(np.abs(w_early - w_late)))
    l1_diff_el = float(np.sum(np.abs(w_early - w_late)))
    print(
        f"Early(0..240) R2={r2_e:.6f} vs Late(241..480) R2={r2_l:.6f} vs Last90 R2={r2_90:.6f}\n"
        f"  Weight Corr={corr_el:.6f} | Max |Δw|={max_diff_el:.6f} | Sum |Δw|={l1_diff_el:.6f}"
    )
    del df_full
    gc.collect()

    print("\n=== [2] 严格 3 折时序 CV 检验 V2 候选特征块 (最近 120 天) ===")
    df = load_train_data(last_n_days=120, drop_null_target=True)
    splits = build_time_series_splits(df["date_id"].to_numpy(), n_splits=3, val_days=45)
    first_train_end = splits[0].train_dates[1]
    stock_weights, _ = fit_index_weights_ols(df.filter(pl.col("date_id") <= first_train_end))

    feat_df = kls.compute_intraday_and_cs_features(df, stock_weights)
    feat_df = kls.add_cross_day_features_batch(feat_df)
    exclude = {"date_id", "time_id", "row_id", "target"}
    v1_cols = [c for c in feat_df.columns if c not in exclude]

    feat_df, blocks = add_v2_candidate_features(feat_df)
    all_cols = [c for c in feat_df.columns if c not in exclude]

    date_ids = feat_df["date_id"].to_numpy()
    seconds = feat_df["seconds_in_bucket"].to_numpy()
    stock_ids = feat_df["stock_id"].to_numpy()
    y = feat_df[TARGET_COL].to_numpy().astype(np.float32, copy=False)
    X_all = feat_df.select(all_cols).to_numpy().astype(np.float32, copy=False)
    del df, feat_df
    gc.collect()

    base = eval_cv(X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, v1_cols, splits)
    print(f"V1_base ({base['n_feat']} feat): MAE_zs={base['oof_zs']:.5f} | folds={base['folds']} ({base['sec']}s)")

    kept_blocks: List[str] = []
    for bname, bcols in blocks.items():
        res = eval_cv(
            X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, v1_cols + bcols, splits
        )
        delta = res["oof_zs"] - base["oof_zs"]
        pos_f = sum(a < b for a, b in zip(res["folds"], base["folds"]))
        print(
            f"+ {bname:<24s} ({res['n_feat']} feat): MAE_zs={res['oof_zs']:.5f} "
            f"(Δ={delta:+.5f}, 提分折={pos_f}/3) | folds={res['folds']} ({res['sec']}s)"
        )
        if delta < -0.00005 and pos_f >= 2:
            kept_blocks.append(bname)

    v2_cols = v1_cols + [c for b in kept_blocks for c in blocks[b]]
    if kept_blocks:
        res_comb = eval_cv(X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, v2_cols, splits)
        print(
            f"\nV2_selected ({res_comb['n_feat']} feat, blocks={kept_blocks}): "
            f"MAE_zs={res_comb['oof_zs']:.5f} (Δ={res_comb['oof_zs']-base['oof_zs']:+.5f}) "
            f"| folds={res_comb['folds']}"
        )
    else:
        res_comb = base
        print("\n没有单块满足 Δ<-0.00005 且 >=2/3 折提分，继续测试全合集与时间衰减。")

    res_all = eval_cv(X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, all_cols, splits)
    print(
        f"V2_all_blocks ({res_all['n_feat']} feat): MAE_zs={res_all['oof_zs']:.5f} "
        f"(Δ={res_all['oof_zs']-base['oof_zs']:+.5f}) | folds={res_all['folds']}"
    )

    print("\n=== [3] 检验 Time-Decay 样本权重 (在最佳特征集上) ===")
    best_cols = v2_cols if res_comb["oof_zs"] <= res_all["oof_zs"] else all_cols
    for mw in (0.7, 0.5):
        res_td = eval_cv(
            X_all, y, date_ids, seconds, stock_ids, stock_weights, all_cols, best_cols, splits,
            min_time_weight=mw,
        )
        print(
            f"TimeDecay(min_w={mw:.1f}): MAE_zs={res_td['oof_zs']:.5f} "
            f"(Δvs_unif={res_td['oof_zs']-min(res_comb['oof_zs'], res_all['oof_zs']):+.5f}) "
            f"| folds={res_td['folds']}"
        )


if __name__ == "__main__":
    main()
