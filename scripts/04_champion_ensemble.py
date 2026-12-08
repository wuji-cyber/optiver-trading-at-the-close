import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
from scipy.optimize import minimize

from src.config import OUTPUT_DIR, TARGET_COL
from src.cv import build_time_series_splits, calc_mae, zero_sum_postprocess
from src.data import load_train_data
from src.weights import fit_index_weights_ols


def main() -> None:
    parser = argparse.ArgumentParser(description="Optiver 冠军 50/30/20 异构模型融合评估")
    parser.add_argument("--debug", action="store_true", help="读取 debug 模式 OOF")
    args = parser.parse_args()

    suffix = "_debug" if args.debug else ""
    lgb_oof = np.load(OUTPUT_DIR / f"lgb_top_v1{suffix}_oof.npy")
    gru_oof = np.load(OUTPUT_DIR / f"gru_top_v1{suffix}_oof.npy")
    tfm_oof = np.load(OUTPUT_DIR / f"transformer_top_v1{suffix}_oof.npy")

    last_n_days = 120 if args.debug else None
    n_splits = 3 if args.debug else 5
    df = load_train_data(last_n_days=last_n_days, drop_null_target=True)
    splits = build_time_series_splits(df["date_id"].to_numpy(), n_splits=n_splits, val_days=45)

    first_train_end = splits[0].train_dates[1]
    stock_weights, _ = fit_index_weights_ols(df.filter(pl.col("date_id") <= first_train_end))

    date_ids = df["date_id"].to_numpy()
    seconds = df["seconds_in_bucket"].to_numpy()
    stock_ids = df["stock_id"].to_numpy()
    y = df[TARGET_COL].to_numpy().astype(np.float32)

    mask = np.isfinite(lgb_oof) & np.isfinite(gru_oof) & np.isfinite(tfm_oof)
    y_m = y[mask]
    d_m, s_m, st_m = date_ids[mask], seconds[mask], stock_ids[mask]

    def eval_pred(p: np.ndarray) -> float:
        p_zs = zero_sum_postprocess(p, d_m, s_m, stock_ids=st_m, stock_weights=stock_weights)
        return calc_mae(y_m, p_zs)

    mae_lgb = eval_pred(lgb_oof[mask])
    mae_gru = eval_pred(gru_oof[mask])
    mae_tfm = eval_pred(tfm_oof[mask])

    # 1. 冠军原版固定配方: 50% GBDT + 30% GRU + 20% Cross-Stock Transformer
    champ_pred = 0.50 * lgb_oof[mask] + 0.30 * gru_oof[mask] + 0.20 * tfm_oof[mask]
    mae_champ = eval_pred(champ_pred)

    # 2. 搜索最优融合权重（验证各模型互补贡献）
    P = np.vstack([lgb_oof[mask], gru_oof[mask], tfm_oof[mask]])  # (3, M)
    # 先各自做加权 Zero-Sum 后再线性组合等价（线性算子可交换！）
    P_zs = np.vstack(
        [
            zero_sum_postprocess(lgb_oof[mask], d_m, s_m, stock_ids=st_m, stock_weights=stock_weights),
            zero_sum_postprocess(gru_oof[mask], d_m, s_m, stock_ids=st_m, stock_weights=stock_weights),
            zero_sum_postprocess(tfm_oof[mask], d_m, s_m, stock_ids=st_m, stock_weights=stock_weights),
        ]
    )
    res = minimize(
        lambda w: float(np.mean(np.abs(y_m - (w[0] * P_zs[0] + w[1] * P_zs[1] + w[2] * P_zs[2])))),
        x0=[0.5, 0.3, 0.2],
        bounds=[(0.0, 1.0)] * 3,
        constraints={"type": "eq", "fun": lambda w: sum(w) - 1.0},
        method="SLSQP",
    )
    opt_w = res.x
    mae_opt = float(res.fun)

    print("=" * 70)
    print("Optiver 冠军异构模型融合评估报告 (全部经 OLS 加权 Zero-Sum 后处理)")
    print("=" * 70)
    print(f"  单模型 1 - LightGBM (GBDT)             : {mae_lgb:.5f}")
    print(f"  单模型 2 - Causal Temporal GRU         : {mae_gru:.5f}")
    print(f"  单模型 3 - Cross-Stock Transformer     : {mae_tfm:.5f}")
    print("-" * 70)
    print(f"  冠军配方 (0.50 GBDT + 0.30 GRU + 0.20 TFM): {mae_champ:.5f}")
    print(
        f"  最优权重 ({opt_w[0]:.2f} GBDT + {opt_w[1]:.2f} GRU + {opt_w[2]:.2f} TFM): {mae_opt:.5f}"
    )
    print("=" * 70)

    report = {
        "mae_lgb_top_v1": round(mae_lgb, 6),
        "mae_gru_top_v1": round(mae_gru, 6),
        "mae_transformer_top_v1": round(mae_tfm, 6),
        "mae_champion_50_30_20": round(mae_champ, 6),
        "optimal_weights": [round(float(x), 4) for x in opt_w],
        "mae_optimal_ensemble": round(mae_opt, 6),
    }
    out_path = OUTPUT_DIR / f"champion_ensemble{suffix}_summary.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] 融合报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
