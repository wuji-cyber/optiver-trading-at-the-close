import argparse
import gc
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import lightgbm as lgb
import numpy as np
import polars as pl

from src.config import DEFAULT_LGB_PARAMS, OUTPUT_DIR, TARGET_COL
from src.cv import build_time_series_splits, calc_mae, zero_sum_postprocess
from src.data import load_train_data
from src.features import build_features
from src.weights import fit_index_weights_ols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optiver LightGBM 时序 CV 训练")
    parser.add_argument(
        "--feature-set",
        type=str,
        default="top_v1",
        choices=["raw", "v1", "top_v1"],
        help="特征集合：raw=原始(13维), v1=基础量化(31维), top_v1=前排金牌全套特征",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="8GB Mac 快速验证模式：加载最近 120 天，3 折严格时序 CV",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="时序 CV 折数")
    parser.add_argument("--val-days", type=int, default=45, help="每折验证集天数")
    parser.add_argument("--num-boost-round", type=int, default=1500, help="最大迭代轮数")
    parser.add_argument("--early-stopping", type=int, default=100, help="早停轮数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    last_n_days = 120 if args.debug else None
    n_splits = 3 if args.debug else args.n_splits
    num_boost_round = 500 if args.debug else args.num_boost_round

    print("=" * 70)
    print(
        f"Optiver LightGBM | feature_set={args.feature_set} | "
        f"debug={args.debug} | n_splits={n_splits}"
    )
    print("=" * 70)

    # 1. 加载数据并先确定严格时序切分边界
    df = load_train_data(last_n_days=last_n_days, drop_null_target=True)
    splits = build_time_series_splits(
        date_ids=df["date_id"].to_numpy(),
        n_splits=n_splits,
        val_days=args.val_days,
        embargo_days=0,
    )

    # 2. 若启用前排金牌配方，严格只用第 1 折训练集历史数据通过 OLS 反解指数权重（零验证集泄露）
    stock_weights = None
    if args.feature_set == "top_v1":
        first_train_end = splits[0].train_dates[1]
        stock_weights, ols_r2 = fit_index_weights_ols(
            df.filter(pl.col("date_id") <= first_train_end)
        )
        print(
            f"[OLS Weights] 仅用 date_id <= {first_train_end} 反解 200 只股票权重完毕 | "
            f"R² = {ols_r2:.6f}"
        )

    # 3. 构建特征并释放 Polars 表内存
    df, feature_cols = build_features(
        df, feature_set=args.feature_set, stock_weights=stock_weights
    )
    print(
        f"[Features] 样本数: {df.height:,} | 特征数: {len(feature_cols)} | "
        f"Polars 占用: {df.estimated_size('mb'):.1f} MB"
    )

    date_ids = df["date_id"].to_numpy()
    seconds = df["seconds_in_bucket"].to_numpy()
    stock_ids = df["stock_id"].to_numpy()
    y = df[TARGET_COL].to_numpy().astype(np.float32, copy=False)
    X = df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    del df
    gc.collect()

    oof_preds = np.full(len(y), np.nan, dtype=np.float32)
    oof_mask = np.zeros(len(y), dtype=bool)
    feature_importance = np.zeros(len(feature_cols), dtype=np.float64)
    fold_results = []

    params = DEFAULT_LGB_PARAMS.copy()

    for sp in splits:
        print(
            f"\n--- Fold {sp.fold}/{len(splits)} | "
            f"Train dates: {sp.train_dates[0]}..{sp.train_dates[1]} ({len(sp.train_idx):,}) | "
            f"Val dates: {sp.val_dates[0]}..{sp.val_dates[1]} ({len(sp.val_idx):,}) ---"
        )

        dtrain = lgb.Dataset(
            X[sp.train_idx],
            label=y[sp.train_idx],
            feature_name=feature_cols,
            free_raw_data=True,
        )
        dval = lgb.Dataset(
            X[sp.val_idx],
            label=y[sp.val_idx],
            reference=dtrain,
            feature_name=feature_cols,
            free_raw_data=True,
        )

        model = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(stopping_rounds=args.early_stopping, verbose=False),
                lgb.log_evaluation(period=100),
            ],
        )

        val_pred = model.predict(X[sp.val_idx], num_iteration=model.best_iteration).astype(
            np.float32
        )
        val_pred_zs = zero_sum_postprocess(
            val_pred,
            date_ids[sp.val_idx],
            seconds[sp.val_idx],
            stock_ids=stock_ids[sp.val_idx] if stock_weights is not None else None,
            stock_weights=stock_weights,
        )

        mae_raw = calc_mae(y[sp.val_idx], val_pred)
        mae_zs = calc_mae(y[sp.val_idx], val_pred_zs)
        print(
            f"Fold {sp.fold} Best Iter: {model.best_iteration:4d} | "
            f"MAE (Raw): {mae_raw:.5f} | MAE (Weighted Zero-Sum): {mae_zs:.5f}"
        )

        oof_preds[sp.val_idx] = val_pred
        oof_mask[sp.val_idx] = True
        feature_importance += model.feature_importance(importance_type="gain") / len(splits)

        fold_results.append(
            {
                "fold": sp.fold,
                "train_dates": list(sp.train_dates),
                "val_dates": list(sp.val_dates),
                "best_iteration": int(model.best_iteration),
                "mae_raw": round(mae_raw, 6),
                "mae_zero_sum": round(mae_zs, 6),
            }
        )

        del dtrain, dval, model
        gc.collect()

    oof_mae_raw = calc_mae(y[oof_mask], oof_preds[oof_mask])
    oof_preds_zs = zero_sum_postprocess(
        oof_preds[oof_mask],
        date_ids[oof_mask],
        seconds[oof_mask],
        stock_ids=stock_ids[oof_mask] if stock_weights is not None else None,
        stock_weights=stock_weights,
    )
    oof_mae_zs = calc_mae(y[oof_mask], oof_preds_zs)

    print("\n" + "=" * 70)
    print(f"Overall OOF MAE (Raw)              : {oof_mae_raw:.5f}")
    print(f"Overall OOF MAE (Weighted Zero-Sum): {oof_mae_zs:.5f}")
    print(f"总耗时                             : {time.time() - t0:.1f}s")
    print("=" * 70)

    top_idx = np.argsort(feature_importance)[::-1][:20]
    print("\nTop-20 特征重要性 (Gain):")
    for rank, idx in enumerate(top_idx, start=1):
        print(f"  {rank:2d}. {feature_cols[idx]:<30s}: {feature_importance[idx]:,.1f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"lgb_{args.feature_set}{'_debug' if args.debug else ''}"
    np.save(OUTPUT_DIR / f"{tag}_oof.npy", oof_preds)

    summary = {
        "experiment": tag,
        "feature_set": args.feature_set,
        "num_features": len(feature_cols),
        "oof_mae_raw": round(oof_mae_raw, 6),
        "oof_mae_zero_sum": round(oof_mae_zs, 6),
        "folds": fold_results,
        "top_features": [
            {"feature": feature_cols[i], "gain": round(float(feature_importance[i]), 2)}
            for i in top_idx
        ],
    }
    summary_path = OUTPUT_DIR / f"{tag}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Saved] OOF 与实验报告已保存至: {summary_path}")


if __name__ == "__main__":
    main()
