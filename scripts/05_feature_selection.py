import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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


def get_feature_group(col: str) -> str:
    """将 104 个特征归类到对应的逻辑特征组，便于按组做分析。"""
    if col.startswith("pair_"):
        return "pairwise_price"
    if col.startswith("trip_p_"):
        return "triplet_price"
    if col.startswith("trip_s_"):
        return "triplet_size"
    if col in {
        "wap_ret_10s", "wap_ret_20s", "wap_ret_30s", "wap_ret_60s", "wap_ret_120s",
        "obi_diff_10s", "obi_diff_30s", "obi_diff_60s",
        "signed_imb_diff_10s", "signed_imb_diff_30s", "signed_imb_diff_60s",
        "matched_growth_intraday", "wap_rvol_60s", "obi_rmean_60s",
    }:
        return "temporal_lags"
    if col in {
        "sec_sin", "sec_cos", "is_late_auction", "dow_proxy",
        "deseas_matched_ratio_20d", "deseas_depth_ratio_20d", "deseas_spread_ratio_20d",
    }:
        return "seasonal_deseas"
    if col in {"prev_day_stock_abs_tgt", "rolling_5d_stock_abs_tgt", "prev_day_same_sec_tgt"}:
        return "revealed_targets"
    if col in {
        "stock_weight", "index_wap", "index_ret_10s", "index_ret_60s",
        "index_obi", "index_signed_imb", "cs_ret_60s_dispersion",
        "wap_vs_index_bp", "ret_10s_vs_index", "ret_60s_vs_index",
        "obi_vs_index", "signed_imb_vs_index", "urgency_cs_diff", "ref_wap_cs_diff",
    }:
        return "weighted_index_cs"
    if col in {
        "spread", "mid_price", "liquidity_imbalance", "matched_imbalance",
        "signed_imbalance_ratio", "log_depth", "ref_wap_diff", "near_wap_diff",
        "far_wap_diff", "market_urgency", "log_matched_size", "log_imbalance_size",
        "signed_log_imbalance", "wap_mid_pos",
    }:
        return "microstructure"
    return "raw"


def find_high_corr_pairs(
    X_train: np.ndarray,
    feature_cols: List[str],
    threshold: float = 0.98,
    max_rows: int = 200_000,
) -> List[Tuple[str, str, float]]:
    """严格在训练集抽样上扫描高度共线（|r| >= threshold）的“双胞胎”特征对。"""
    rng = np.random.default_rng(42)
    if X_train.shape[0] > max_rows:
        idx = rng.choice(X_train.shape[0], size=max_rows, replace=False)
        sub = X_train[idx].astype(np.float64, copy=True)
    else:
        sub = X_train.astype(np.float64, copy=True)

    # 计算成对有效样本的相关系数（对缺失列如 far_price 仅用双非空样本）
    F = sub.shape[1]
    col_means = np.nanmean(sub, axis=0)
    col_stds = np.nanstd(sub, axis=0)
    valid_mask = np.isfinite(sub)
    normed = np.where(valid_mask, (sub - col_means) / np.where(col_stds > 1e-12, col_stds, 1.0), 0.0)
    # 先用零填充内积快速筛出候选，再精确用交集样本复核
    counts = valid_mask.astype(np.float64).T @ valid_mask.astype(np.float64)
    approx_corr = (normed.T @ normed) / np.maximum(counts, 1.0)

    pairs: List[Tuple[str, str, float]] = []
    for i in range(F):
        for j in range(i + 1, F):
            if abs(approx_corr[i, j]) >= threshold - 0.05 and counts[i, j] > 1000:
                m = valid_mask[:, i] & valid_mask[:, j]
                xi, xj = sub[m, i], sub[m, j]
                si, sj = np.std(xi), np.std(xj)
                if si > 1e-12 and sj > 1e-12:
                    r = float(np.corrcoef(xi, xj)[0, 1])
                    if abs(r) >= threshold:
                        pairs.append((feature_cols[i], feature_cols[j], r))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    return pairs


def evaluate_subset(
    X_all: np.ndarray,
    y: np.ndarray,
    date_ids: np.ndarray,
    seconds: np.ndarray,
    stock_ids: np.ndarray,
    stock_weights: np.ndarray,
    all_cols: List[str],
    keep_cols: List[str],
    splits,
    num_boost_round: int = 500,
    early_stopping: int = 100,
) -> Dict:
    """在完全相同的严格 3 折时序 CV 上评估指定特征子集。"""
    t0 = time.time()
    col_to_idx = {c: i for i, c in enumerate(all_cols)}
    sel_idx = [col_to_idx[c] for c in keep_cols]
    X_sub = np.ascontiguousarray(X_all[:, sel_idx], dtype=np.float32)

    oof = np.full(len(y), np.nan, dtype=np.float32)
    mask = np.zeros(len(y), dtype=bool)
    fold_maes = []

    for sp in splits:
        dtrain = lgb.Dataset(X_sub[sp.train_idx], label=y[sp.train_idx], free_raw_data=True)
        dval = lgb.Dataset(
            X_sub[sp.val_idx], label=y[sp.val_idx], reference=dtrain, free_raw_data=True
        )
        model = lgb.train(
            params=DEFAULT_LGB_PARAMS.copy(),
            train_set=dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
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

    oof_raw = calc_mae(y[mask], oof[mask])
    oof_zs_pred = zero_sum_postprocess(
        oof[mask], date_ids[mask], seconds[mask],
        stock_ids=stock_ids[mask], stock_weights=stock_weights,
    )
    oof_zs = calc_mae(y[mask], oof_zs_pred)
    elapsed = time.time() - t0
    del X_sub
    gc.collect()
    return {
        "num_features": len(keep_cols),
        "oof_mae_raw": round(oof_raw, 5),
        "oof_mae_zs": round(oof_zs, 5),
        "fold_maes_zs": fold_maes,
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optiver 特征筛选与剪枝实验")
    parser.add_argument("--mode", choices=["diagnose", "benchmark"], required=True)
    parser.add_argument("--corr-thresh", type=float, default=0.98)
    parser.add_argument("--perm-rows", type=int, default=60_000, help="每折打乱评估抽样行数")
    args = parser.parse_args()

    df = load_train_data(last_n_days=120, drop_null_target=True)
    splits = build_time_series_splits(df["date_id"].to_numpy(), n_splits=3, val_days=45)
    first_train_end = splits[0].train_dates[1]
    stock_weights, _ = fit_index_weights_ols(df.filter(pl.col("date_id") <= first_train_end))
    df, feature_cols = build_features(df, feature_set="top_v1", stock_weights=stock_weights)

    date_ids = df["date_id"].to_numpy()
    seconds = df["seconds_in_bucket"].to_numpy()
    stock_ids = df["stock_id"].to_numpy()
    y = df[TARGET_COL].to_numpy().astype(np.float32, copy=False)
    X = df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    del df
    gc.collect()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    diag_path = OUTPUT_DIR / "feature_selection_diagnosis.json"

    if args.mode == "diagnose":
        t0 = time.time()
        print("=" * 72)
        print(f"[1/2] 扫描训练集高共线特征对 (|r| >= {args.corr_thresh}, 仅用 Fold-1 训练集)")
        print("=" * 72)
        corr_pairs = find_high_corr_pairs(X[splits[0].train_idx], feature_cols, threshold=args.corr_thresh)
        print(f"共发现 {len(corr_pairs)} 对高度共线特征 (|r| >= {args.corr_thresh}):")
        for a, b, r in corr_pairs:
            print(f"  {a:<26s} <-> {b:<26s} | r = {r:+.5f}")

        print("\n" + "=" * 72)
        print(f"[2/2] 3 折训练 + 验证集 Permutation Importance (每折 {args.perm_rows:,} 行)")
        print("=" * 72)
        F = len(feature_cols)
        gain_folds = np.zeros((len(splits), F), dtype=np.float64)
        perm_folds = np.zeros((len(splits), F), dtype=np.float64)
        rng = np.random.default_rng(42)

        for fi, sp in enumerate(splits):
            dtrain = lgb.Dataset(X[sp.train_idx], label=y[sp.train_idx], free_raw_data=True)
            dval = lgb.Dataset(
                X[sp.val_idx], label=y[sp.val_idx], reference=dtrain, free_raw_data=True
            )
            model = lgb.train(
                params=DEFAULT_LGB_PARAMS.copy(),
                train_set=dtrain,
                num_boost_round=500,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            gain_folds[fi] = model.feature_importance(importance_type="gain")

            # 在当前折验证集上抽样评估打乱单列后的 ΔMAE (正值=有用, 负值=拖后腿过拟合)
            val_sample_idx = rng.choice(
                sp.val_idx, size=min(args.perm_rows, len(sp.val_idx)), replace=False
            )
            X_val_s = X[val_sample_idx].copy()
            y_val_s = y[val_sample_idx]
            base_pred = model.predict(X_val_s, num_iteration=model.best_iteration)
            base_mae = calc_mae(y_val_s, base_pred)

            for c_idx in range(F):
                orig_col = X_val_s[:, c_idx].copy()
                rng.shuffle(X_val_s[:, c_idx])
                shuf_pred = model.predict(X_val_s, num_iteration=model.best_iteration)
                perm_folds[fi, c_idx] = calc_mae(y_val_s, shuf_pred) - base_mae
                X_val_s[:, c_idx] = orig_col

            print(f"  Fold {fi+1} 完成 (best_iter={model.best_iteration}, sample_base_mae={base_mae:.5f})")
            del dtrain, dval, model, X_val_s
            gc.collect()

        mean_gain = gain_folds.mean(axis=0)
        mean_perm = perm_folds.mean(axis=0)
        pos_folds = (perm_folds > 0).sum(axis=0)

        rows = []
        for i, col in enumerate(feature_cols):
            rows.append(
                {
                    "feature": col,
                    "group": get_feature_group(col),
                    "mean_gain": round(float(mean_gain[i]), 2),
                    "mean_perm_dmae": round(float(mean_perm[i]), 6),
                    "pos_folds": int(pos_folds[i]),
                    "fold_perm": [round(float(perm_folds[f, i]), 6) for f in range(len(splits))],
                }
            )
        rows.sort(key=lambda r: r["mean_perm_dmae"], reverse=True)

        print("\n--- Top-15 样本外最有用特征 (打乱后 MAE 恶化最多) ---")
        for rk, r in enumerate(rows[:15], 1):
            print(
                f"  {rk:2d}. {r['feature']:<28s} [{r['group']:<17s}] "
                f"ΔMAE={r['mean_perm_dmae']:+.5f} (正向折:{r['pos_folds']}/3) | Gain={r['mean_gain']:,.0f}"
            )

        print("\n--- Bottom-15 疑似冗余/拖后腿特征 (打乱后 MAE 反而下降或无变化) ---")
        for rk, r in enumerate(rows[-15:][::-1], 1):
            print(
                f"  {rk:2d}. {r['feature']:<28s} [{r['group']:<17s}] "
                f"ΔMAE={r['mean_perm_dmae']:+.5f} (正向折:{r['pos_folds']}/3) | Gain={r['mean_gain']:,.0f}"
            )

        # 按逻辑组汇总
        group_stats: Dict[str, Dict] = {}
        for r in rows:
            g = r["group"]
            group_stats.setdefault(g, {"count": 0, "sum_perm": 0.0, "neg_cnt": 0, "all3_pos": 0})
            group_stats[g]["count"] += 1
            group_stats[g]["sum_perm"] += r["mean_perm_dmae"]
            if r["mean_perm_dmae"] <= 0:
                group_stats[g]["neg_cnt"] += 1
            if r["pos_folds"] == 3:
                group_stats[g]["all3_pos"] += 1

        print("\n--- 按逻辑特征组汇总 ---")
        for g, st in sorted(group_stats.items(), key=lambda kv: kv[1]["sum_perm"], reverse=True):
            print(
                f"  {g:<18s} | 数量={st['count']:2d} | ΔMAE总和={st['sum_perm']:+.5f} | "
                f"3折全正={st['all3_pos']:2d} | 零/负贡献={st['neg_cnt']:2d}"
            )

        payload = {
            "corr_threshold": args.corr_thresh,
            "high_corr_pairs": [{"a": a, "b": b, "r": round(r, 6)} for a, b, r in corr_pairs],
            "features": rows,
            "group_stats": group_stats,
        }
        diag_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[Saved] 诊断报告已保存至: {diag_path} (总耗时 {time.time()-t0:.1f}s)")

    else:
        if not diag_path.exists():
            raise FileNotFoundError(f"请先运行 --mode diagnose 生成 {diag_path}")
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        feat_rows = diag["features"]
        gain_map = {r["feature"]: r["mean_gain"] for r in feat_rows}
        perm_map = {r["feature"]: r["mean_perm_dmae"] for r in feat_rows}

        # 1) 仅去共线冗余（每对 |r|>=0.98 中保留 Gain 更高的那个）
        drop_corr = set()
        for p in diag["high_corr_pairs"]:
            a, b = p["a"], p["b"]
            if a in drop_corr or b in drop_corr:
                continue
            drop_corr.add(b if gain_map[a] >= gain_map[b] else a)
        cols_dedup = [c for c in feature_cols if c not in drop_corr]

        # 2) 按组砍掉所有 24 个 Triplet 三元组特征（验证它们到底值不值 24 维！）
        cols_no_trip = [c for c in feature_cols if not c.startswith("trip_")]

        # 2b) 精准瘦身（仅删 |r|>=0.998 真代数双胞胎，保留 cross-sectional 差异 + 删 24 个三元组，零验证集偷看！）
        drop_strict_twins = set()
        for p in diag["high_corr_pairs"]:
            if abs(p["r"]) < 0.998:
                continue
            a, b = p["a"], p["b"]
            if a in drop_strict_twins or b in drop_strict_twins:
                continue
            drop_strict_twins.add(b if gain_map[a] >= gain_map[b] else a)
        cols_clean_lean = [
            c for c in feature_cols if (c not in drop_strict_twins) and (not c.startswith("trip_"))
        ]

        # 3) 仅保留“样本外正向贡献”特征（去共线 + 至少 2/3 折 ΔMAE > 0）
        cols_pos2 = [
            r["feature"] for r in feat_rows
            if r["feature"] not in drop_corr and r["pos_folds"] >= 2 and r["mean_perm_dmae"] > 0
        ]

        # 4) 极致精简：去共线后按 Permutation ΔMAE 取 Top-45 和 Top-30
        ranked_dedup = [r["feature"] for r in feat_rows if r["feature"] not in drop_corr]
        cols_top45 = ranked_dedup[:45]
        cols_top30 = ranked_dedup[:30]

        # 5) 严格按训练集 Gain（完全不看验证集打乱，零选择偏差）去共线后取 Top-50
        ranked_gain_dedup = sorted(cols_dedup, key=lambda c: gain_map[c], reverse=True)
        cols_gain50 = ranked_gain_dedup[:50]

        candidates = [
            ("all_104 (对照基准)", feature_cols),
            (f"dedup_corr_098 ({len(cols_dedup)}维, 去|r|>=0.98)", cols_dedup),
            (f"no_triplets ({len(cols_no_trip)}维, 删24个三元组)", cols_no_trip),
            (f"clean_lean ({len(cols_clean_lean)}维, 去0.998双胞胎+删三元组)", cols_clean_lean),
            (f"gain_top50_dedup ({len(cols_gain50)}维, 纯训练集Gain)", cols_gain50),
            (f"perm_pos2_dedup ({len(cols_pos2)}维, ≥2折样本外正向)", cols_pos2),
            (f"perm_top45_dedup ({len(cols_top45)}维, 精简45维)", cols_top45),
            (f"perm_top30_dedup ({len(cols_top30)}维, 极致30维)", cols_top30),
        ]

        print("=" * 78)
        print("开始特征剪枝子集同口径对比 (严格 3 折时序 CV + OLS 加权 Zero-Sum)")
        print("=" * 78)
        results = []
        for name, cols in candidates:
            res = evaluate_subset(
                X, y, date_ids, seconds, stock_ids, stock_weights, feature_cols, cols, splits
            )
            res["name"] = name
            res["dropped_corr_cols"] = sorted(drop_corr) if "dedup_corr" in name else None
            results.append(res)
            print(
                f"  {name:<44s} | OOF(ZS)={res['oof_mae_zs']:.5f} | "
                f"folds={res['fold_maes_zs']} | {res['elapsed_s']:5.1f}s"
            )

        out_path = OUTPUT_DIR / "feature_selection_benchmark.json"
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[Saved] 对比报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
