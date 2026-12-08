import argparse
import gc
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import OUTPUT_DIR, TARGET_COL
from src.cv import build_time_series_splits, calc_mae, zero_sum_postprocess
from src.data import load_train_data
from src.features import build_features
from src.nn_models import CrossStockTransformer, TemporalGRUModel
from src.weights import fit_index_weights_ols


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optiver 冠军配方深度模型训练 (GRU / Transformer)")
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=["gru", "transformer"],
        help="选择模型架构：gru=单向时序 GRU，transformer=横截面股票注意力网络",
    )
    parser.add_argument("--debug", action="store_true", help="120 天 3 折快速验证模式")
    parser.add_argument("--epochs", type=int, default=8, help="每折最大训练轮数")
    parser.add_argument("--lr", type=float, default=2e-3, help="峰值学习率")
    return parser.parse_args()


def fit_fold_scaler(X_train_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """仅在当前折训练集上统计中位数和标准差，防止标准化统计量泄露未来分布。"""
    medians = np.nanmedian(X_train_flat, axis=0).astype(np.float32)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
    filled = np.where(np.isfinite(X_train_flat), X_train_flat, medians)
    stds = np.std(filled, axis=0).astype(np.float32)
    stds = np.where(stds > 1e-5, stds, 1.0).astype(np.float32)
    return medians, stds


def transform_grid(
    grid_x: np.ndarray, medians: np.ndarray, stds: np.ndarray
) -> np.ndarray:
    """用训练集统计量填充 NaN、标准化，并裁剪至 [-8, 8] 抑制金融厚尾异常梯度。"""
    out = np.where(np.isfinite(grid_x), grid_x, medians)
    out = (out - medians) / stds
    np.clip(out, -8.0, 8.0, out=out)
    return out.astype(np.float32, copy=False)


def main() -> None:
    args = parse_args()
    set_seed(42)
    torch.set_num_threads(min(8, torch.get_num_threads() or 4))
    t0 = time.time()

    last_n_days = 120 if args.debug else None
    n_splits = 3 if args.debug else 5

    print("=" * 70)
    print(f"Optiver Champion NN | arch={args.arch} | debug={args.debug} | epochs={args.epochs}")
    print("=" * 70)

    df = load_train_data(last_n_days=last_n_days, drop_null_target=True)
    splits = build_time_series_splits(
        date_ids=df["date_id"].to_numpy(), n_splits=n_splits, val_days=45
    )

    first_train_end = splits[0].train_dates[1]
    stock_weights, _ = fit_index_weights_ols(df.filter(pl.col("date_id") <= first_train_end))
    df, feature_cols = build_features(df, feature_set="top_v1", stock_weights=stock_weights)

    # 连续特征（剔除类别列 stock_id，stock_id 通过 Embedding 单独编码）
    cont_cols = [c for c in feature_cols if c != "stock_id"]
    F = len(cont_cols)
    N = df.height

    date_ids = df["date_id"].to_numpy()
    seconds = df["seconds_in_bucket"].to_numpy()
    stock_ids = df["stock_id"].to_numpy()
    y_flat = df[TARGET_COL].to_numpy().astype(np.float32, copy=False)
    X_cont_flat = df.select(cont_cols).to_numpy().astype(np.float32, copy=False)
    del df
    gc.collect()

    # 将扁平表映射成规整的 4D 时空网格: (D 天, S=200 只股票, T=55 个时间步, F 维连续特征)
    unique_dates = np.sort(np.unique(date_ids))
    date_to_d = np.full(int(unique_dates.max()) + 1, -1, dtype=np.int32)
    date_to_d[unique_dates] = np.arange(len(unique_dates), dtype=np.int32)

    D = len(unique_dates)
    S = 200
    T = 55
    d_idx = date_to_d[date_ids]
    t_idx = (seconds // 10).astype(np.int32)
    s_idx = stock_ids.astype(np.int32)

    grid_x = np.full((D, S, T, F), np.nan, dtype=np.float32)
    grid_y = np.zeros((D, S, T), dtype=np.float32)
    grid_valid = np.zeros((D, S, T), dtype=bool)
    grid_row_id = np.full((D, S, T), -1, dtype=np.int32)

    grid_x[d_idx, s_idx, t_idx] = X_cont_flat
    grid_y[d_idx, s_idx, t_idx] = y_flat
    grid_valid[d_idx, s_idx, t_idx] = True
    grid_row_id[d_idx, s_idx, t_idx] = np.arange(N, dtype=np.int32)

    oof_preds = np.full(N, np.nan, dtype=np.float32)
    oof_mask = np.zeros(N, dtype=bool)
    fold_results = []

    for sp in splits:
        tr_d_mask = (unique_dates >= sp.train_dates[0]) & (unique_dates <= sp.train_dates[1])
        va_d_mask = (unique_dates >= sp.val_dates[0]) & (unique_dates <= sp.val_dates[1])

        medians, stds = fit_fold_scaler(X_cont_flat[sp.train_idx])
        tr_x = transform_grid(grid_x[tr_d_mask], medians, stds)
        va_x = transform_grid(grid_x[va_d_mask], medians, stds)
        tr_y, va_y = grid_y[tr_d_mask], grid_y[va_d_mask]
        tr_v, va_v = grid_valid[tr_d_mask], grid_valid[va_d_mask]
        va_rows = grid_row_id[va_d_mask]

        D_tr, D_va = tr_x.shape[0], va_x.shape[0]

        if args.arch == "gru":
            # (D, S, T, F) -> (D*S, T=55, F)：每条样本是一只股票在某天的 55 步序列
            tr_ds = TensorDataset(
                torch.from_numpy(tr_x.reshape(D_tr * S, T, F)),
                torch.from_numpy(np.tile(np.arange(S, dtype=np.int64), D_tr)),
                torch.from_numpy(tr_y.reshape(D_tr * S, T)),
                torch.from_numpy(tr_v.reshape(D_tr * S, T)),
            )
            va_ds = TensorDataset(
                torch.from_numpy(va_x.reshape(D_va * S, T, F)),
                torch.from_numpy(np.tile(np.arange(S, dtype=np.int64), D_va)),
            )
            model = TemporalGRUModel(num_cont_features=F, num_stocks=S, hidden_dim=64, num_layers=2)
            batch_size = 256
        else:
            # (D, S, T, F) -> (D, T, S, F) -> (D*T, S=200, F)：每条样本是同一时刻全市场 200 只股票截面
            tr_xt = np.transpose(tr_x, (0, 2, 1, 3)).reshape(D_tr * T, S, F)
            tr_yt = np.transpose(tr_y, (0, 2, 1)).reshape(D_tr * T, S)
            tr_vt = np.transpose(tr_v, (0, 2, 1)).reshape(D_tr * T, S)
            va_xt = np.transpose(va_x, (0, 2, 1, 3)).reshape(D_va * T, S, F)
            va_vt = np.transpose(va_v, (0, 2, 1)).reshape(D_va * T, S)

            tr_ds = TensorDataset(
                torch.from_numpy(tr_xt),
                torch.from_numpy(~tr_vt),  # pad_mask: True 表示缺失
                torch.from_numpy(tr_yt),
                torch.from_numpy(tr_vt),
            )
            va_ds = TensorDataset(
                torch.from_numpy(va_xt),
                torch.from_numpy(~va_vt),
            )
            model = CrossStockTransformer(num_cont_features=F, num_stocks=S, d_model=64, nhead=4, num_layers=2)
            batch_size = 64

        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

        best_mae = float("inf")
        best_val_pred_flat = None
        best_epoch = 0

        print(f"\n--- Fold {sp.fold}/{len(splits)} | Train days: {D_tr} | Val days: {D_va} ---")
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in tr_loader:
                bx, b_aux, by, bv = batch
                optimizer.zero_grad()
                pred = model(bx, b_aux)
                # Masked L1 Loss（严格对齐赛题 MAE 指标）
                loss = (torch.abs(pred - by) * bv.float()).sum() / (bv.float().sum() + 1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            # 验证集评估
            model.eval()
            preds_list = []
            with torch.no_grad():
                for bx, b_aux in va_loader:
                    preds_list.append(model(bx, b_aux).numpy())
            va_pred_mat = np.concatenate(preds_list, axis=0)

            if args.arch == "gru":
                va_pred_grid = va_pred_mat.reshape(D_va, S, T)
            else:
                va_pred_grid = np.transpose(va_pred_mat.reshape(D_va, T, S), (0, 2, 1))

            valid_rows = va_rows[va_v]
            pred_on_rows = va_pred_grid[va_v].astype(np.float32)
            # 对齐回原始扁平索引顺序
            order = np.argsort(valid_rows)
            sorted_rows = valid_rows[order]
            sorted_preds = pred_on_rows[order]

            preds_zs = zero_sum_postprocess(
                sorted_preds,
                date_ids[sorted_rows],
                seconds[sorted_rows],
                stock_ids=stock_ids[sorted_rows],
                stock_weights=stock_weights,
            )
            ep_mae = calc_mae(y_flat[sorted_rows], preds_zs)
            if epoch in (1, 4, args.epochs) or ep_mae < best_mae:
                print(f"  Epoch {epoch:2d}/{args.epochs} | Val MAE (Weighted Zero-Sum): {ep_mae:.5f}")
            if ep_mae < best_mae:
                best_mae = ep_mae
                best_epoch = epoch
                best_val_pred_flat = sorted_preds.copy()

        oof_preds[sp.val_idx] = best_val_pred_flat
        oof_mask[sp.val_idx] = True
        print(f"Fold {sp.fold} Best Epoch: {best_epoch} | Best MAE: {best_mae:.5f}")
        fold_results.append({"fold": sp.fold, "best_epoch": best_epoch, "mae_zero_sum": round(best_mae, 6)})

        del tr_x, va_x, tr_ds, va_ds, model
        gc.collect()

    oof_mae_raw = calc_mae(y_flat[oof_mask], oof_preds[oof_mask])
    oof_preds_zs = zero_sum_postprocess(
        oof_preds[oof_mask],
        date_ids[oof_mask],
        seconds[oof_mask],
        stock_ids=stock_ids[oof_mask],
        stock_weights=stock_weights,
    )
    oof_mae_zs = calc_mae(y_flat[oof_mask], oof_preds_zs)

    print("\n" + "=" * 70)
    print(f"[{args.arch.upper()}] Overall OOF MAE (Raw)              : {oof_mae_raw:.5f}")
    print(f"[{args.arch.upper()}] Overall OOF MAE (Weighted Zero-Sum): {oof_mae_zs:.5f}")
    print(f"总耗时                                       : {time.time() - t0:.1f}s")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.arch}_top_v1{'_debug' if args.debug else ''}"
    np.save(OUTPUT_DIR / f"{tag}_oof.npy", oof_preds)
    summary = {
        "experiment": tag,
        "arch": args.arch,
        "num_cont_features": F,
        "oof_mae_raw": round(oof_mae_raw, 6),
        "oof_mae_zero_sum": round(oof_mae_zs, 6),
        "folds": fold_results,
    }
    (OUTPUT_DIR / f"{tag}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
