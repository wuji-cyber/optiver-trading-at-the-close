import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from src.config import TARGET_COL
from src.data import load_train_data


def main() -> None:
    df = load_train_data(drop_null_target=False)

    print("=" * 60)
    print("Optiver - Trading at the Close | 数据集快速体检 (EDA)")
    print("=" * 60)
    print(f"总行数 x 列数 : {df.height:,} x {df.width}")
    print(f"内存占用      : {df.estimated_size('mb'):.1f} MB (float32/int16 压缩后)")
    print(f"股票数量      : {df['stock_id'].n_unique()}")
    print(
        f"交易日范围    : {df['date_id'].min()} ~ {df['date_id'].max()} "
        f"(共 {df['date_id'].n_unique()} 天)"
    )
    print(
        f"日内时间桶    : {df['seconds_in_bucket'].min()}s ~ {df['seconds_in_bucket'].max()}s "
        f"(共 {df['seconds_in_bucket'].n_unique()} 个截面)"
    )

    print("\n--- 缺失值统计 (仅显示有缺失的列) ---")
    null_counts = df.null_count()
    for col in df.columns:
        cnt = int(null_counts[col][0])
        if cnt > 0:
            pct = cnt / df.height * 100
            print(f"  {col:<26s}: {cnt:>10,d} ({pct:5.2f}%)")

    print("\n--- Target 分布统计 (bp / 基点) ---")
    target_valid = df.filter(
        pl.col(TARGET_COL).is_not_null() & pl.col(TARGET_COL).is_not_nan()
    )[TARGET_COL]
    target_invalid_cnt = df.height - target_valid.len()
    print(f"  有效样本数: {target_valid.len():,} (缺失/NaN: {target_invalid_cnt:,})")
    stats = {
        "mean": target_valid.mean(),
        "std": target_valid.std(),
        "min": target_valid.min(),
        "p01": target_valid.quantile(0.01),
        "p50": target_valid.median(),
        "p99": target_valid.quantile(0.99),
        "max": target_valid.max(),
    }
    for k, v in stats.items():
        print(f"  {k:<6s}: {v:>10.4f}")

    zero_baseline_mae = float(target_valid.abs().mean())
    print(f"\n朴素全 0 预测 MAE 基准: {zero_baseline_mae:.5f}")


if __name__ == "__main__":
    main()
