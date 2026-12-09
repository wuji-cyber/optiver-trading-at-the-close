# Optiver - Trading at the Close 冠军配方复现与迭代工程

面向 **8GB 内存 Mac + Kaggle T4 GPU** 优化的纳斯达克尾盘集合竞价高频量化研究仓库，完整跑通从**数据压缩、OLS 逆向工程、特征消融剪枝、异构模型融合到 Kaggle 实盘流式 API 全族在线学习**的全链路闭环。

> **Kaggle 2024 实盘私榜验证阶梯（4,436 支队伍，严格单调提分 → Top 0.20% 金牌）**
> - **V4（纯 CPU 77 维 + OLS 权重 + LGB/CB）**：Private MAE = **`5.4618`**
> - **V6 / V1（GPU 77 维 + CatBoost GPU + LGB + Transformer）**：Private MAE = **`5.4615`**（**#47 / 4,436，Top 1.06% 高银**）
> - **V8 / V2（GPU 92 维 + Time-Decay + 五模 + 10 日重训）**：Private MAE = **`5.4613`**
> - **V9 / V3（全 GPU + 117 维含 `hyd` 300s/480s 三阶段特征 + 45d 自动早停校准 + 12d 全族重训）**：Private MAE = **`5.4312`**（单步暴降 **`-0.0301`**，**#9 / 4,436，Top 0.20% 金牌！** Commit 仅 `25m 23s`，提速 `4.7x`）
> - **V3.1（日志实证手术：剔除 `best_iter=8` 的 XGBoost L1 拖油瓶 + 释放 CatBoost 至 7500 校准 / 3 种子多深度 `d=[8,8,7]` + 2 种子 Transformer & 2 种子 GRU 黄金三强）**：已通过全量本地校验，冲刺 Top 5！

## 目录结构

```text
optiver-close/
├── data/                              # train.csv 与 float32/zstd 压缩后的 train.parquet (276 MB)
├── outputs/                           # 实验评估摘要 (.json)；大体积 .npy 由 .gitignore 自动忽略
├── src/
│   ├── config.py                      # 全局路径、字段定义、LightGBM 探针超参
│   ├── data.py                        # 低内存数据加载（CSV -> zstd Parquet）
│   ├── cv.py                          # 严格按 date_id 扩展窗口时序 CV + 加权 Zero-Sum 后处理
│   ├── weights.py                     # 无泄露 OLS/Ridge 逆向反解合成指数 200 股权重 (R² = 1.000000)
│   ├── features.py                    # raw (13维) / v1 (31维) / top_v1 (104维金牌特征库)
│   └── nn_models.py                   # PyTorch 单向因果 GRU 与 Cross-Stock Transformer
└── scripts/
    ├── 01_eda.py                      # 数据体检与 NaN/分布统计
    ├── 02_train_lgb_baseline.py       # LightGBM 特征递进训练 (raw / v1 / top_v1)
    ├── 03_train_nn_champion.py        # PyTorch 时序 GRU 与横截面 Transformer 训练
    ├── 04_champion_ensemble.py        # 冠军 50/30/20 配方与最优权重异构融合评估
    ├── 05_feature_selection.py        # 5 步特征诊断与剪枝（共线去重 / OOF Permutation / 组消融）
    ├── 06_v2_ablation.py              # V2 专项消融（OLS 权重漂移 / Block A-D / Time-Decay）
    ├── 07_v3_ablation.py              # V3 专项消融（冠军 hyd 300s/480s 三阶段 Block E vs 全量 Rank Block F）
    └── kaggle_late_submission.py      # 单文件 Kaggle 线上流式提交脚本（V3.1 纯 GPU 黄金三强版）
```

## 本地严格 3 折扩展窗口时序 CV 实验阶梯（最近 120 天，零未来泄露）

| 阶段 | 模型与特征方案 | 特征数 | OOF MAE (Zero-Sum 后处理) | 核心发现 |
| :--- | :--- | :---: | :---: | :--- |
| 0 | 朴素全 0 预测基准（验证集窗口） | — | `5.85538` *(全量 `6.40777`)* | 目标近似零和对称 |
| 1 | `LightGBM` + `raw` 原始特征 | 13 | `5.77795` *(等权)* | 仅原始盘口信息有限 |
| 2 | `LightGBM` + `v1` 基础盘口/横截面 | 31 | `5.75055` *(等权)* | 价差、失衡、流动性显著提分 (`-0.02740`) |
| 3 | `LightGBM` + `top_v1` + OLS 权重 | 104 | `5.72928` *(加权)* | OLS 加权指数截面特征贡献最大 (`-0.04867`) |
| 4 | 5 步特征剪枝 (`V1` 高纯度去冗余版) | 77 | `5.72835` *(加权)* | 剔除双胞胎、高 Gain 卧底 `prev_day_stock_abs_tgt` 与冗余 Triplet |
| 5 | 本地三模异构融合 (`0.68 GBDT + 0.16 GRU + 0.16 TFM`) | 104 | `5.72536` *(加权)* | GBDT、时序 GRU、截面 Transformer 真实互补 |
| 6 | `V2` 单 `LightGBM` + 消融胜出块 (A+C+D) | 92 | `5.72415` *(加权)* | 单树模型反超原三模融合；淘汰拖后腿的 Block B (`+0.00073`) |
| **7** | **`V3` 单 `LightGBM` + 冠军 `hyd` 300s/480s 三阶段 (`Block E`)** | **117** | **`5.72147`** *(加权，无衰减)* | **不依赖 Time-Decay 直接在 V2 上再暴降 `-0.00358`（3/3 折全胜！）；淘汰稀释的 Block F** |

## Kaggle 线上提交迭代对比（`scripts/kaggle_late_submission.py`）

| 版本 / Git Tag | 特征 | 模型阵容与在线学习 | Commit 耗时 | 2024 实盘 Private MAE |
| :--- | :---: | :--- | :---: | :---: |
| **V4** | 77 维 | CPU LightGBM + CPU CatBoost（无 GPU、无 NN） | ~35 min | **`5.4618`** |
| **V6 (`v1-private-5.4615`)** | 77 维 | 50% CB GPU + 30% LGB + 20% Transformer + 20d 单 seed CB 重训 | ~34 min | **`5.4615`** (#47 / 4,436) |
| **V8 (`v2-five-model-online`)** | 92 维 | 34% CB + 22% XGB + 16% LGB + 14% TFM + 14% GRU + 10d 单 seed 重训 | ~120 min | **`5.4613`** |
| **V9 / V3 (`v3-private-5.4312`)** | **117 维** | **纯 GPU 四模（42% CB + 18% XGB + 22% TFM + 18% GRU）+ 45d 自动早停校准 + 12d 全族重训 + 温和衰减 `0.70`** | **25m 23s** | **`5.4312`** (**#9 / 4,436 金牌**) |
| **V3.1 (`v3.1-golden-trio`)** | **117 维** | **纯 GPU 黄金三强（52% 3-seed 多深度 CB `d=[8,8,7]` 校准上限 7500 + 24% 2-seed TFM + 24% 2-seed GRU）+ 12d 全族 7 模型重训** | **~32 min** | 冲刺验收中 |

## 一键复现与本地校验命令

```bash
# 1. 本地特征递进与 5 步剪枝诊断
python3 scripts/02_train_lgb_baseline.py --debug --feature-set top_v1
python3 scripts/05_feature_selection.py --mode diagnose
python3 scripts/05_feature_selection.py --mode benchmark

# 2. V2 & V3 特征块消融实验
python3 scripts/06_v2_ablation.py
python3 scripts/07_v3_ablation.py

# 3. V3 Kaggle 单文件脚本本地端到端流式回放 + 25 项批流一致性校验
python3 scripts/kaggle_late_submission.py --local-test
```
