# Optiver - Trading at the Close 冠军配方复现工程

面向 **8GB 内存 Mac** 优化的 Kaggle 量化竞赛实战复现仓库，完整实现了第 1 名（`hyd`）及金牌区核心方案：
**OLS 合成指数权重逆向破解 + 104 维金牌量化特征库 + 异构三模型融合（GBDT + 单向因果时序 GRU + 横截面股票注意力 Transformer）+ 加权 Zero-Sum 后处理**。

## 目录结构

```text
optiver-close/
├── data/                              # train.csv 与 float32 压缩后的 train.parquet
├── outputs/                           # 各阶段 OOF 预测 (.npy) 与实验评估报告 (.json)
├── src/
│   ├── config.py                      # 全局路径、字段定义、LightGBM 默认超参
│   ├── data.py                        # 低内存数据加载（CSV -> zstd Parquet）
│   ├── cv.py                          # 严格按 date_id 扩展窗口时序 CV + 加权 Zero-Sum 后处理
│   ├── weights.py                     # 无泄露 OLS 逆向反解合成指数 200 只股票权重 (R² = 1.000000)
│   ├── features.py                    # raw (13维) / v1 (31维) / top_v1 (104维金牌特征库)
│   └── nn_models.py                   # PyTorch 单向因果 GRU 与 Cross-Stock Transformer
└── scripts/
    ├── 01_eda.py                      # 数据快速体检与缺失值/分布统计
    ├── 02_train_lgb_baseline.py       # LightGBM 训练脚本 (支持 raw / v1 / top_v1)
    ├── 03_train_nn_champion.py        # PyTorch 时序 GRU 与横截面 Transformer 训练脚本
    └── 04_champion_ensemble.py        # 冠军 50/30/20 配方与最优权重异构融合评估
```

## 本地复现实验阶梯（`--debug`：最近 120 天，严格 3 折时序 CV，零未来泄露）

| 阶段 | 模型与特征方案 | 特征数 | OOF MAE (Raw) | OOF MAE (Zero-Sum 后处理) | 累计提升 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 0 | 朴素全 0 预测基准 | — | `6.40777` | `6.40777` | — |
| 1 | `LightGBM` + `raw` 原始特征 | 13 | `5.78195` | `5.77795` *(等权)* | — |
| 2 | `LightGBM` + `v1` 基础盘口/横截面 | 31 | `5.75357` | `5.75055` *(等权)* | `-0.02740` |
| 3 | `LightGBM` + `top_v1` 金牌特征 + OLS 权重 | 104 | `5.73408` | **`5.72928`** *(加权)* | `-0.04867` |
| 4a | `PyTorch Causal GRU` + `top_v1` | 104 | `5.76364` | `5.75563` *(加权)* | — |
| 4b | `PyTorch Cross-Stock Transformer` + `top_v1` | 104 | `5.75691` | `5.75663` *(加权)* | — |
| **5a** | **冠军原版固定融合 (`0.50 GBDT + 0.30 GRU + 0.20 TFM`)** | **104** | — | **`5.72675`** *(加权)* | **`-0.05120`** |
| **5b** | **最优权重异构融合 (`0.68 GBDT + 0.16 GRU + 0.16 TFM`)** | **104** | — | **`5.72536`** *(加权)* | **`-0.05259`** |

## 一键复现命令

```bash
# 1. 数据体检
python3 scripts/01_eda.py

# 2. LightGBM 特征递进对比
python3 scripts/02_train_lgb_baseline.py --debug --feature-set raw
python3 scripts/02_train_lgb_baseline.py --debug --feature-set v1
python3 scripts/02_train_lgb_baseline.py --debug --feature-set top_v1

# 3. 冠军配方深度神经网络 (时序维度 GRU + 横截面维度 Transformer)
python3 scripts/03_train_nn_champion.py --arch gru --debug --epochs 8
python3 scripts/03_train_nn_champion.py --arch transformer --debug --epochs 6

# 4. 异构模型融合评估
python3 scripts/04_champion_ensemble.py --debug
```
