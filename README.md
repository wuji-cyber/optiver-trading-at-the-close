# Optiver - Trading at the Close 冠军配方复现与迭代工程

面向 **8GB 内存 Mac + Kaggle T4 GPU** 优化的纳斯达克尾盘集合竞价高频量化研究仓库，完整跑通从**数据压缩、OLS 逆向工程、特征消融剪枝、五模异构融合到 Kaggle 实盘流式 API 在线学习提交**的全链路闭环。

> **Kaggle 实盘私榜验证成绩（4,436 支队伍）**
> - **V1 精简提交版（77 维 + CatBoost GPU + LightGBM + Cross-Stock Transformer + 20 日单模重训）**：Kaggle 实盘 **Private MAE = `5.4615`**（对应最终总榜 **#47 / 4,436，Top 1.06%，高银牌区间**）。
> - **V2 终极冲刺版（92 维消融精选特征 + 指数 Time-Decay + 动态 120 日 OLS 刷新 + 五模 GPU 真异构 + 10 日全族在线更新）**：本地 3 折严格时序 CV 单模型再降 **`-0.00650`**（`5.72835 -> 5.72185`），端到端 4 天流式回放再降 **`-0.00661`**（`5.18768 -> 5.18107`），已就绪提交冲刺更高私榜成绩。

## 目录结构

```text
optiver-close/
├── data/                              # train.csv 与 float32/zstd 压缩后的 train.parquet (276 MB)
├── outputs/                           # OOF 预测 (.npy)、特征诊断/消融报告 (.json)
├── src/
│   ├── config.py                      # 全局路径、字段定义、LightGBM 默认超参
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
    ├── 06_v2_ablation.py              # V2 升级前专项消融（OLS 权重漂移 / 4 候选特征块 / Time-Decay）
    └── kaggle_late_submission.py      # 单文件 Kaggle 线上流式提交脚本（V2 五模 + 全族在线学习）
```

## 完整实验阶梯（严格扩展窗口 3 折时序 CV，最近 120 天，零未来泄露）

| 阶段 | 模型与特征方案 | 特征数 | OOF MAE (Zero-Sum 后处理) | 较原始基线提升 | 核心发现 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 0 | 朴素全 0 预测基准（验证集窗口） | — | `5.85538` *(全量 `6.40777`)* | — | 目标围绕 0 近似对称 |
| 1 | `LightGBM` + `raw` 原始特征 | 13 | `5.77795` *(等权)* | — | 仅原始盘口信息有限 |
| 2 | `LightGBM` + `v1` 基础盘口/横截面 | 31 | `5.75055` *(等权)* | `-0.02740` | 价差、失衡、流动性显著提分 |
| 3 | `LightGBM` + `top_v1` + OLS 权重 | 104 | `5.72928` *(加权)* | `-0.04867` | OLS 加权指数截面特征贡献最大 |
| 4 | 特征诊断与剪枝 (`V1` 高纯度去冗余版) | 77 | `5.72835` *(加权)* | `-0.04960` | 剔除 43 对双胞胎、高 Gain 卧底 `prev_day_stock_abs_tgt` 与冗余 Triplet |
| 5 | 三模本地异构融合 (`0.68 GBDT + 0.16 GRU + 0.16 TFM`) | 104 | `5.72536` *(加权)* | `-0.05259` | GBDT、时序 GRU、截面 Transformer 真实互补 |
| **6a** | **`V2` 单 `LightGBM` + 消融胜出块 (A+C+D)** | **92** | **`5.72415`** *(加权)* | **`-0.05380`** | **单树模型反超原三模融合；淘汰拖后腿的 Block B (`+0.00073`)** |
| **6b** | **`V2` 单 `LightGBM` (92 维) + `Time-Decay (min_w=0.5)`** | **92** | **`5.72185`** *(加权)* | **`-0.05610`** | **3/3 折全面大涨（较 V1 77 维单模直降 `-0.00650`）** |

## Kaggle 线上提交迭代对比（`scripts/kaggle_late_submission.py`）

| 版本 | 特征 | 模型阵容 | 在线学习与后处理 | 4 天流式模拟 MAE *(全 0=`5.26870`)* | Kaggle 2024 实盘 Private LB |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **V1 (Version 6)** | 77 维 | 50% CatBoost GPU + 30% LGB + 20% Transformer | 静态 OLS 权重；每 20 天仅重训 1-seed CatBoost | `5.18768` (`Δ=-0.08102`) | **`5.4615`** (**#47 / 4,436，Top 1.06% 高银**) |
| **V2 (最新代码)** | **92 维** | **34% CatBoost GPU + 22% XGBoost GPU + 16% LGB + 14% Transformer + 14% Causal GRU** | **Time-Decay + 每 10 天动态 120 日滑窗 OLS 刷新 + CB/XGB 全量重训 + 双 NN 回放微调** | **`5.18107`** (**`Δ=-0.08764`**) | 待提交验收 |

## 一键复现与本地校验命令

```bash
# 1. 数据体检与特征递进
python3 scripts/01_eda.py
python3 scripts/02_train_lgb_baseline.py --debug --feature-set top_v1

# 2. 深度神经网络（时序 GRU + 横截面 Transformer）与异构融合
python3 scripts/03_train_nn_champion.py --arch gru --debug --epochs 8
python3 scripts/03_train_nn_champion.py --arch transformer --debug --epochs 6
python3 scripts/04_champion_ensemble.py --debug

# 3. 5 步特征诊断剪枝 & V2 特征/时间衰减专项消融
python3 scripts/05_feature_selection.py --mode diagnose
python3 scripts/05_feature_selection.py --mode benchmark
python3 scripts/06_v2_ablation.py

# 4. V2 Kaggle 单文件脚本本地端到端流式回放 + 24 项批流一致性校验
python3 scripts/kaggle_late_submission.py --local-test
```
