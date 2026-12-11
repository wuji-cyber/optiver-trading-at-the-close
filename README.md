# Optiver - Trading at the Close | 高频尾盘集合竞价预测与全族在线学习工程

![Private LB](https://img.shields.io/badge/Kaggle_Private_LB-5.4312-D97706?style=flat-square)
![Rank](https://img.shields.io/badge/Rank-%239_%2F_4%2C436_(Top_0.20%25_Gold)-059669?style=flat-square)
![Runtime](https://img.shields.io/badge/Pure--GPU_Commit-25m_23s_(4.7x_Speedup)-2563EB?style=flat-square)
![Stack](https://img.shields.io/badge/Stack-Polars_%7C_CatBoost_%7C_XGBoost_%7C_PyTorch-334155?style=flat-square)

面向 **8GB 本地开发 + Kaggle 双卡 T4 GPU** 的纳斯达克尾盘集合竞价（10 分钟 / 10s 切片 / 200 只成分股 / 524 万行）高频量化研究项目，完整实现从 **Polars 低内存工程、非负 Ridge 隐含指数权重反解、五步系统化特征消融、纯 GPU 四模异构融合、45 天时序留出集自动早停校准，到全族 12 日防遗忘在线学习**的端到端闭环。

> **核心实证战绩（Kaggle 2024 隐藏实盘评测集 Private LB，共 4,436 支队伍）**
> - **最优金牌版本 (`tag: v3-private-5.4312`)**：Private MAE = **`5.4312`**（对应总榜 **#9 / 4,436，Top 0.20% 金牌区**），Commit 仅耗时 **`25m 23s`**（较 V2 提速 **`4.7x`**，单代私榜暴降 **`-0.0301`**）。
> - **透明负向消融记录 (`tag: v3.1-golden-trio`)**：尝试剔除 XGBoost 并直接套用外部 50:50 树/NN 比例，私榜回退 `+0.0020` 至 **`5.4332`**，实证了非对称树多样性与本土权重校准的不可替代性。

<p align="center">
  <img src="assets/experiment_progression.png" alt="Local CV and Kaggle Private LB Progression" width="96%"/>
</p>

---

## 系统全流程架构（前半场探针锁特征 → 后半场全 GPU 在线冲榜）

```mermaid
flowchart LR
    A["524万行 10s 盘口<br/>Polars Float32"] --> B["前半场: 轻量 LGB 探针<br/>3折扩展窗口 CV"]
    B --> C["五步消融与块验票<br/>13→104→77→92→117维"]
    C --> D["后半场: 纯 GPU 四模<br/>42% CB + 18% XGB<br/>22% TFM + 18% GRU"]
    D --> E["45天留出集自动早停<br/>实测 best_iter × 1.12 Refit"]
    E --> F["流式 O(1) 缓存与 GRU 步进<br/>12日全族重训 + Replay Buffer"]
    F --> G["动态 OLS 加权 Zero-Sum<br/>Private LB 5.4312 (#9)"]
```

---

## 一、本地严格 3 折扩展窗口时序 CV 特征演进（零未来泄漏）

所有特征筛选与块消融均在最近 120 天严格按 `date_id` 划分的 3 折扩展窗口 CV 上，**锁死同一台轻量 LightGBM 探针**（`num_leaves=63, lr=0.05, min_child_samples=100`）控制变量完成：

| 阶段 | 特征与模型配置 | 特征维数 | 3 折 OOF MAE ↓ | 关键实证结论 |
| :---: | :--- | :---: | :---: | :--- |
| 0 | 全 0 基准预测（验证窗口） | — | `5.85538` | 目标近似截面零和对称 |
| 1 | `LightGBM` 探针 + 原始盘口 `raw` | 13 | `5.77795` | 仅原始报价信息量有限 |
| 2 | `LightGBM` 探针 + 基础微结构 `v1` | 31 | `5.75055` | 价差、盘口失衡、流动性显著提分 (`-0.02740`) |
| 3 | `LightGBM` 探针 + `top_v1` + 隐含指数截面 | 104 | `5.72928` | 非负 Ridge 反解指数权重（120d 滑窗 `R²=1.0000`，跨年漂移 `3.92%`）贡献核心超额特征 |
| 4 | 五步特征剪枝（去共线 + OOF 洗牌 + 组消融） | 77 | `5.72835` | 精准揪出高 Gain 过拟合特征 `prev_day_stock_abs_tgt`（OOF 反向帮倒忙）并删去冗余三元组 |
| 5 | 本地异构三模验证（GBDT + 因果 GRU + TFM） | 104 | `5.72536` | 验证树模型、时序 GRU、截面 Transformer 三轴互补 |
| 6 | V2 特征块消融（保留胜出块 A+C+D，淘汰 B） | 92 | `5.72415` | 淘汰恶化的 Block B (`+0.00073`)，单探针即反超原三模融合 |
| **7** | **V3 特征块消融（加入 300s/480s 三阶段 Block E，淘汰 F）** | **117** | **`5.72147`** | **无 Time-Decay 再降 `-0.00358`（3/3 折全胜！）；果断淘汰稀释的 Block F (`+0.00101`)** |

---

## 二、45 天时序留出集自动早停校准（根治“手工拍脑袋树棵数”）

在 V3 中引入 `calibrate_tree_iterations`：训练前先切出最后 45 天作为严格时序留出集考官，用 Early Stopping 实测 CatBoost GPU 与 XGBoost GPU 的真实最优棵数，再按样本增幅 `×1.12` 全量 Refit。实盘 Commit 日志直接揭示了两大关键现象：

1. **CatBoost 对称树极强抗过拟合**：45 天留出集 MAE 从 `5.95856` 一路平滑下降至 `4999` 棵的 `5.83351` 仍未过拟合，暴露出 V2 手工写死 `2800` 棵严重欠拟合；
2. **捕获 XGBoost L1 过拟合暗坑**：`reg:absoluteerror` 在第 8 棵树即见顶（`5.87763`），校准器将其从 V2 的 `1400` 棵大幅压降至 `400` 棵，成功止血并保留非对称树结构多样性。

<p align="center">
  <img src="assets/v3_holdout_calibration.png" alt="45-Day Holdout Calibration Curve" width="84%"/>
</p>

---

## 三、Kaggle 2024 隐藏实盘私榜演进与 V3.1 负向消融复盘

| 版本 / Git Tag | 特征 | 模型阵容与在线学习机制 | Commit 耗时 | 2024 实盘 Private MAE ↓ | 说明 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **V4** | 77 维 | CPU LightGBM + CPU CatBoost（无 GPU、无 NN） | ~35 min | `5.4618` | 早期纯 CPU 基线 |
| **V6 (`v1-private-5.4615`)** | 77 维 | 50% CB GPU + 30% LGB + 20% TFM + 20d 单 seed CB 重训 | ~34 min | `5.4615` | 总榜 **#47 / 4,436（高银）** |
| **V8 (`v2-five-model-online`)** | 92 维 | 34% CB + 22% XGB + 16% LGB + 14% TFM + 14% GRU + 10d 单 seed 重训 | 1h 59m 38s | `5.4613` | 撞墙瓶颈：慢 CPU 树占 100m 且在线冻结、树棵数未校准 |
| **V9 (`v3-private-5.4312`)** ⭐ | **117 维** | **纯 GPU 四模（42% CB + 18% XGB + 22% TFM + 18% GRU）+ 45d 早停校准 + 12d 全族双 seed 重训 + 双 NN Replay Buffer 3-Epoch 微调** | **25m 23s** | **`5.4312`** | **最优金牌版！单代暴降 `-0.0301`，总榜 #9 / 4,436 (Top 0.20%)，提速 4.7x** |
| **V10 / V3.1 (`v3.1-golden-trio`)** | 117 维 | 负向消融：移除 XGBoost、套用外部 50:50 树/NN 比例（52% 3-seed CB + 24% 2-seed TFM + 24% 2-seed GRU） | 36m 23s | `5.4332` | **负向消融 (`+0.0020`)**：实证非对称树多样性与本土留出集权重校准不可照抄 |

### Kaggle 官方多版本评测证据链（V6 → V8 `1h59m` → V9 `25m23s ★ 5.4312` → V10 `5.4332`）

<p align="center">
  <img src="assets/kaggle_all_versions_proof.png" alt="Kaggle Official Multi-Version Live Evaluation Proof" width="96%"/>
</p>

---

## 四、仓库目录结构

```text
optiver-close/
├── assets/
│   ├── experiment_progression.png     # 本地 3 折 CV 特征演进 + Kaggle 实盘私榜进化双子图
│   ├── v3_holdout_calibration.png     # 45 天时序留出集 Early Stopping 校准诊断曲线
│   ├── kaggle_all_versions_proof.png  # Kaggle V6 / V8(1h59m) / V9(25m23s, 5.4312) / V10 四版本官方实证拼图
│   └── kaggle_private_5.4312.png      # V9 单页高清评测截图原档
├── outputs/                           # 各轮消融实验评估摘要 (.json)
├── src/
│   ├── config.py                      # 全局配置、字段定义与 LightGBM 探针参数
│   ├── data.py                        # CSV -> float32/zstd Parquet 低内存压缩加载
│   ├── cv.py                          # 严格按 date_id 扩展窗口时序 CV + 加权 Zero-Sum 后处理
│   ├── weights.py                     # 非负 Ridge/OLS 隐含指数 200 股动态权重反解
│   ├── features.py                    # raw (13) / v1 (31) / top_v1 (104) 特征构造库
│   └── nn_models.py                   # PyTorch 单向因果 Temporal GRU & Cross-Stock Transformer
└── scripts/
    ├── 01_eda.py                      # 数据体检与分布统计
    ├── 02_train_lgb_baseline.py       # 特征递进探针基准训练
    ├── 03_train_nn_champion.py        # 双轴深度学习模型独立训练
    ├── 04_champion_ensemble.py        # 异构融合权重评估
    ├── 05_feature_selection.py        # 五步特征诊断与剪枝（共线 / OOF 洗牌 / 真删重训）
    ├── 06_v2_ablation.py              # V2 专项消融（权重漂移 / Block A-D / Time-Decay）
    ├── 07_v3_ablation.py              # V3 专项消融（300s/480s 三阶段 Block E vs Block F）
    └── kaggle_late_submission.py      # 单文件 Kaggle 流式评测与全族在线学习脚本
```

---

## 五、快速复现与版本切换

```bash
# 1. 检出最优金牌版本 (#9 / 4,436, Private MAE = 5.4312)
git checkout v3-private-5.4312

# 2. 本地验证全部 25 项批流特征一致性 (<1e-3) 与 4 天端到端模拟回放
python3 scripts/kaggle_late_submission.py --local-test

# 3. 复现本地五步特征诊断与 V2 / V3 特征块消融实验
python3 scripts/05_feature_selection.py --mode diagnose
python3 scripts/06_v2_ablation.py
python3 scripts/07_v3_ablation.py
```
