# Optiver - Trading at the Close

这是我在 Kaggle **Optiver - Trading at the Close** 赛题上的个人实验与代码仓库。数据是纳斯达克 200 只成分股收盘前 10 分钟（10s 切片）的盘口快照，训练集约 524 万行。平时在 8GB 内存的 Mac 上写特征、做本地消融，全量训练和流式提交跑在 Kaggle T4 x2 GPU 上。

目前最好的一版提交在 2024 隐藏测试集（Late Submission）上跑到了 **Private MAE = 5.4312**（对应原榜第 9 / 4,436 名，Commit 耗时 25m 23s，代码见 tag `v3-private-5.4312`）。后来又试了一版 V3.1，因为删了 XGBoost 且直接套用了别人的树/NN 比例，分数反而退到了 `5.4332`，一并留在下面当负向记录。

<p align="center">
  <img src="assets/experiment_progression.png" alt="CV and Private LB Progression" width="95%"/>
</p>

---

## 整体流程

整个过程分成两段来做：

1. **特征筛选阶段（本地 Mac）**：固定一台轻量 LightGBM（`num_leaves=63, lr=0.05, min_child_samples=100`）当探针，在最近 120 天按 `date_id` 切 3 折扩展窗口 CV。所有删列、加特征块都在这同一套设置下跑，避免每次改模型把变量搅混。
2. **正式训练与线上更新（Kaggle GPU）**：特征定在 117 维后，换成纯 GPU 的四模型组合（CatBoost + XGBoost + Cross-Stock Transformer + 单向因果 GRU）。训练前切出最后 45 天挂早停确定树棵数，再按比例放回全量重训；线上流式推理时每累计 12 个交易日的 `revealed_targets` 就重训一次树模型并微调两个神经网络，输出后用滑窗 OLS 反解的成分股权重做加权零和校准。

---

## 本地 3 折时序 CV 特征演进

以下均由同一台轻量 LightGBM 探针在 3 折扩展窗口上测得（无时间衰减）：

| 阶段 | 说明 | 特征数 | 3 折 OOF MAE | 备注 |
| :---: | :--- | :---: | :---: | :--- |
| 0 | 全 0 基准 | — | `5.85538` | 验证集窗口基准 |
| 1 | 原始盘口 `raw` | 13 | `5.77795` | 仅原始字段 |
| 2 | 基础盘口微结构 `v1` | 31 | `5.75055` | 价差、盘口失衡、深度等 (`-0.02740`) |
| 3 | `top_v1` + 合成指数截面 | 104 | `5.72928` | 非负 Ridge 反解指数权重（120d 滑窗 `R²=1.0000`，跨年漂移约 `3.92%`） |
| 4 | 去共线 + 折外洗牌剪枝 | 77 | `5.72835` | 删掉高度共线列、冗余三元组，以及过拟合特征 `prev_day_stock_abs_tgt` |
| 5 | 本地三模对比（LGB + GRU + TFM） | 104 | `5.72536` | 验证树模型与两个神经网络有互补性 |
| 6 | V2 特征块消融（留 A+C+D，去 B） | 92 | `5.72415` | Block B 退化 `+0.00073` 直接舍弃 |
| 7 | V3 特征块消融（加 Block E，去 F） | 117 | `5.72147` | 300s/480s 分段相对锚点特征再降 `-0.00358`（3 折全胜）；Block F 退化 `+0.00101` 舍弃 |

挑特征时有两个比较直观的体会：
- **训练 Gain 高不代表样本外有用**：在 104 维里做折外随机洗牌（OOF Permutation）时，昨日单日波动均值 `prev_day_stock_abs_tgt` 树分裂重要性排得很靠前，但打乱它之后验证集误差反而变小，删掉重训确实更稳。
- **别人的特征不能全盘照抄**：参考第一名 `hyd` 方案拆出两组特征做对照，纳斯达克 300s/480s 三阶段特征（Block E，正数列用比值、带符号列用差值防除零）3 折全赢，但全量截面排名和均值比（Block F）叠加上去反而变差，最后只留了 Block E。

---

## Kaggle 线上版本迭代与踩坑复盘

| Kaggle 版本 / Git Tag | 特征 | 模型与在线更新配置 | Commit 耗时 | Private MAE | 说明 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| V4 | 77 维 | CPU LightGBM + CPU CatBoost | ~35m | `5.4618` | 早期纯 CPU 基线 |
| V6 (`v1-private-5.4615`) | 77 维 | 50% CB GPU + 30% LGB + 20% TFM，20d 单 seed CB 重训 | ~34m | `5.4615` | 对应原榜 #47 / 4,436 |
| V8 (`v2-five-model-online`) | 92 维 | 34% CB + 22% XGB + 16% LGB + 14% TFM + 14% GRU，10d 单 seed 重训 | 1h 59m 38s | `5.4613` | 几乎没涨，CPU LGB 占了 100 分钟 |
| **V9 (`v3-private-5.4312`)** | **117 维** | **42% CB + 18% XGB + 22% TFM + 18% GRU（全 GPU）+ 45d 早停校准 + 12d 全模型重训** | **25m 23s** | **`5.4312`** | **最好版本（原榜 #9 / 4,436）** |
| V10 (`v3.1-golden-trio`) | 117 维 | 去掉 XGB，改为 52% CB (3-seed) + 24% TFM (2-seed) + 24% GRU (2-seed) | 36m 23s | `5.4332` | 负向实验（回退 `+0.0020`） |

### 1. V2 为什么卡在 5.4613，V3 为什么降到了 5.4312？

V2 当时只比 V1 降了 `0.0002`，排查下来主要是三个工程和训练上的毛病：
- CPU LightGBM 光初始训练就跑了 100 分钟，线上测试阶段根本没法重训只能一直冻着，神经网络也没微调，CatBoost 在线重训还从双种子退回了单种子；
- CatBoost（2800 棵）和 XGBoost（1400 棵）的迭代数都是拍脑袋写死的；
- 时间衰减权重 `min_weight=0.40` 压得太狠。

V3 砍掉 CPU LightGBM 改成全 GPU 后，用最后 45 天做了一次早停校准，日志直接暴露了问题（见下图）：**CatBoost 对称树跑到 5000 棵验证误差还在往下掉（V2 的 2800 棵明显欠拟合），而 XGBoost 的精确 L1 目标在第 8 棵树就见顶了**。校准器把 CatBoost 拉到 4500 棵、把 XGBoost 压到 400 棵，同时改成每 12 天全模型同步更新（双神经网络用“近 35 天 + 随机 35 个历史天”做 3 轮微调防止遗忘），时间衰减放缓到 `0.70`。结果 Commit 时间从 2 小时压到 25 分钟，私榜也从 `5.4613` 降到 `5.4312`。

<p align="center">
  <img src="assets/v3_holdout_calibration.png" alt="45-Day Holdout Calibration" width="84%"/>
</p>

### 2. V3.1 的负向实验：为什么不能硬套别人的融合比例

看到 V3 日志里 XGBoost 单模表现明显弱于 CatBoost，再加上第一名方案用的是纯 `50% CatBoost + 30% GRU + 20% Transformer`，我在 V3.1 里一次性改了四处：删掉 XGBoost、放宽 CatBoost 上限、把双 NN 改成 2-seed 并把权重从 40% 提到 48%。结果私榜回退到 `5.4332`（`+0.0020`）。

复盘来看踩了两个坑：一是违背了单变量对照原则，改动全混在一起；二是不同特征集下各模型的相对强弱不同，直接照搬别人 50:50 的树/NN 比例把本身偏弱的轻量 NN 权重拉高了，而且彻底删掉非对称树（XGBoost）后，只剩对称树（CatBoost）反而损失了一部分模型多样性。

### Kaggle 几次关键提交的分数、耗时与原榜位置截图

<p align="center">
  <img src="assets/kaggle_all_versions_proof.png" alt="Kaggle Submissions Proof" width="95%"/>
</p>

<p align="center">
  <img src="assets/kaggle_lb_and_runtime.png" alt="Kaggle Private Leaderboard Top 10 and Version Runtimes" width="95%"/>
</p>

---

## 目录结构

```text
optiver-close/
├── assets/                          # README 图表与 Kaggle 提交截图
├── outputs/                         # 本地消融实验结果 (.json)
├── src/
│   ├── config.py                    # 字段定义与 LightGBM 探针参数
│   ├── data.py                      # CSV 转 float32/zstd Parquet 加载
│   ├── cv.py                        # 扩展窗口时序 CV 与加权零和后处理
│   ├── weights.py                   # 非负 Ridge 反解合成指数 200 股权重
│   ├── features.py                  # raw(13) / v1(31) / top_v1(104) 特征构造
│   └── nn_models.py                 # PyTorch 单向因果 GRU 与 Cross-Stock Transformer
└── scripts/
    ├── 01_eda.py                    # 数据分布与缺失检查
    ├── 02_train_lgb_baseline.py     # 本地探针基准训练
    ├── 03_train_nn_champion.py      # 本地 GRU / Transformer 训练
    ├── 04_champion_ensemble.py      # 本地三模融合评估
    ├── 05_feature_selection.py      # 共线去重、折外洗牌与分组消融
    ├── 06_v2_ablation.py            # V2 特征块与时间衰减消融
    ├── 07_v3_ablation.py            # V3 Block E / F 对照消融
    └── kaggle_late_submission.py    # 单文件 Kaggle 流式提交脚本
```

## 复现命令

```bash
# 切到最好的一版提交代码 (Private MAE = 5.4312)
git checkout v3-private-5.4312

# 本地跑 25 项流式特征批流一致性校验与 4 天模拟回放
python3 scripts/kaggle_late_submission.py --local-test

# 复现本地特征诊断与消融实验
python3 scripts/05_feature_selection.py --mode diagnose
python3 scripts/06_v2_ablation.py
python3 scripts/07_v3_ablation.py
```
