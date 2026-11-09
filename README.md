# 铣刀磨损预测（PHM 2010 / 留一刀具评估）

基于 **PHM Society 2010 数据挑战** 公开的高速数控铣削数据，从每次走刀的**切削力 / 振动 / 声发射**信号预测球头铣刀的**后刀面磨损量 VB**，并采用严格的 **留一刀具（Leave-One-Cutter-Out, LOCO）** 协议评估泛化能力。

**English summary.** This portfolio project predicts flank wear of a 6 mm ball-nose carbide end mill from 7-channel milling signals (3-axis force, 3-axis vibration, AE-RMS, 50 kHz) in the PHM 2010 Data Challenge. Every model is trained on two cutters and tested on the third (leave-one-cutter-out), with early stopping / model selection done only inside the training cutters. v1 compares handcrafted-feature models (Ridge, Random Forest, LightGBM) with 1D-CNN / CNN-LSTM on compressed raw signals and a cut-index-only baseline; v2 adds physics and causal cumulative features, a self-referenced health indicator, a cross-cut causal GRU and inner-CV stacking.

> Kaggle notebook link will be added when the notebook is made public.

---

## 为什么用"留一刀具"？

同一把刀相邻走刀的信号和磨损几乎一样。如果把 945 次走刀随机打乱划分训练 / 测试，分数会**虚高**。  
留一刀具要求测试刀具**完全没见过**，更接近工程里"换一把新刀还能不能估准磨损"的问题。

**评估诚实性**：测试刀具的标签只在最后算分时使用；Early stopping、超参数、融合权重只用训练刀具内部的数据。  
**cut_index 基线**：只用"第几次走刀"做二次回归。磨损和使用时间高度相关，这是传感器模型必须打败的基线。

---

## 数据

| 项目 | 内容 |
|------|------|
| 来源 | [PHM Society 2010 Data Challenge](https://phmsociety.org/phm_competition/2010-phm-society-conference-data-challenge/)；Kaggle 镜像 [`rabahba/phm-data-challenge-2010`](https://www.kaggle.com/datasets/rabahba/phm-data-challenge-2010)（CC0） |
| 刀具 | c1 / c4 / c6（有磨损标签），每把 315 次走刀 |
| 信号 | Fx / Fy / Fz 切削力 (N)、Vx / Vy / Vz 振动 (g)、AE-RMS (V)，50 kHz |
| 工况 | 主轴 10400 rpm，进给 1555 mm/min，径向切深 0.125 mm，轴向切深 0.2 mm |
| 标签 | 每次走刀后 3 个刃的磨损（10⁻³ mm），本项目取 **3 刃最大值**（刀具寿命由最差的刃决定） |

---

## 方法概览

| 版本 | 内容 |
|------|------|
| **v1** | 每通道 32 个手工特征（时域 10 + Welch 频域 14，含刀齿通过频率 ≈520 Hz + db4 小波包 8）→ Ridge / 随机森林 / LightGBM；每次走刀压缩为 14×1024 序列 → 1D-CNN / CNN-LSTM；等权集成 + 因果平滑 |
| **v2** | 物理特征（合成切削力 RMS 等）、因果累积特征（EMA、累积切削能量）、健康指标自参考归一化、磨损加权、LightGBM 单调约束、跨走刀因果 GRU、内层留一 + NNLS 堆叠 |

**因果平滑**：磨损物理上不会减小。对预测按走刀顺序做指数滑动平均，再取历史最大值。只用当前及以前的预测，在线监测时也能做到。

---

## 结果

以下数字均来自本仓库 `results/` 中的 JSON（Kaggle GPU 实测）。单位 10⁻³ mm。

### v1：基线（Kaggle T4，约 10.7 min，CNN 150 epoch × 3 seeds）

| 模型 | 测试 c1 | 测试 c4 | 测试 c6 | 平均 RMSE | 平均 MAE | 平均 R² |
|------|--------|--------|--------|----------|---------|--------|
| cut_index（只用走刀序号） | 17.82 | 24.00 | 34.17 | 25.33 | 21.38 | 0.555 |
| Ridge | 37.79 | 19.18 | 80.04 | 45.67 | 42.91 | −0.678 |
| 随机森林 | 12.49 | 22.54 | 32.02 | 22.35 | 17.77 | 0.662 |
| LightGBM | 15.25 | 22.62 | 33.80 | 23.89 | 19.60 | 0.610 |
| 1D-CNN | **9.14** | **18.30** | 32.26 | 19.90 | 16.13 | 0.730 |
| CNN-LSTM | 12.46 | 20.07 | 29.20 | 20.58 | 17.81 | 0.712 |
| 集成 (LGBM+CNN+CNN-LSTM) | 10.34 | 20.04 | 23.94 | 18.11 | 15.33 | 0.776 |
| **集成 + 因果平滑** | 9.65 | 19.67 | **23.71** | **17.68** | **15.11** | **0.787** |

主要问题：c4、c6 的**后期急剧磨损段**（约第 200–315 次走刀）被明显低估。树模型无法外推到训练刀具没出现过的磨损范围（测试 c6 时，训练刀具最大磨损只有约 211，c6 最后约 235）。

![v1 predicted vs true](results/v1/fig_pred_vs_true.png)

![v1 RMSE](results/v1/fig_rmse_bar.png)

![v1 feature importance](results/v1/fig_feature_importance.png)

### v2：优化（TODO：待 Kaggle 实测）

> **TODO**：v2 尚未在 Kaggle 上运行，下表不填任何数字。运行 `notebooks/02_optimized.ipynb` 后，用 `results/v2/results_v2.json` 的实测值替换。

| 模型 | 测试 c1 | 测试 c4 | 测试 c6 | 平均 RMSE | 后期段 (cut≥200) 平均 RMSE | 是否用测试刀具无标签信号做归一化 |
|------|--------|--------|--------|----------|------------------------|-------------|
| cut_index | TODO | TODO | TODO | TODO | TODO | 否 |
| v1 最佳（集成 + 因果平滑） | 9.65 | 19.67 | 23.71 | 17.68 | TODO | 否 |
| `v2_strict` | TODO | TODO | TODO | TODO | TODO | 否（只用当前及以前走刀的因果特征） |
| `v2_hi` | TODO | TODO | TODO | TODO | TODO | 是（减去本刀前 15 次走刀均值，无标签、因果） |

---

## 局限

- 只有 3 把有标签的刀，且切削参数完全相同，折与折之间方差很大，也无法说明对其他材料 / 转速 / 刀具的泛化能力。
- 不同刀具的磨损曲线（尤其是后期急剧磨损段）差别很大，超出训练范围的外推是主要误差来源。
- 深度模型的输入把 50 kHz 信号压缩成了 1024 步的分段均值 / 标准差，高频细节只通过手工频谱 / 小波特征保留。

---

## 如何运行

### Kaggle（推荐 GPU T4×2）

1. Import `notebooks/02_optimized.ipynb`（或 v1：`01_baseline.ipynb`）
2. 右侧 **Add Input → Datasets** 添加 `rabahba/phm-data-challenge-2010`
3. 加速器选 GPU，Run All（代码会在 `/kaggle/input/` 下自动查找数据）

冒烟测试可设环境变量：`EPOCHS=2 SEEDS=1 GRU_EPOCHS=15 GRU_SEEDS=2`。

### 本地

```bash
git clone <this-repo>
cd tool-wear-prediction-phm2010
pip install -r requirements.txt
PHM_ROOT=/path/to/phm2010 python src/phm2010_v2_optimized.py
```

---

## 仓库结构

```
tool-wear-prediction-phm2010/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_baseline.ipynb        # v1
│   └── 02_optimized.ipynb       # v2
├── src/
│   ├── phm2010_v1_baseline.py   # 与 01 等价的脚本
│   └── phm2010_v2_optimized.py  # 与 02 等价的脚本
└── results/
    ├── v1/                      # v1 Kaggle 实测输出（JSON / CSV / 图）
    └── v2/                      # TODO：v2 实测输出
```

---

## 引用与许可

- **数据**：PHM Society 2010 Conference Data Challenge — https://phmsociety.org/phm_competition/2010-phm-society-conference-data-challenge/ ；Kaggle 镜像 `rabahba/phm-data-challenge-2010`（CC0）
- **代码**：MIT License © 2026 xqj0423
- 本仓库仅供学习与作品集展示。
