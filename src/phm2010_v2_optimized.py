# %% [markdown]
# # 铣刀磨损预测 v2：健康指标 + 因果累积特征 + 跨走刀 GRU + 内层交叉验证堆叠
#
# v1（留一刀具，真实 PHM 2010 数据）最好的是 `ensemble_causal`：平均 RMSE **17.68**（c1 9.65 / c4 19.67 / c6 23.71，单位 10⁻³ mm）。
# 主要问题：**c4、c6 后期急剧磨损段（约第 200–315 次走刀）明显低估**，例如 c6 真值约 235，预测只有约 190。
# 原因之一是树模型不能外推：测试 c6 时，训练刀具 c1/c4 的最大磨损只有 211。
#
# ### v2 做了什么
# | 改进 | 说明 | 是否用到测试刀具的（无标签）信号 |
# |------|------|------------------|
# | 物理特征 | 合成切削力 RMS √(Fx²+Fy²+Fz²)、合成振动 RMS、AE 均值、力峰峰值、刀齿通过频率处的力功率 | 只用当前走刀 |
# | **因果累积特征** | 每把刀按走刀顺序做指数滑动平均 (EMA)，再加"累积切削能量"（∑F²、∑V²、∑AE²）。磨损是累积过程，这类特征天然单调 | 只用**当前及以前**的走刀 |
# | **健康指标 (HI) 归一化** | 每个特征减去**本刀具前 N=15 次走刀**的均值（前 15 次以内用已有走刀的均值），去掉刀与刀之间的固有偏差 | 是：用测试刀具自身的过去信号，不用标签，实际在线监测时也能做到。单独报告 |
# | 样本加权 | 磨损越大权重越高，让模型更重视后期急剧磨损段 | — |
# | LightGBM 单调约束 | 累积能量特征对磨损的影响约束为单调不减 | — |
# | **跨走刀 GRU** | 把每次走刀的特征当作一个时间步，单向 GRU 沿走刀顺序预测磨损（因果）。数据增强：随机时间伸缩 0.75–1.33 倍，模拟不同磨损速度 | 只用当前及以前的走刀 |
# | **内层交叉验证堆叠** | 外层留一刀具；在**两把训练刀具内部**再做留一，得到无泄漏的预测，用非负最小二乘 (NNLS) 求融合权重 | 测试刀具标签完全不参与 |
#
# 最终给出两个版本：
# - **`v2_strict`**：不做 HI 归一化（只用当前和以前的原始特征）
# - **`v2_hi`**：允许 HI 自参考归一化
#
# 两者最后都做因果平滑：指数滑动平均，再取历史最大值。另外还报告 cut_index 基线和 v1 最好结果作对照，以及后期段 (cut ≥ 200) 的 RMSE。
#
# ### ⚠️ 运行前：先挂载数据集
# 和 v1 相同：右侧 **Add Input → Datasets** 搜索 **`rabahba/phm-data-challenge-2010`**（PHM data challenge 2010，CC0）并添加。加速器选 **GPU T4 x2**。

# %% [markdown]
# ## 1. 环境

# %%
import subprocess, sys, importlib
def _ensure(mod, pkg=None):
    try:
        importlib.import_module(mod)
        return True
    except ImportError:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg or mod])
            importlib.import_module(mod)
            return True
        except Exception as e:
            print(f"[warn] {pkg or mod} 不可用：{e}")
            return False

HAS_PYWT = _ensure("pywt", "PyWavelets")
HAS_LGB = _ensure("lightgbm")

import os, re, time, json, random, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.stats import skew, kurtosis
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from scipy.optimize import nnls
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

if HAS_PYWT:
    import pywt
if HAS_LGB:
    import lightgbm as lgb

warnings.filterwarnings("ignore")
T_START = time.time()
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"PyTorch {torch.__version__} | device={DEVICE} | CPU cores={os.cpu_count()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} x {torch.cuda.device_count()}")
print(f"pywt={HAS_PYWT} lightgbm={HAS_LGB}")

# %% [markdown]
# ## 2. 配置
# 主要参数可用环境变量覆盖（本地冒烟测试时用）：`EPOCHS`、`SEEDS`、`TARGET`、`PHM_ROOT`、`MAX_CUTS`。

# %%
SEED0 = 42
SEEDS = int(os.environ.get("SEEDS", "3"))          # 深度模型 / 随机森林重复的随机种子数
EPOCHS = int(os.environ.get("EPOCHS", "150"))
BATCH_SIZE = 32
LR = 1e-3
SEQ_LEN = 1024                                      # 每次走刀压缩成 1024 步的序列
CROP_LEN = 896                                      # 训练时随机裁剪长度（数据增强）
FS = 50_000.0                                       # 采样率 Hz
SPINDLE_RPM = 10_400
N_FLUTES = 3
TPF = SPINDLE_RPM / 60 * N_FLUTES                   # 刀齿通过频率 ≈ 520 Hz
TARGET = os.environ.get("TARGET", "max")            # "max" 或 "mean"
MAX_CUTS = int(os.environ.get("MAX_CUTS", "0"))     # 0 = 全部 315 次走刀
N_WORKERS = max(1, min(8, os.cpu_count() or 1))
# ---- v2 新增 ----
N_REF = 15                                          # HI 归一化参考的前 N 次走刀
EMA_ALPHA = 0.1                                     # 因果特征的指数滑动平均系数
GRU_EPOCHS = int(os.environ.get("GRU_EPOCHS", "300"))
GRU_SEEDS = int(os.environ.get("GRU_SEEDS", "5"))
INNER_SEEDS = int(os.environ.get("INNER_SEEDS", "1")) # 内层 CV 每个模型的种子数（省时间）
LATE_CUT = 200                                      # 后期段起点（单独报告 RMSE）

CUTTERS = ["c1", "c4", "c6"]
CH_NAMES = ["Fx", "Fy", "Fz", "Vx", "Vy", "Vz", "AE"]

IS_KAGGLE = Path("/kaggle/working").exists()
OUT_DIR = Path("/kaggle/working") if IS_KAGGLE else Path("./outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED0)
print(f"TARGET={TARGET}  EPOCHS={EPOCHS}  SEEDS={SEEDS}  GRU_EPOCHS={GRU_EPOCHS}  GRU_SEEDS={GRU_SEEDS}  TPF={TPF:.1f} Hz  OUT_DIR={OUT_DIR}")

# %% [markdown]
# ## 3. 定位数据
# 数据集结构（`rabahba/phm-data-challenge-2010`）：
# ```
# c1/c1_wear.csv           # 列：cut, flute_1, flute_2, flute_3（单位 10^-3 mm）
# c1/c1/c_1_001.csv ...    # 每次走刀 1 个 CSV，无表头，7 列
# c4/..., c6/...           # 同上；c2/c3/c5 没有磨损标签，本项目不用
# ```

# %%
def find_data():
    bases = [os.environ.get("PHM_ROOT"), "/kaggle/input", "./phm2010", "../input"]
    for b in bases:
        if not b or not Path(b).exists():
            continue
        wear_hits = sorted(Path(b).rglob("c1_wear.csv"))
        if not wear_hits:
            continue
        info = {}
        for c in CUTTERS:
            n = c[1:]
            w = sorted(Path(b).rglob(f"{c}_wear.csv"))
            if not w:
                raise FileNotFoundError(f"找不到 {c}_wear.csv")
            files = sorted(Path(b).rglob(f"c_{n}_*.csv"),
                           key=lambda p: int(re.findall(r"(\d+)\.csv$", p.name)[0]))
            # 去重（同一数据集可能被挂载两次）
            seen, uniq = set(), []
            for f in files:
                if f.name not in seen:
                    seen.add(f.name); uniq.append(f)
            info[c] = {"wear": w[0], "files": uniq}
        return Path(b), info
    raise FileNotFoundError(
        "没有找到 PHM 2010 数据。请在右侧 Add Input → Datasets 搜索并添加 "
        "'rabahba/phm-data-challenge-2010'，然后重新运行。")

DATA_BASE, DATA_INFO = find_data()
print("数据根目录:", DATA_BASE)
labels = {}
for c in CUTTERS:
    wear = pd.read_csv(DATA_INFO[c]["wear"])
    wear.columns = [s.strip() for s in wear.columns]
    flutes = wear[["flute_1", "flute_2", "flute_3"]].to_numpy(dtype=np.float64)
    y = flutes.max(1) if TARGET == "max" else flutes.mean(1)
    labels[c] = dict(zip(wear["cut"].astype(int).tolist(), y.tolist()))
    labels[c + "_flutes"] = flutes
    print(f"{c}: {len(DATA_INFO[c]['files'])} 个走刀文件, {len(wear)} 行磨损标签, "
          f"磨损范围 {y.min():.1f} ~ {y.max():.1f} (1e-3 mm)")

# %% [markdown]
# ## 4. 磨损曲线一览
# 典型的三阶段磨损：初期快速磨损 → 稳定磨损 → 急剧磨损。

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, c in zip(axes, CUTTERS):
    fl = labels[c + "_flutes"]
    for k in range(3):
        ax.plot(np.arange(1, len(fl) + 1), fl[:, k], label=f"flute {k+1}")
    ax.plot(np.arange(1, len(fl) + 1), fl.max(1) if TARGET == "max" else fl.mean(1),
            "k--", lw=1.5, label=f"target ({TARGET})")
    ax.set_title(c); ax.set_xlabel("cut #"); ax.grid(alpha=.3)
axes[0].set_ylabel("flank wear (1e-3 mm)"); axes[0].legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_wear_curves.png", dpi=130); plt.show()

# %% [markdown]
# ## 5. 特征工程（逐个走刀并行处理，不把 50 kHz 原始数据全部放进内存）
#
# 每个通道提取：
# - **时域（10 个）**：均值、标准差、RMS、最大绝对值、峰峰值、偏度、峭度、峰值因子、波形因子、脉冲因子
# - **频域（14 个）**：Welch 功率谱的重心频率、频率标准差、主频、总功率、8 个频带能量占比、**刀齿通过频率 (TPF≈520 Hz) 及其 2 倍频处的功率**
# - **小波包（8 个）**：db4 三层小波包 8 个子带的能量占比
#
# 7 通道 × 32 ≈ 224 个手工特征。另外把每次走刀压缩为 **14 × 1024 序列**（每段的均值 + 标准差，7 通道），供深度模型使用。

# %%
def read_cut(path):
    try:
        a = pd.read_csv(path, header=None, dtype=np.float32, engine="c").to_numpy()
    except ValueError:   # 万一某个版本带表头
        a = pd.read_csv(path, header=0, engine="c").to_numpy(dtype=np.float32)
    return a[:, :7]

BAND_EDGES = np.linspace(0, FS / 2, 9)

def channel_features(x):
    x = x.astype(np.float64)
    ax_ = np.abs(x)
    mean, std = x.mean(), x.std()
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    amax = ax_.max(); amean = ax_.mean() + 1e-12
    feats = [mean, std, rms, amax, x.max() - x.min(), skew(x), kurtosis(x),
             amax / rms, rms / amean, amax / amean]
    f, p = sps.welch(x - mean, fs=FS, nperseg=4096)
    ptot = p.sum() + 1e-20
    cen = (f * p).sum() / ptot
    fstd = np.sqrt(((f - cen) ** 2 * p).sum() / ptot)
    feats += [cen, fstd, f[np.argmax(p)], np.log10(ptot)]
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        feats.append(p[(f >= lo) & (f < hi)].sum() / ptot)
    for h in (1, 2):
        m = np.abs(f - h * TPF) <= 25
        feats.append(np.log10(p[m].sum() + 1e-20))
    if HAS_PYWT:
        wp = pywt.WaveletPacket(x, "db4", mode="symmetric", maxlevel=3)
        e = np.array([np.sum(nd.data ** 2) for nd in wp.get_level(3, "freq")])
        feats += list(e / (e.sum() + 1e-20))
    else:
        feats += [np.nan] * 8
    return feats

FEAT_SUFFIX = (["mean", "std", "rms", "absmax", "p2p", "skew", "kurt", "crest", "shape", "impulse",
                "spec_centroid", "spec_std", "peak_freq", "log_power"]
               + [f"band{i}" for i in range(8)] + ["tpf1_logp", "tpf2_logp"]
               + [f"wp{i}" for i in range(8)])
FEAT_NAMES = [f"{ch}_{s}" for ch in CH_NAMES for s in FEAT_SUFFIX]

def to_sequence(a, L=SEQ_LEN):
    n = (len(a) // L) * L
    blk = a[:n].reshape(L, -1, a.shape[1])               # (L, block, 7)
    return np.concatenate([blk.mean(1), blk.std(1)], 1).T.astype(np.float32)  # (14, L)

def process_cut(path):
    a = read_cut(path)
    feats = np.concatenate([channel_features(a[:, k]) for k in range(7)]).astype(np.float32)
    return feats, to_sequence(a), len(a)

cache_path = OUT_DIR / f"phm2010_cache_{TARGET}_{MAX_CUTS}.npz"
t0 = time.time()
if cache_path.exists():
    z = np.load(cache_path, allow_pickle=True)
    X_feat, X_seq, y_all, cutter_id, cut_no = (z[k] for k in ["X_feat", "X_seq", "y", "cutter", "cut"])
    print("从缓存读取", cache_path)
else:
    jobs = []
    for ci, c in enumerate(CUTTERS):
        files = DATA_INFO[c]["files"][:MAX_CUTS] if MAX_CUTS else DATA_INFO[c]["files"]
        for f in files:
            k = int(re.findall(r"(\d+)\.csv$", f.name)[0])
            if k in labels[c]:
                jobs.append((ci, k, f))
    print(f"共 {len(jobs)} 个走刀文件，{N_WORKERS} 进程并行提取特征 ...")
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(N_WORKERS, mp_context=ctx) as ex:
        res = list(ex.map(process_cut, [j[2] for j in jobs], chunksize=4))
    X_feat = np.stack([r[0] for r in res])
    X_seq = np.stack([r[1] for r in res])
    lens = np.array([r[2] for r in res])
    y_all = np.array([labels[CUTTERS[j[0]]][j[1]] for j in jobs], dtype=np.float32)
    cutter_id = np.array([j[0] for j in jobs]); cut_no = np.array([j[1] for j in jobs])
    np.savez_compressed(cache_path, X_feat=X_feat, X_seq=X_seq, y=y_all, cutter=cutter_id, cut=cut_no)
    print(f"每次走刀采样点数: min={lens.min()} median={int(np.median(lens))} max={lens.max()}")
X_feat = np.nan_to_num(X_feat, nan=0.0, posinf=0.0, neginf=0.0)
print(f"特征矩阵 {X_feat.shape} | 序列 {X_seq.shape} | 用时 {time.time()-t0:.1f}s")
# %% [markdown]
# ## 6. v2 特征：物理特征 + 因果累积 + 健康指标 (HI) 归一化
# 所有变换都**在每把刀内部、按走刀顺序**进行，只用当前及以前的走刀。

# %%
# 每把刀的行索引（按走刀顺序）
ROWS = {}
for ci in range(len(CUTTERS)):
    ii = np.where(cutter_id == ci)[0]
    ROWS[ci] = ii[np.argsort(cut_no[ii])]

def fidx(ch, s):
    return FEAT_NAMES.index(f"{ch}_{s}")

def physics_block(Xf):
    F = np.sqrt(sum(Xf[:, fidx(c, "rms")] ** 2 for c in ["Fx", "Fy", "Fz"]))   # 合成力 RMS（精确等于 √mean(Fx²+Fy²+Fz²)）
    V = np.sqrt(sum(Xf[:, fidx(c, "rms")] ** 2 for c in ["Vx", "Vy", "Vz"]))
    AE = Xf[:, fidx("AE", "mean")]
    Fp2p = np.max([Xf[:, fidx(c, "p2p")] for c in ["Fx", "Fy", "Fz"]], 0)
    Ftpf = np.mean([Xf[:, fidx(c, "tpf1_logp")] for c in ["Fx", "Fy", "Fz"]], 0)
    return np.stack([F, V, AE, Fp2p, Ftpf], 1).astype(np.float64)
PHY_NAMES = ["F_res_rms", "V_res_rms", "AE_mean", "F_p2p_max", "F_tpf_logp"]

def per_cutter(fn, X):
    out = np.zeros((X.shape[0],) + fn(X[ROWS[0][:2]]).shape[1:], dtype=np.float64)
    for ci, ii in ROWS.items():
        out[ii] = fn(X[ii])
    return out

def ema(X, a=EMA_ALPHA):
    out = np.empty_like(X, dtype=np.float64); s = X[0].astype(np.float64)
    for t in range(len(X)):
        s = X[t] if t == 0 else a * X[t] + (1 - a) * s
        out[t] = s
    return out

def rel_ref(X, n=N_REF):
    # 因果参考：第 t 次走刀用前 min(t, n) 次走刀的均值作参考
    csum = np.cumsum(X, 0); k = np.minimum(np.arange(1, len(X) + 1), n)
    ref = csum[k - 1] / k[:, None]
    return X - ref

def cum_energy(P):
    return np.cumsum(P[:, :3] ** 2, 0) / 100.0   # ∑F², ∑V², ∑AE²（缩放一下数值）

PHY = physics_block(X_feat)
Xs_raw = X_feat.astype(np.float64)
CUM = per_cutter(cum_energy, PHY)
SET_STRICT = np.hstack([Xs_raw, per_cutter(ema, Xs_raw), PHY, per_cutter(ema, PHY), CUM])
REL = per_cutter(rel_ref, Xs_raw); PHYREL = per_cutter(rel_ref, PHY)
SET_HI = np.hstack([REL, per_cutter(ema, REL), PHYREL, per_cutter(ema, PHYREL), CUM])
NAMES_STRICT = FEAT_NAMES + [f"ema_{n}" for n in FEAT_NAMES] + PHY_NAMES + [f"ema_{n}" for n in PHY_NAMES] + ["cum_F2", "cum_V2", "cum_AE2"]
NAMES_HI = [f"rel_{n}" for n in FEAT_NAMES] + [f"ema_rel_{n}" for n in FEAT_NAMES] + [f"rel_{n}" for n in PHY_NAMES] + [f"ema_rel_{n}" for n in PHY_NAMES] + ["cum_F2", "cum_V2", "cum_AE2"]
SETS = {"strict": np.nan_to_num(SET_STRICT).astype(np.float32), "hi": np.nan_to_num(SET_HI).astype(np.float32)}
MONO = [0] * (SET_STRICT.shape[1] - 3) + [1, 1, 1]          # 累积能量单调不减
print("strict 特征", SETS["strict"].shape, "| hi 特征", SETS["hi"].shape)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ci, c in enumerate(CUTTERS):
    ii = ROWS[ci]
    axes[0].plot(cut_no[ii], PHY[ii, 0], label=c, lw=.8)
    axes[1].plot(cut_no[ii], PHYREL[ii, 0], label=c, lw=.8)
    axes[2].plot(cut_no[ii], y_all[ii], label=c)
axes[0].set_title("resultant force RMS (raw)"); axes[1].set_title(f"resultant force RMS - mean of first {N_REF} cuts (HI)")
axes[2].set_title("true wear")
for a in axes: a.legend(); a.grid(alpha=.3); a.set_xlabel("cut #")
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_health_indicator.png", dpi=120); plt.show()

# %% [markdown]
# ## 7. 基础模型
# 每个模型都写成 `fit_predict(训练刀具列表, 测试刀具, seeds)`，这样外层留一和内层留一共用同一套代码。
# - `lgbm_strict` / `lgbm_hi`：LightGBM，磨损加权，累积能量单调约束
# - `ridge_strict` / `ridge_hi`：标准化 + PCA(32) + Ridge（能线性外推，弥补树模型"封顶"）；α 用内层留一选
# - `gru_strict` / `gru_hi`：跨走刀因果 GRU
# - `cnn`：v1 的 1D-CNN（原始信号压缩序列），作为堆叠成员

# %%
def rows_of(cs):
    return np.concatenate([ROWS[c] for c in cs])

def wear_weight(y):
    return 1.0 + y / np.mean(y)

def metrics(y, p):
    m = {"rmse": float(np.sqrt(mean_squared_error(y, p))),
         "mae": float(mean_absolute_error(y, p)),
         "r2": float(r2_score(y, p))}
    return m

def late_rmse(y, p, cuts):
    k = cuts >= LATE_CUT
    return float(np.sqrt(np.mean((y[k] - p[k]) ** 2))) if k.any() else float("nan")

def fp_cut_index(trc, tec, seeds=1):
    tr, te = rows_of(trc), ROWS[tec]
    m = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(cut_no[tr, None], y_all[tr])
    return m.predict(cut_no[te, None])

LGB_IMP = {"strict": np.zeros(SETS["strict"].shape[1]), "hi": np.zeros(SETS["hi"].shape[1])}
def make_fp_lgbm(setname):
    def fp(trc, tec, seeds=SEEDS, record=False):
        X = SETS[setname]; tr, te = rows_of(trc), ROWS[tec]
        ps = []
        for s in range(seeds):
            if HAS_LGB:
                m = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.02, num_leaves=15, min_child_samples=15,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=5.0,
                                      monotone_constraints=MONO, random_state=SEED0 + s, verbose=-1)
                m.fit(X[tr], y_all[tr], sample_weight=wear_weight(y_all[tr]))
                if record:
                    LGB_IMP[setname] += m.booster_.feature_importance("gain")
            else:
                from sklearn.ensemble import HistGradientBoostingRegressor
                m = HistGradientBoostingRegressor(max_iter=700, learning_rate=0.02, monotonic_cst=MONO,
                                                  random_state=SEED0 + s)
                m.fit(X[tr], y_all[tr], sample_weight=wear_weight(y_all[tr]))
            ps.append(m.predict(X[te]))
        return np.mean(ps, 0)
    return fp

RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1000.0]
def _ridge(X, tr, te, alpha):
    m = make_pipeline(StandardScaler(), PCA(n_components=min(32, len(tr) - 1), random_state=SEED0), Ridge(alpha=alpha))
    m.fit(X[tr], y_all[tr], ridge__sample_weight=wear_weight(y_all[tr]))
    return m.predict(X[te])

RIDGE_CHOSEN = {}
def make_fp_ridge(setname):
    def fp(trc, tec, seeds=1, record=False):
        X = SETS[setname]
        if len(trc) >= 2:     # α 用训练刀具内部的留一选择
            errs = []
            for a in RIDGE_ALPHAS:
                e = [np.mean((_ridge(X, ROWS[h_tr], ROWS[h], a) - y_all[ROWS[h]]) ** 2)
                     for h in trc for h_tr in trc if h_tr != h]
                errs.append(np.mean(e))
            alpha = RIDGE_ALPHAS[int(np.argmin(errs))]
            if record:
                RIDGE_CHOSEN[(setname, CUTTERS[tec])] = alpha
        else:
            alpha = 100.0
        return _ridge(X, rows_of(trc), ROWS[tec], alpha)
    return fp

# ---------- 跨走刀因果 GRU ----------
class CutGRU(nn.Module):
    def __init__(self, d_in, h=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(h, h, num_layers=2, batch_first=True, dropout=0.2)
        self.out = nn.Linear(h, 1)
    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.out(h).squeeze(-1)

def _warp(x, y, r):
    # 沿走刀轴线性插值到新长度，模拟更快 / 更慢的磨损
    L = x.shape[0]; Ln = max(20, int(round(L * r)))
    t_old = np.linspace(0, 1, L); t_new = np.linspace(0, 1, Ln)
    xn = np.stack([np.interp(t_new, t_old, x[:, j]) for j in range(x.shape[1])], 1)
    return xn, np.interp(t_new, t_old, y)

GRU_HIST = {}
def make_fp_gru(setname, n_pc=32):
    def fp(trc, tec, seeds=GRU_SEEDS, record=False):
        X = SETS[setname]; tr = rows_of(trc)
        sc = StandardScaler().fit(X[tr])
        pca = PCA(n_components=min(n_pc, len(tr) - 1), random_state=SEED0).fit(sc.transform(X[tr]))
        Z = lambda ii: pca.transform(sc.transform(X[ii])).astype(np.float32)
        zs = Z(tr).std(0) + 1e-6
        seqs = [(Z(ROWS[c]) / zs, y_all[ROWS[c]].astype(np.float64)) for c in trc]
        ym, ys = y_all[tr].mean(), y_all[tr].std() + 1e-6
        Xte = torch.tensor(Z(ROWS[tec]) / zs, dtype=torch.float32)[None].to(DEVICE)
        ps = []
        for s in range(seeds):
            set_seed(SEED0 + s); rng = np.random.RandomState(SEED0 + s)
            model = CutGRU(Xte.shape[-1]).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, GRU_EPOCHS)
            hist = []
            for ep in range(GRU_EPOCHS):
                model.train()
                r = rng.uniform(0.75, 1.33)
                xb, yb = [], []
                for _ in range(8):
                    x0, y0 = seqs[rng.randint(len(seqs))]
                    xw, yw = _warp(x0, y0, r)
                    xw = xw + rng.normal(0, 0.15, xw.shape) + rng.normal(0, 0.2, (1, xw.shape[1]))
                    xb.append(xw); yb.append(yw)
                xb = torch.tensor(np.stack(xb), dtype=torch.float32, device=DEVICE)
                yb_raw = torch.tensor(np.stack(yb), dtype=torch.float32, device=DEVICE)
                w = 1 + yb_raw / float(ym)
                loss = (w * (model(xb) - (yb_raw - ym) / ys) ** 2).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
                hist.append(loss.item())
            model.eval()
            with torch.no_grad():
                ps.append(model(Xte)[0].cpu().numpy() * ys + ym)
            if record and s == 0:
                GRU_HIST[(setname, CUTTERS[tec])] = hist
        return np.mean(ps, 0)
    return fp

# ---------- v1 的 1D-CNN（原始信号压缩序列） ----------
class ConvBlock(nn.Sequential):
    def __init__(self, i, o, k):
        super().__init__(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))

class WearNet(nn.Module):
    def __init__(self, in_ch=14):
        super().__init__()
        self.features = nn.Sequential(ConvBlock(in_ch, 32, 9), ConvBlock(32, 64, 7),
                                      ConvBlock(64, 128, 5), ConvBlock(128, 128, 3), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(self, x):
        h = self.features(x)
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1)).squeeze(1)

def augment(xb):
    B, C, L = xb.shape
    st = torch.randint(0, L - CROP_LEN + 1, (1,)).item()
    xb = xb[:, :, st:st + CROP_LEN]
    xb = xb * (1 + 0.1 * (2 * torch.rand(B, C, 1, device=xb.device) - 1))
    return xb + 0.05 * torch.randn_like(xb)

def train_cnn(tr, te, seed):
    set_seed(seed); rng = np.random.RandomState(seed)
    perm = rng.permutation(tr); nv = max(1, int(0.15 * len(tr)))
    va, trn = perm[:nv], perm[nv:]
    mu = X_seq[trn].mean((0, 2), keepdims=True); sd = X_seq[trn].std((0, 2), keepdims=True) + 1e-6
    ym, ys = y_all[trn].mean(), y_all[trn].std() + 1e-6
    norm = lambda ii: torch.tensor((X_seq[ii] - mu) / sd, dtype=torch.float32)
    Xtr, Xva, Xte = norm(trn), norm(va).to(DEVICE), norm(te).to(DEVICE)
    ytr = torch.tensor((y_all[trn] - ym) / ys, dtype=torch.float32)
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True, generator=g)
    model = WearNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(dl))
    best, best_state = 1e9, None
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in dl:
            loss = nn.functional.smooth_l1_loss(model(augment(xb.to(DEVICE))), yb.to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            vr = float(np.sqrt(np.mean((model(Xva).cpu().numpy() * ys + ym - y_all[va]) ** 2)))
        if vr < best:
            best = vr; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return model(Xte).cpu().numpy() * ys + ym

def fp_cnn(trc, tec, seeds=SEEDS, record=False):
    return np.mean([train_cnn(rows_of(trc), ROWS[tec], SEED0 + s) for s in range(seeds)], 0)

BASE = {
    "lgbm_strict": make_fp_lgbm("strict"), "ridge_strict": make_fp_ridge("strict"), "gru_strict": make_fp_gru("strict"),
    "cnn": fp_cnn,
    "lgbm_hi": make_fp_lgbm("hi"), "ridge_hi": make_fp_ridge("hi"), "gru_hi": make_fp_gru("hi"),
}
STRICT_MEMBERS = ["lgbm_strict", "ridge_strict", "gru_strict", "cnn"]
HI_MEMBERS = STRICT_MEMBERS + ["lgbm_hi", "ridge_hi", "gru_hi"]
print("基础模型:", list(BASE))

# %% [markdown]
# ## 8. 外层留一刀具 + 内层留一堆叠
# 对每个测试刀具 T（外层）：
# 1. 在两把训练刀具 A、B 上：A→B、B→A 各训练一次，得到**训练刀具上的无泄漏预测**（内层，种子数少一些以省时间）
# 2. 用 NNLS 在这些预测上求非负融合权重（再归一化为和为 1）
# 3. 用 A+B 全部数据训练各基础模型，预测 T，按权重融合，最后做因果平滑
#
# 测试刀具 T 的标签只在最后算分时使用。

# %%
def causal_smooth(p, alpha=0.3):
    out, s = np.empty_like(p), p[0]
    for i, v in enumerate(p):
        s = alpha * v + (1 - alpha) * s if i else v
        out[i] = s
    return np.maximum.accumulate(out)

def nnls_weights(P, y):
    w, _ = nnls(P, y)
    return w / w.sum() if w.sum() > 0 else np.ones(P.shape[1]) / P.shape[1]

PRED = {c: {} for c in CUTTERS}; WEIGHTS = {}; TIMING = {}
t_all = time.time()
for ti, tc in enumerate(CUTTERS):
    trc = [ci for ci in range(len(CUTTERS)) if ci != ti]
    t0 = time.time()
    # 内层：训练刀具之间互相预测
    inner = {m: [] for m in BASE}; inner_y = []
    for h in trc:
        h_tr = [x for x in trc if x != h]
        inner_y.append(y_all[ROWS[h]])
        for m, fp in BASE.items():
            kw = {"seeds": INNER_SEEDS} if m != "ridge_strict" and m != "ridge_hi" else {}
            inner[m].append(fp(h_tr, h, **kw))
    inner_y = np.concatenate(inner_y)
    inner = {m: np.concatenate(v) for m, v in inner.items()}
    t1 = time.time()
    # 外层：两把训练刀具 → 测试刀具
    PRED[tc]["cut_index"] = fp_cut_index(trc, ti)
    for m, fp in BASE.items():
        PRED[tc][m] = fp(trc, ti, record=True)
    for name, members in [("v2_strict", STRICT_MEMBERS), ("v2_hi", HI_MEMBERS)]:
        w = nnls_weights(np.stack([inner[m] for m in members], 1), inner_y)
        WEIGHTS[(name, tc)] = dict(zip(members, w.round(3).tolist()))
        PRED[tc][name + "_raw"] = np.stack([PRED[tc][m] for m in members], 1) @ w
        PRED[tc][name] = causal_smooth(PRED[tc][name + "_raw"])
    y_te = y_all[ROWS[ti]]
    print(f"[test={tc}] 内层 {t1-t0:.0f}s, 外层 {time.time()-t1:.0f}s | " +
          ", ".join(f"{m}={metrics(y_te, p)['rmse']:.1f}" for m, p in PRED[tc].items()))
    print("   权重 v2_strict:", WEIGHTS[("v2_strict", tc)])
    print("   权重 v2_hi    :", WEIGHTS[("v2_hi", tc)])
TIMING["models_s"] = time.time() - t_all
print(f"模型总用时 {TIMING['models_s']/60:.1f} 分钟；Ridge α 选择: {RIDGE_CHOSEN}")

# %% [markdown]
# ## 9. 结果对比（含 v1 参考）
# v1 的数字来自 v1 Notebook 在 Kaggle 上的实测运行（同一数据、同一留一刀具协议），这里直接写成常量作参考。

# %%
V1_REF = {   # v1 Kaggle 实测 RMSE (1e-3 mm)
    "v1_cnn":             {"c1": 9.143, "c4": 18.297, "c6": 32.261},
    "v1_ensemble_causal": {"c1": 9.646, "c4": 19.672, "c6": 23.710},
}
MODELS = ["cut_index"] + list(BASE) + ["v2_strict_raw", "v2_strict", "v2_hi_raw", "v2_hi"]
rows = []
for ti, tc in enumerate(CUTTERS):
    y_te, cuts = y_all[ROWS[ti]], cut_no[ROWS[ti]]
    for m in MODELS:
        p = PRED[tc][m]
        rows.append({"test_cutter": tc, "model": m, **metrics(y_te, p), "rmse_late": late_rmse(y_te, p, cuts)})
res = pd.DataFrame(rows)
pivot = res.pivot(index="model", columns="test_cutter", values="rmse").reindex(MODELS)
for k, v in V1_REF.items():
    pivot.loc[k] = [v[c] for c in pivot.columns]
pivot["mean"] = pivot[CUTTERS].mean(1)
late = res.pivot(index="model", columns="test_cutter", values="rmse_late").reindex(MODELS)
late["mean"] = late[CUTTERS].mean(1)
summary = res.groupby("model")[["rmse", "mae", "r2", "rmse_late"]].agg(["mean", "std"]).reindex(MODELS)
print("RMSE（1e-3 mm），列=测试刀具")
print(pivot.round(2).to_string())
print(f"\n后期段 (cut ≥ {LATE_CUT}) RMSE")
print(late.round(2).to_string())
print("\n汇总 (mean ± std over 3 folds)")
print(summary.round(3).to_string())

# %%
# 图 1：v1 vs v2 对比
cmp_models = ["cut_index", "v1_cnn", "v1_ensemble_causal", "v2_strict", "v2_hi"]
fig, ax = plt.subplots(figsize=(11, 4.5)); w = 0.2
cols = CUTTERS + ["mean"]
for j, m in enumerate(cmp_models):
    ax.bar(np.arange(len(cols)) + (j - 2) * w * 0.9, pivot.loc[m, cols].values, w * 0.9, label=m)
ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels([f"test {c}" for c in CUTTERS] + ["mean"])
ax.set_ylabel("RMSE (1e-3 mm)"); ax.set_title("v1 vs v2 (leave-one-cutter-out)"); ax.legend(); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v1_vs_v2.png", dpi=130); plt.show()

# 图 2：每把测试刀具的预测曲线
show = ["cut_index", "lgbm_strict", "gru_strict", "v2_strict", "v2_hi"]
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
for ax, (ti, tc) in zip(axes, enumerate(CUTTERS)):
    x = cut_no[ROWS[ti]]; y_te = y_all[ROWS[ti]]
    ax.plot(x, y_te, "k", lw=2.5, label="true wear")
    for m in show:
        ax.plot(x, PRED[tc][m], lw=1.1, alpha=.85, label=f"{m} (RMSE {metrics(y_te, PRED[tc][m])['rmse']:.1f})")
    ax.axvline(LATE_CUT, color="gray", ls=":", lw=1)
    ax.set_title(f"test cutter {tc}"); ax.set_xlabel("cut #"); ax.grid(alpha=.3); ax.legend(fontsize=8)
axes[0].set_ylabel(f"flank wear ({TARGET} of 3 flutes, 1e-3 mm)")
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_pred_vs_true.png", dpi=130); plt.show()

# 图 3：所有模型 RMSE
allm = [m for m in pivot.index]
fig, ax = plt.subplots(figsize=(14, 4.5)); w = 0.25
for j, c in enumerate(CUTTERS):
    ax.bar(np.arange(len(allm)) + (j - 1) * w, pivot.loc[allm, c].values, w, label=f"test {c}")
ax.plot(np.arange(len(allm)), pivot.loc[allm, "mean"].values, "k_", ms=22, mew=2, label="mean")
ax.set_xticks(np.arange(len(allm))); ax.set_xticklabels(allm, rotation=30, ha="right")
ax.set_ylabel("RMSE (1e-3 mm)"); ax.legend(); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_rmse_all.png", dpi=130); plt.show()

# 图 4：堆叠权重
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for ax, name, members in [(axes[0], "v2_strict", STRICT_MEMBERS), (axes[1], "v2_hi", HI_MEMBERS)]:
    W = np.array([[WEIGHTS[(name, c)][m] for m in members] for c in CUTTERS])
    im = ax.imshow(W, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(members))); ax.set_xticklabels(members, rotation=30, ha="right")
    ax.set_yticks(range(3)); ax.set_yticklabels([f"test {c}" for c in CUTTERS])
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"{name} NNLS weights (inner CV)")
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_stack_weights.png", dpi=130); plt.show()

# 图 5：GRU 训练损失 + LightGBM 特征重要性
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for (sn, c), h in GRU_HIST.items():
    axes[0].plot(pd.Series(h).rolling(10, min_periods=1).mean(), label=f"gru_{sn} test={c}", lw=1)
axes[0].set_yscale("log"); axes[0].set_xlabel("epoch"); axes[0].set_title("GRU training loss (seed 0)"); axes[0].legend(fontsize=8)
if LGB_IMP["strict"].sum() > 0:
    fi = pd.Series(LGB_IMP["strict"] / LGB_IMP["strict"].sum(), index=NAMES_STRICT).sort_values(ascending=False)
    fi.head(20)[::-1].plot.barh(ax=axes[1]); axes[1].set_title("lgbm_strict top-20 features (gain)")
else:
    fi = pd.Series(dtype=float)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_gru_loss_feature_importance.png", dpi=120); plt.show()

# %% [markdown]
# ## 10. 保存结果与讨论

# %%
pred_rows = []
for ti, tc in enumerate(CUTTERS):
    for i, ii in enumerate(ROWS[ti]):
        pred_rows.append({"cutter": tc, "cut": int(cut_no[ii]), "true": float(y_all[ii]),
                          **{m: float(PRED[tc][m][i]) for m in MODELS}})
pd.DataFrame(pred_rows).to_csv(OUT_DIR / "predictions_v2.csv", index=False)

TIMING["total_s"] = time.time() - T_START
results = {
    "dataset": "PHM 2010 Data Challenge (Kaggle: rabahba/phm-data-challenge-2010), cutters c1/c4/c6",
    "target": f"{TARGET} of 3 flute wear (1e-3 mm)",
    "protocol": "outer leave-one-cutter-out; stacking weights / ridge alpha from inner leave-one-cutter-out on the 2 training cutters only",
    "uses_unlabeled_test_signals": {
        "v2_strict": "only causal features of the test cutter's own current/past cuts (as in online monitoring); no per-cutter normalization",
        "v2_hi": f"additionally subtracts the mean of the test cutter's own first {N_REF} cuts (causal, unlabeled)"},
    "config": {"epochs_cnn": EPOCHS, "seeds": SEEDS, "gru_epochs": GRU_EPOCHS, "gru_seeds": GRU_SEEDS,
               "inner_seeds": INNER_SEEDS, "n_ref": N_REF, "ema_alpha": EMA_ALPHA, "late_cut": LATE_CUT, "device": str(DEVICE)},
    "rmse_table": {m: {k: round(float(v), 3) for k, v in pivot.loc[m].items()} for m in pivot.index},
    "rmse_late_table": {m: {k: round(float(v), 3) for k, v in late.loc[m].items()} for m in late.index},
    "per_fold": rows,
    "summary": {m: {met: {"mean": round(float(summary.loc[m, (met, "mean")]), 4),
                          "std": round(float(summary.loc[m, (met, "std")]), 4)}
                    for met in ["rmse", "mae", "r2", "rmse_late"]} for m in MODELS},
    "stack_weights": {f"{k[0]}|{k[1]}": v for k, v in WEIGHTS.items()},
    "ridge_alpha": {f"{k[0]}|{k[1]}": v for k, v in RIDGE_CHOSEN.items()},
    "v1_reference": V1_REF,
    "top_features_lgbm_strict": {k: round(float(v), 4) for k, v in fi.head(20).items()},
    "timing_s": {k: round(v, 1) for k, v in TIMING.items()},
}
with open(OUT_DIR / "results_v2.json", "w", encoding="utf-8") as fp_:
    json.dump(results, fp_, ensure_ascii=False, indent=2)

L = ["===== Tool wear prediction v2 (PHM 2010) — discussion ====="]
L.append(f"Target: {TARGET} flank wear of 3 flutes (1e-3 mm). Protocol: leave-one-cutter-out, inner LOCO for stacking.")
L.append("Mean RMSE: " + ", ".join(f"{m}={pivot.loc[m, 'mean']:.2f}" for m in pivot.index))
L.append(f"Late-stage (cut>={LATE_CUT}) mean RMSE: " + ", ".join(f"{m}={late.loc[m, 'mean']:.2f}" for m in late.index))
best_strict = pivot.loc["v2_strict", "mean"]; v1b = pivot.loc["v1_ensemble_causal", "mean"]
L.append(f"v2_strict vs v1 best: {best_strict:.2f} vs {v1b:.2f} ({'better' if best_strict < v1b else 'NOT better'}); "
         f"v2_hi: {pivot.loc['v2_hi', 'mean']:.2f}; cut_index: {pivot.loc['cut_index', 'mean']:.2f}")
L.append("Stack weights: " + "; ".join(f"{k[0]}@{k[1]}: {v}" for k, v in WEIGHTS.items()))
if len(fi):
    L.append("Top lgbm_strict features: " + ", ".join(fi.head(8).index))
L += ["", "Honesty notes:",
      "- Test-cutter labels are never used for training, weighting, alpha or early stopping.",
      "- Stacking weights and ridge alpha come from inner leave-one-cutter-out on the two training cutters.",
      "- Causal features (EMA, cumulative energy, GRU) use the test cutter's own current and past cut signals only,",
      "  like an online monitor would. Cumulative energy correlates with cut count by construction.",
      f"- v2_hi additionally subtracts the mean of the test cutter's first {N_REF} cuts (unlabeled, causal) — reported separately.",
      "- v1 reference numbers are constants copied from the v1 Kaggle run (same data and protocol).",
      "", "Limitations:",
      "- Only 3 labelled cutters with identical cutting parameters; inner CV trains on a single cutter, so stacking",
      "  weights are noisy. Fold-to-fold variance is large.",
      "- Tree models cannot extrapolate beyond the training wear range (c6 peak ~235 vs c1/c4 peak ~211).",
      "============================================================"]
text = "\n".join(L); print(text)
(OUT_DIR / "discussion_v2.txt").write_text(text + "\n", encoding="utf-8")
print(f"\n总用时 {TIMING['total_s']/60:.1f} 分钟")
for p in sorted(OUT_DIR.glob("*")):
    if p.is_file():
        print(f"  - {p.name} ({p.stat().st_size/1024:.1f} KB)")
