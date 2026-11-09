# %% [markdown]
# # 铣刀磨损预测：PHM 2010 数据挑战（特征工程 + 树模型 + 1D-CNN / CNN-LSTM）
#
# 用 **PHM Society 2010 数据挑战** 的高速铣削数据，从每次走刀的切削力 / 振动 / 声发射信号预测刀具**后刀面磨损量 VB（单位 10⁻³ mm）**。
#
# | 项目 | 说明 |
# |------|------|
# | 数据 | 刀具 c1 / c4 / c6（有磨损标签），每把刀 315 次走刀，每次走刀一个 CSV，7 通道，50 kHz |
# | 通道 | Fx / Fy / Fz 切削力 (N)，Vx / Vy / Vz 振动 (g)，AE-RMS 声发射 (V) |
# | 标签 | 每次走刀后 3 个刃的磨损量；本 Notebook 默认取 **3 刃最大值**（刀具寿命由最差的刃决定；可用环境变量 `TARGET=mean` 改为均值） |
# | 评估 | **留一刀具交叉验证（Leave-One-Cutter-Out）**：两把刀训练，第三把刀测试，轮换 3 次 |
# | 指标 | RMSE / MAE / R²（单位 10⁻³ mm） |
# | 环境 | Kaggle GPU T4×2（深度模型只用 1 块 GPU 即可） |
#
# ### ⚠️ 运行前：先挂载数据集
# 在 Kaggle Notebook 右侧 **Add Input → Datasets** 搜索 **`rabahba/phm-data-challenge-2010`**（标题 *PHM data challenge 2010*，CC0 公共领域，约 6.8 GB）并添加。
# 代码会在 `/kaggle/input/` 下自动递归查找 `c1_wear.csv` 和 `c_1_001.csv` 这类文件，不依赖具体挂载路径。
#
# ### 为什么用"留一刀具"评估？
# 如果把同一把刀的 315 次走刀随机打乱划分，相邻走刀的信号和磨损值几乎一样，测试分数会**虚高**。
# 留一刀具 = 模型从没见过这把刀，更接近"换一把新刀还能不能估准磨损"的工程问题。
# 所有超参数和 Early-stopping 只用**训练刀具内部**划出的验证集，测试刀具的标签只在最后算分时使用。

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
print(f"TARGET={TARGET}  EPOCHS={EPOCHS}  SEEDS={SEEDS}  TPF={TPF:.1f} Hz  OUT_DIR={OUT_DIR}")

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

# %%
# 早期 vs 后期走刀的信号包络对比（直观看到磨损带来的变化）
c_show = 0
idx = np.where(cutter_id == c_show)[0]
early, late = idx[np.argmin(cut_no[idx])], idx[np.argmax(cut_no[idx])]
fig, axes = plt.subplots(7, 1, figsize=(12, 12), sharex=True)
for k in range(7):
    axes[k].plot(X_seq[early, 7 + k], lw=.8, label=f"cut {cut_no[early]} (wear {y_all[early]:.0f})")
    axes[k].plot(X_seq[late, 7 + k], lw=.8, label=f"cut {cut_no[late]} (wear {y_all[late]:.0f})")
    axes[k].set_ylabel(CH_NAMES[k] + " std")
axes[0].legend(loc="upper right"); axes[-1].set_xlabel("compressed time step")
plt.suptitle(f"{CUTTERS[c_show]}: early vs late cut (block std per channel)")
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_signal_early_late.png", dpi=110); plt.show()

# %% [markdown]
# ## 6. 评估工具
# - 指标：RMSE、MAE、R²
# - **cut_index 基线**：只用"第几次走刀"做二次回归，不看任何信号。磨损和走刀次数高度相关，所以这是一个必须打败的基线——如果传感器模型连它都不如，就说明没学到真东西。
# - 主模型的输入**不包含**走刀序号。

# %%
def metrics(y, p):
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p))}

FOLDS = []
for ti, c in enumerate(CUTTERS):
    te = np.where(cutter_id == ti)[0]
    tr = np.where(cutter_id != ti)[0]
    te = te[np.argsort(cut_no[te])]
    FOLDS.append({"test_cutter": c, "tr": tr, "te": te})
    print(f"Fold 测试={c}: 训练 {len(tr)} 条 ({[x for x in CUTTERS if x != c]}), 测试 {len(te)} 条")

PRED = {f["test_cutter"]: {} for f in FOLDS}    # PRED[cutter][model] = 预测数组
TIMING = {}

# %% [markdown]
# ## 7. 基线：走刀序号回归 / Ridge / 随机森林 / LightGBM（手工特征）

# %%
t0 = time.time()
FI = np.zeros(X_feat.shape[1])
for f in FOLDS:
    c, tr, te = f["test_cutter"], f["tr"], f["te"]
    # 7.1 走刀序号基线
    m = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(cut_no[tr, None], y_all[tr])
    PRED[c]["cut_index"] = m.predict(cut_no[te, None])
    # 7.2 Ridge
    m = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_feat[tr], y_all[tr])
    PRED[c]["ridge"] = m.predict(X_feat[te])
    # 7.3 随机森林（多种子平均）
    ps = []
    for s in range(SEEDS):
        rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.33,
                                   n_jobs=-1, random_state=SEED0 + s).fit(X_feat[tr], y_all[tr])
        ps.append(rf.predict(X_feat[te]))
    PRED[c]["rf"] = np.mean(ps, 0)
    # 7.4 LightGBM（不可用时退回 sklearn HistGradientBoosting）
    ps = []
    for s in range(SEEDS):
        if HAS_LGB:
            gb = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                                   min_child_samples=10, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.5, reg_lambda=1.0,
                                   random_state=SEED0 + s, verbose=-1).fit(X_feat[tr], y_all[tr])
            FI += gb.booster_.feature_importance("gain")
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            gb = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.03,
                                               random_state=SEED0 + s).fit(X_feat[tr], y_all[tr])
        ps.append(gb.predict(X_feat[te]))
    PRED[c]["lgbm"] = np.mean(ps, 0)
    print(c, {k: round(metrics(y_all[te], v)["rmse"], 2) for k, v in PRED[c].items()})
TIMING["tree_models_s"] = time.time() - t0
print(f"用时 {TIMING['tree_models_s']:.1f}s")

# %%
# 特征重要性（LightGBM gain，3 折 × 种子求和）
if FI.sum() > 0:
    fi = pd.Series(FI / FI.sum(), index=FEAT_NAMES).sort_values(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [2, 1]})
    fi.head(20)[::-1].plot.barh(ax=axes[0], color="tab:blue")
    axes[0].set_title("Top-20 features (LightGBM gain, normalized)")
    by_ch = fi.groupby(lambda n: n.split("_")[0]).sum().reindex(CH_NAMES)
    by_ch.plot.bar(ax=axes[1], color="tab:orange"); axes[1].set_title("Importance by sensor channel")
    plt.tight_layout(); plt.savefig(OUT_DIR / "fig_feature_importance.png", dpi=130); plt.show()
    print(fi.head(15))
else:
    fi = pd.Series(dtype=float)

# %% [markdown]
# ## 8. 深度模型：1D-CNN 与 CNN-LSTM（输入 14 × 1024 压缩序列，GPU 训练）
# - 每折只用训练刀具的统计量做通道标准化
# - 训练刀具内部随机划出 15% 走刀做验证集，按验证 RMSE 保存最优权重（不看测试刀具）
# - 数据增强：随机裁剪 896 步、幅值缩放 ±10%、高斯噪声

# %%
class ConvBlock(nn.Sequential):
    def __init__(self, i, o, k):
        super().__init__(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))

class WearNet(nn.Module):
    def __init__(self, in_ch=14, lstm=False):
        super().__init__()
        self.features = nn.Sequential(ConvBlock(in_ch, 32, 9), ConvBlock(32, 64, 7),
                                      ConvBlock(64, 128, 5), ConvBlock(128, 128, 3), nn.Dropout(0.2))
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True) if lstm else None
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        h = self.features(x)                      # (B, 128, T)
        if self.lstm is not None:
            h, _ = self.lstm(h.transpose(1, 2))   # (B, T, 128)
            h = h.transpose(1, 2)
        h = torch.cat([h.mean(2), h.amax(2)], 1)  # (B, 256)
        return self.head(h).squeeze(1)

def augment(xb):
    B, C, L = xb.shape
    st = torch.randint(0, L - CROP_LEN + 1, (1,)).item()
    xb = xb[:, :, st:st + CROP_LEN]
    xb = xb * (1 + 0.1 * (2 * torch.rand(B, C, 1, device=xb.device) - 1))
    return xb + 0.05 * torch.randn_like(xb)

def train_deep(tr, te, lstm, seed):
    set_seed(seed)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(tr); nv = max(1, int(0.15 * len(tr)))
    va, trn = perm[:nv], perm[nv:]
    mu = X_seq[trn].mean((0, 2), keepdims=True); sd = X_seq[trn].std((0, 2), keepdims=True) + 1e-6
    ym, ys = y_all[trn].mean(), y_all[trn].std() + 1e-6
    norm = lambda ii: torch.tensor((X_seq[ii] - mu) / sd, dtype=torch.float32)
    Xtr, Xva, Xte = norm(trn), norm(va).to(DEVICE), norm(te).to(DEVICE)
    ytr = torch.tensor((y_all[trn] - ym) / ys, dtype=torch.float32)
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True, generator=g)
    model = WearNet(lstm=lstm).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(dl))
    best, best_state, hist = 1e9, None, {"train": [], "val": []}
    for ep in range(EPOCHS):
        model.train(); tl = 0
        for xb, yb in dl:
            xb, yb = augment(xb.to(DEVICE)), yb.to(DEVICE)
            loss = nn.functional.smooth_l1_loss(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            pv = model(Xva).cpu().numpy() * ys + ym
        vr = float(np.sqrt(np.mean((pv - y_all[va]) ** 2)))
        hist["train"].append(tl / len(trn)); hist["val"].append(vr)
        if vr < best:
            best = vr; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pt = model(Xte).cpu().numpy() * ys + ym
    return pt, hist, best

HIST = {}
t0 = time.time()
for name, lstm in [("cnn", False), ("cnn_lstm", True)]:
    for f in FOLDS:
        c = f["test_cutter"]; ps = []
        for s in range(SEEDS):
            p, h, bv = train_deep(f["tr"], f["te"], lstm, SEED0 + s)
            ps.append(p)
            if s == 0:
                HIST[(name, c)] = h
        PRED[c][name] = np.mean(ps, 0)
        print(f"{name:9s} test={c} 验证最佳RMSE(seed0)={min(HIST[(name, c)]['val']):.2f} "
              f"测试RMSE={metrics(y_all[f['te']], PRED[c][name])['rmse']:.2f}  [{time.time()-t0:.0f}s]")
TIMING["deep_models_s"] = time.time() - t0

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for r, name in enumerate(["cnn", "cnn_lstm"]):
    for j, c in enumerate(CUTTERS):
        h = HIST[(name, c)]; ax = axes[r, j]; ax2 = ax.twinx()
        ax.plot(h["train"], color="tab:blue", label="train loss (scaled)")
        ax2.plot(h["val"], color="tab:red", label="val RMSE")
        ax.set_title(f"{name} | test={c}"); ax.set_xlabel("epoch")
        ax.set_ylabel("train loss", color="tab:blue"); ax2.set_ylabel("val RMSE", color="tab:red")
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_training_curves.png", dpi=120); plt.show()

# %% [markdown]
# ## 9. 集成与因果平滑
# - **ensemble**：LightGBM + 1D-CNN + CNN-LSTM 三者等权平均（组合方式事先固定，不按测试分数挑选）
# - **ensemble_causal**：磨损物理上不会变小。对集成预测按走刀顺序做指数滑动平均（α=0.3），再取"历史最大值"。
#   只用**当前及之前**走刀的预测，不用任何标签，在线监测时也能这样做。

# %%
def causal_smooth(p, alpha=0.3):
    out, s = np.empty_like(p), p[0]
    for i, v in enumerate(p):
        s = alpha * v + (1 - alpha) * s if i else v
        out[i] = s
    return np.maximum.accumulate(out)

for f in FOLDS:
    c = f["test_cutter"]
    PRED[c]["ensemble"] = np.mean([PRED[c][k] for k in ["lgbm", "cnn", "cnn_lstm"]], 0)
    PRED[c]["ensemble_causal"] = causal_smooth(PRED[c]["ensemble"])

MODELS = ["cut_index", "ridge", "rf", "lgbm", "cnn", "cnn_lstm", "ensemble", "ensemble_causal"]
rows = []
for f in FOLDS:
    c = f["test_cutter"]
    for mname in MODELS:
        rows.append({"test_cutter": c, "model": mname, **metrics(y_all[f["te"]], PRED[c][mname])})
res = pd.DataFrame(rows)
summary = res.groupby("model")[["rmse", "mae", "r2"]].agg(["mean", "std"]).reindex(MODELS)
pivot = res.pivot(index="model", columns="test_cutter", values="rmse").reindex(MODELS)
pivot["mean"] = pivot.mean(1)
print("RMSE（1e-3 mm），行=模型，列=测试刀具")
print(pivot.round(2).to_string())
print("\n汇总 (mean ± std over 3 folds)")
print(summary.round(3).to_string())

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
show = ["cut_index", "lgbm", "cnn_lstm", "ensemble", "ensemble_causal"]
for ax, f in zip(axes, FOLDS):
    c = f["test_cutter"]; x = cut_no[f["te"]]
    ax.plot(x, y_all[f["te"]], "k", lw=2.5, label="true wear")
    for mname in show:
        ax.plot(x, PRED[c][mname], lw=1.1, alpha=.85,
                label=f"{mname} (RMSE {metrics(y_all[f['te']], PRED[c][mname])['rmse']:.1f})")
    ax.set_title(f"test cutter {c} (trained on the other two)"); ax.set_xlabel("cut #"); ax.grid(alpha=.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel(f"flank wear ({TARGET} of 3 flutes, 1e-3 mm)")
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_pred_vs_true.png", dpi=130); plt.show()

fig, ax = plt.subplots(figsize=(12, 4.5))
w = 0.25
for j, c in enumerate(CUTTERS):
    ax.bar(np.arange(len(MODELS)) + (j - 1) * w, pivot[c].values, w, label=f"test {c}")
ax.plot(np.arange(len(MODELS)), pivot["mean"].values, "k_", ms=25, mew=2, label="mean")
ax.set_xticks(np.arange(len(MODELS))); ax.set_xticklabels(MODELS, rotation=20)
ax.set_ylabel("RMSE (1e-3 mm)"); ax.set_title("Leave-one-cutter-out RMSE"); ax.legend(); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_rmse_bar.png", dpi=130); plt.show()

# %% [markdown]
# ## 10. 保存结果与讨论

# %%
pred_rows = []
for f in FOLDS:
    c = f["test_cutter"]
    for i, ii in enumerate(f["te"]):
        pred_rows.append({"cutter": c, "cut": int(cut_no[ii]), "true": float(y_all[ii]),
                          **{m: float(PRED[c][m][i]) for m in MODELS}})
pd.DataFrame(pred_rows).to_csv(OUT_DIR / "predictions.csv", index=False)

TIMING["total_s"] = time.time() - T_START
best_model = pivot.drop(index=["cut_index"])["mean"].idxmin()
results = {
    "dataset": "PHM 2010 Data Challenge (Kaggle: rabahba/phm-data-challenge-2010), cutters c1/c4/c6",
    "target": f"{TARGET} of 3 flute wear (1e-3 mm)",
    "protocol": "leave-one-cutter-out (train on 2 cutters, test on the 3rd); val split inside training cutters only",
    "n_samples": int(len(y_all)), "n_features": int(X_feat.shape[1]), "seq_shape": list(X_seq.shape[1:]),
    "epochs": EPOCHS, "seeds": SEEDS, "device": str(DEVICE),
    "rmse_table": {m: {k: round(float(v), 3) for k, v in pivot.loc[m].items()} for m in MODELS},
    "per_fold": rows,
    "summary": {m: {met: {"mean": round(float(summary.loc[m, (met, "mean")]), 4),
                          "std": round(float(summary.loc[m, (met, "std")]), 4)}
                    for met in ["rmse", "mae", "r2"]} for m in MODELS},
    "best_model_by_mean_rmse": best_model,
    "top_features": {k: round(float(v), 4) for k, v in fi.head(20).items()},
    "timing_s": {k: round(v, 1) for k, v in TIMING.items()},
}
with open(OUT_DIR / "results.json", "w", encoding="utf-8") as fp:
    json.dump(results, fp, ensure_ascii=False, indent=2)

L = []
L.append("===== Tool wear prediction (PHM 2010) — discussion =====")
L.append(f"Target: {TARGET} flank wear of 3 flutes (1e-3 mm). Protocol: leave-one-cutter-out.")
L.append("Mean RMSE over 3 folds: " + ", ".join(f"{m}={pivot.loc[m, 'mean']:.2f}" for m in MODELS))
L.append(f"Best (excluding cut_index): {best_model}; cut_index-only baseline: {pivot.loc['cut_index', 'mean']:.2f}.")
worst = pivot.drop(columns="mean").loc[best_model].idxmax()
L.append(f"Hardest test cutter for the best model: {worst} (RMSE {pivot.loc[best_model, worst]:.2f}).")
if len(fi):
    L.append("Top features: " + ", ".join(fi.head(8).index))
L.append("")
L.append("Honesty notes:")
L.append("- Test cutter labels are only used for final scoring; early stopping uses a val split of training cutters.")
L.append("- Cut index is NOT a model input; the cut_index baseline shows how much is explained by 'time in use' alone.")
L.append("- ensemble weights fixed a priori (equal); ensemble_causal uses only past predictions, no labels.")
L.append("")
L.append("Limitations:")
L.append("- Only 3 labelled cutters, all under the same cutting parameters: fold-to-fold variance is large,")
L.append("  and generalization to other materials / speeds / tools is not shown.")
L.append("- Wear curves differ a lot between cutters (esp. the final rapid-wear stage), so extrapolating")
L.append("  beyond the training range is the main error source.")
L.append("- Sequences are block mean/std compressed (50 kHz -> 1024 steps); fine high-frequency detail is only")
L.append("  kept through the handcrafted spectral / wavelet features.")
L.append("========================================================")
text = "\n".join(L)
print(text)
(OUT_DIR / "discussion.txt").write_text(text + "\n", encoding="utf-8")
print(f"\n总用时 {TIMING['total_s']/60:.1f} 分钟")
for p in sorted(OUT_DIR.glob("*")):
    if p.is_file():
        print(f"  - {p.name} ({p.stat().st_size/1024:.1f} KB)")
