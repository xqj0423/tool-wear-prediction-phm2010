# src

两个脚本与 notebooks 中的同名实验逻辑完全一致（notebook 由脚本按 `# %%` 分隔转换而来），可在本地直接运行：

| 脚本 | 对应 Notebook |
|------|---------------|
| `phm2010_v1_baseline.py` | `notebooks/01_baseline.ipynb` |
| `phm2010_v2_optimized.py` | `notebooks/02_optimized.ipynb` |

```bash
# 数据目录需包含 c1/c1_wear.csv、c1/c1/c_1_001.csv … （与 Kaggle 数据集 rabahba/phm-data-challenge-2010 结构相同）
PHM_ROOT=/path/to/phm2010 python phm2010_v2_optimized.py
# 快速冒烟
PHM_ROOT=/path/to/phm2010 EPOCHS=2 SEEDS=1 GRU_EPOCHS=15 GRU_SEEDS=2 python phm2010_v2_optimized.py
```

产物写入 `./outputs/`（Kaggle 上为 `/kaggle/working/`）。特征缓存 `phm2010_cache_*.npz` 会自动复用。
