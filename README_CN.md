<div align="center">

# 📈 batchfit

**纯 NumPy 向量化批量 Levenberg-Marquardt 非线性拟合引擎 + 开源版 MATLAB `cftool` 交互工作台**

[![CI](https://github.com/qiqijiu598-crypto/batchfit/actions/workflows/ci.yml/badge.svg)](https://github.com/qiqijiu598-crypto/batchfit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.1.0-6366F1.svg)](https://github.com/qiqijiu598-crypto/batchfit/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![NumPy Only Core](https://img.shields.io/badge/core_deps-NumPy_only-013243.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)

[English](README.md) | **简体中文**

<br/>

<img src="docs/assets/hero_showcase.svg" alt="batchfit 功能与性能展示" width="100%"/>

</div>

**[Chrome 扩展安装与实测](docs/chrome.md)** — 支持中、英、日、西四种语言，离线批量拟合 CSV，可查看 NOAA 海温示例并导出系数。对 61 条年度海温曲线，Python batchfit 与 SciPy 的 RMSE 中位数均为 0.401394 °C，均无失败。

---

## 为什么做 `batchfit`？

科研和工程里做曲线/曲面拟合，长期存在两个痛点：
1. **批量拟合太慢且脆弱**：处理高光谱、拉曼/XPS/XRD、荧光寿命成像（FLIM）、显微 PSF 光斑时，用 `for i in range(B): scipy.optimize.curve_fit(...)` 逐条循环开销极高，且只要有一条曲线含 NaN 或奇异矩阵就可能中断整个循环。
2. **Python 缺少轻量级 MATLAB `cftool` 替代品**：想点点鼠标试几个模型、看残差分布、比对 AIC/BIC、再一键导出可复现 Python 代码，往往不得不每次重手写一堆样板脚本。

**`batchfit` 用一个极简仓库同时解决这两个问题**（底层核心仅依赖 `numpy`，交互 UI 作为可选 `[ui]` 扩展）：

| 能力对比 | `batchfit` | `scipy.curve_fit` | `lmfit` | MATLAB `cftool` |
|---|:---:|:---:|:---:|:---:|
| 向量化**批量** LM（一次拟合万级曲线） | ✅ | ❌（Python 循环） | ❌（Python 循环） | ❌ |
| **抗离群点鲁棒损失**（`cauchy` / `huber` / `soft_l1`） | ✅（批量） | ❌ | ⚠️（仅单条） | ✅（仅单条） |
| **多起点全局寻优**（`n_starts=K` 并行防局部最优） | ✅ | ❌ | ❌ | ❌ |
| **2D 曲面 & 批量 PSF 图像拟合**（`fit_surface`） | ✅（批量） | ⚠️（需手写） | ⚠️（需手写） | ✅（仅单张） |
| **一键自动选型**（`batchfit.compare` 按 BIC/AIC 排序） | ✅ | ❌ | ❌ | ⚠️（手动） |
| 内置 **Voigt 峰 / 多峰叠加** 解析雅可比 + 自动初值 | ✅ | ❌ | ✅ | ⚠️（部分） |
| 类 `cftool` **网页交互界面 + 一键导出代码** | ✅（`batchfit ui`） | ❌ | ❌ | ✅（付费） |
| 核心依赖 | **仅 NumPy** | NumPy + SciPy | NumPy + SciPy + 4 | 商业授权 |

---

## 安装

```bash
# 核心批量拟合引擎（仅依赖 NumPy）
python -m pip install "batchfit @ https://github.com/qiqijiu598-crypto/batchfit/archive/refs/heads/main.zip"

# 含类 MATLAB cftool 交互式网页工作台（Streamlit + Plotly）
python -m pip install "batchfit[ui] @ https://github.com/qiqijiu598-crypto/batchfit/archive/refs/heads/main.zip"

# 可选 PyTorch CPU/CUDA 加速后端
python -m pip install "batchfit[torch] @ https://github.com/qiqijiu598-crypto/batchfit/archive/refs/heads/main.zip"
```

源码安装：
```bash
git clone https://github.com/qiqijiu598-crypto/batchfit.git
cd batchfit
pip install -e ".[dev,ui]"
```

---

## 30 秒上手

```python
import numpy as np
import batchfit

# 1. 一次拟合 5,000 条带噪高斯光谱（纯 NumPy CPU 约 280 ms，~18,000 curves/s）
res = batchfit.fit("gaussian", x, y_batch)
print(res.summary())

# 2. 抗宇宙射线尖峰/离群点的鲁棒批量拟合
res_robust = batchfit.fit("gaussian", x, y_spiked, loss="cauchy", f_scale=0.3)

# 3. 并行多起点寻优（防止阻尼振荡、多峰等陷入局部最优）
res_global = batchfit.fit("damped_sine", x, y_osc, n_starts=8)

# 4. 自动比对多个模型并按 BIC 选出最优模型
cmp = batchfit.compare(x, y_1d, models=["gaussian", "lorentzian", "voigt", "poly4"])
print(cmp.summary())

# 5. 重叠双峰 / Voigt 峰自动分解 + 批量 2D 曲面/PSF 拟合
res_peaks = batchfit.fit("gaussian2", x, y_spectrum)
res_2d = batchfit.fit_surface("gaussian2d", gx, gy, z_images)  # 支持单张 (H, W) 或批量 (B, H, W)

# 6. 一键导出独立可复现 Python 脚本（对标 MATLAB cftool Generate Code）
print(res_peaks.to_code())
```

启动交互式网页工作台：
```bash
batchfit ui
```

---

## 实测性能（纯 NumPy CPU vs `scipy.optimize.curve_fit`）

| 批量大小 (B) | 每条点数 (N) | `batchfit` (ms) | `scipy.curve_fit` 循环 (ms) | 加速比 | 吞吐量 (curves/s) | Median $R^2$ |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 100 | 6.4 | 15.5 | **2.4x** | 15,725 | 0.99429 |
| 1,000 | 100 | 55.8 | 146.7 | **2.6x** | 17,934 | 0.99471 |
| 5,000 | 100 | 280.9 | 747.8 | **2.7x** | 17,798 | 0.99452 |

## 科研模型与预处理全家桶

<img src="docs/assets/models_gallery.svg" alt="batchfit 科研模型展示：ALS基线+Voigt、阻尼振荡、米氏方程、2D高斯PSF" width="100%"/>

<br/>

- 完整文档：[快速上手与光谱预处理（CSV / ROI / ALS 基线扣除）](docs/quickstart.md) · [内置模型数学公式手册](docs/models.md) · [科研生态与扩展指南（PySR / PyMC / JAX / SciPy）](docs/ecosystem.md) · [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)
- 完整科研脚本示例见 [`examples/`](examples/) 目录。

## 学术引用

如果在论文或科研项目中使用了 `batchfit`，可以直接点击仓库右侧栏的 **Cite this repository**（已内置 [`CITATION.cff`](CITATION.cff)）。

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
