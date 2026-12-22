# batchfit

**用浏览器快速检查数据，用 Python 批量拟合曲线。** 从 Excel、CSV 或 TSV 导入多条曲线，比较模型，导出参数和误差。Python 版还支持多峰光谱、共享参数、鲁棒拟合和二维曲面。

[在线体验](https://qiqijiu598-crypto.github.io/batchfit/) · [下载 Chrome 插件](https://github.com/qiqijiu598-crypto/batchfit/releases/download/v1.3.0/batchfit-chrome-0.3.0.zip) · [安装说明](docs/chrome.md) · [English](README.md) · [更新记录](CHANGELOG.md)

**Python 1.3.0  ·  Chrome / 网页版 0.3.0  ·  MIT**

## 1.3 新功能 · 给 GPT 的拟合摘要

[打开在线版](https://qiqijiu598-crypto.github.io/batchfit/) → 选择示例或导入数据 → 拟合 → 展开 **GPT 摘要** → 检查并复制到对话中。摘要包含模型、误差统计和当前曲线的系数。文件名、表头和逐行观测值不会复制。

[插件 ZIP](https://github.com/qiqijiu598-crypto/batchfit/releases/download/v1.3.0/batchfit-plugin-1.3.0.zip) · [使用方法、数据边界和 token 实测](docs/assistant.md)

这是供 ChatGPT 和 Codex 使用的技能插件包，尚未在官方目录上架。只用在线摘要无需安装插件。模拟数据测试中，20 条曲线各 100 点的 CSV 为 10,542 个 token，Python 摘要为 125 个。小表可能变长，摘要也不能替代原始数据复算。

![预览当前曲线的摘要](docs/assets/summary.png)

![切换海温、退水、光谱、标准曲线和污染物衰减示例](docs/assets/curve-lab.gif)

## 先试一个例子

打开在线版，选择年份查看 Niño 1+2 区的月海温和拟合曲线。换成「水文 · 退水」，查看自动推荐的指数衰减模型。网站和插件均在浏览器内计算，支持中、英、日、西、法、德、韩、葡八种语言。

| 使用场景 | 推荐入口 |
|---|---|
| 无需安装，快速查看多条曲线 | 网页版或 Chrome 扩展，支持首张 Excel 工作表和 CSV、TSV |
| 比较直线、指数衰减和高斯单峰 | 浏览器按每列 BIC 推荐，12 个月季节模型需手动选取 |
| 生成论文插图或分析复杂模型 | Python 包和可选交互工作台 |

退水、污染物衰减、化学标准曲线和单峰光谱是模拟案例。真实数据对照采用 NOAA 1950–2010 年海温。61 条年度曲线上，Python batchfit 和逐条 SciPy 拟合的 RMSE 中位数均为 0.401394 °C，均无失败。[复现实验](docs/chrome.md#data-and-reproduction)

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
import batchfit as bf

x = np.arange(12.0)
y = np.stack([2 * x + 1, 3 * x - 2])
print(bf.fit("linear", x, y).summary())
```

## Excel 与论文插图

准备带表头的 data.xlsx，首列为 x，其余列为各条曲线。以下代码导出所有曲线的拟合结果，并为第一条曲线生成 SVG、PDF 和 600 DPI PNG。

```bash
python -m pip install "batchfit[reports] @ https://github.com/qiqijiu598-crypto/batchfit/archive/refs/heads/main.zip"
```

```python
import batchfit as bf

x, y, names = bf.load_excel("data.xlsx")
result = bf.fit("linear", x, y)
bf.save_excel(result, "results.xlsx", names)
for ext in ("svg", "pdf", "png"):
    bf.save_figure(result, x, y, f"curve.{ext}", index=0)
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

## 科研模型与预处理

<img src="docs/assets/models_gallery.svg" alt="batchfit 科研模型展示：ALS基线+Voigt、阻尼振荡、米氏方程、2D高斯PSF" width="100%"/>

<br/>

- 完整文档：[快速上手与光谱预处理（CSV / ROI / ALS 基线扣除）](docs/quickstart.md) · [内置模型数学公式手册](docs/models.md) · [科研生态与扩展指南（PySR / PyMC / JAX / SciPy）](docs/ecosystem.md) · [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)
- 完整科研脚本示例见 [`examples/`](examples/) 目录。

## 学术引用

如果在论文或科研项目中使用了 `batchfit`，可以直接点击仓库右侧栏的 **Cite this repository**（已内置 [`CITATION.cff`](CITATION.cff)）。

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
