# batchfit for Chrome · 0.3.0

[English](#english) · [简体中文](#简体中文) · [日本語](#日本語) · [Español](#español)

[GPT summary / 摘要使用说明](assistant.md)

## English

Download and unzip the repository. Open `chrome://extensions`, enable Developer mode and click **Load unpacked**. Select the `chrome` folder containing manifest.json. Open batchfit from the extensions menu. Choose a language at the top right.

Try the NOAA demo, switch series, then export the coefficients and RMSE. For your own data, open or paste a CSV or TSV. Choose the model and click **Fit all series**. Each column after x fits independently. Use a unique header per column and complete numeric rows with decimal points. Quoted cells and missing values are unsupported. Limits are 2 MB, 10,000 rows and 100 series.

## 简体中文

下载仓库并解压。打开 `chrome://extensions`，开启「开发者模式」，点击「加载已解压的扩展程序」，选择包含 manifest.json 的 `chrome` 文件夹。从扩展菜单打开 batchfit，右上角可切换语言。

先试 NOAA 示例，切换年份查看拟合图并导出系数和 RMSE。也可以打开或粘贴 CSV、TSV，选择模型后点击「拟合全部曲线」。首列为 x，后面每列单独拟合。表头不能重复，数据要完整，使用小数点，不支持引号或空值。上限为 2 MB、10000 行、100 条曲线。

## 日本語

リポジトリをダウンロードして解凍します。`chrome://extensions` でデベロッパー モードを有効にし、「パッケージ化されていない拡張機能を読み込む」から manifest.json のある `chrome` フォルダーを選択します。拡張機能メニューで batchfit を開き、右上で言語を選びます。

NOAA の例で年を切り替え、係数と RMSE を保存できます。CSV または TSV を開くか貼り付け、モデルを選び「全系列を解析」を押します。先頭列は x、以降は各系列です。見出しは重複不可です。引用符と欠損値には対応していません。上限は 2 MB、1 万行、100 系列です。

## Español

Descarga y descomprime el repositorio. Abre `chrome://extensions`, activa el modo de desarrollador y pulsa **Cargar descomprimida**. Selecciona la carpeta `chrome` que contiene manifest.json. Abre batchfit desde el menú de extensiones y elige el idioma arriba a la derecha.

Prueba el ejemplo de NOAA, cambia de año y exporta los coeficientes y el RMSE. Abre o pega un CSV o TSV, elige el modelo y pulsa **Ajustar todas las series**. La primera columna es x. Cada columna adicional se ajusta por separado. Usa encabezados únicos y punto decimal, sin comillas ni valores ausentes. Límites de 2 MB, 10 000 filas y 100 series.

## Curve Lab 0.3.0

[Launch in your browser](https://qiqijiu598-crypto.github.io/batchfit/) · [Download the Chrome ZIP](https://github.com/qiqijiu598-crypto/batchfit/releases/download/v1.3.0/batchfit-chrome-0.3.0.zip)

English · 简体中文 · 日本語 · Español · Français · Deutsch · 한국어 · Português

For the standalone ZIP, extract it and select the directory containing manifest.json. Switch examples using the drop-down under **Open**. Flow recession, pollutant decay, calibration and spectra are simulated. The NOAA example uses a historical gridded sea surface temperature product.

XLSX reads the first worksheet. Use plain numeric cells, unique column names and no formulas or merged cells. The file limit is 2 MB and the selected uncompressed worksheet XML and metadata must fit within 12 MB. CSV and XLSX exports contain coefficients and RMSE. Nonlinear and automatic fitting accept up to 50,000 response values.

独立安装包解压后直接选择含 manifest.json 的目录。打开按钮下方可切换示例。退水、污染物衰减、标准曲线和光谱均为模拟数据。Excel 仅读取首张工作表，请使用无公式、无合并单元格的数值表。非线性拟合和自动推荐最多处理 5 万个响应值。

## Models / 模型 / モデル / Modelos

| Model | Equation | Input |
|---|---|---|
| Linear | y = m + c x | ≥ 3 rows, distinct x values |
| Seasonal | y = m + c cos(πx/6) + s sin(πx/6) | ≥ 4 rows, x in months, ≥ 3 distinct phases |
| Exponential decay | y = m + c exp(−(x−x₀)/w) | ≥ 4 distinct x, x₀ = min(x) |
| Gaussian | y = m + c exp(−0.5((x−x₀)/w)²) | ≥ 5 distinct x, x₀ in observed range |

```csv
month,A,B
1,12,20
2,14,18
3,16,16
4,18,14
```

The **BIC** option ranks eligible linear, decay and Gaussian fits separately for each series. The seasonal model requires monthly input and is chosen manually. The score is n log(RSS/n) + k log(n), with a numerical floor near zero residuals. The parameter counts are 2, 3 and 4. For linear rows in the combined export, x0 and w are unused placeholders set to zero. Inspect the fit and residuals before interpreting it. A low score alone cannot establish the underlying process.

For nonlinear models, the browser searches positive widths from exp(−6) to exp(4) times the observed span and solves baseline and amplitude by least squares at each step. This approximate search can miss narrow peaks. It differs from Python LM. The 12-month cycle and straight line use ordinary least squares in JavaScript, independent of the Python LM engine. RMSE = √(Σ residual² / n). CSV column names stay in English for interoperability. Files are processed in the tab. Only the language preference is saved by the app. No site access or remote scripts are required.

季节模型的 x 单位为月，周期固定为 12 个月。浏览器版用 JavaScript 最小二乘法独立计算，只保存语言偏好。需要自定义非线性模型时请使用 Python 包。

## Data and reproduction

[NOAA CPC](https://www.cpc.ncep.noaa.gov/data/indices/) Niño 1+2 monthly sea surface temperature (°C), ERSST.v3b, via [statsmodels elnino](https://www.statsmodels.org/stable/datasets/generated/elnino.html). The demo includes 1950–1954. The Python benchmark checks this extract and fits each complete year from 1950 through 2010 with the same seasonal equation.

From the repository root, with Python and Node.js 20+ installed:

```sh
python -m pip install -e ".[bench]" statsmodels
python benchmarks/bench_sst.py
node --test tests/chrome.test.mjs
```

One Windows run (Python 3.13, NumPy 2.3.5, SciPy 1.16.3). Median time over seven calls after one warm-up, excluding data loading. Both use initial coefficients (22, 0, 0) and their own default stopping rules. Failures include non-convergence or non-finite RMSE.

| Method | Time for 61 series | Median RMSE (°C) | Failures |
|---|---:|---:|---:|
| Python batchfit | 1.936 ms | 0.401394 | 0/61 |
| SciPy curve_fit loop | 14.282 ms | 0.401394 | 0/61 |

The largest paired RMSE difference was below 1e-12 °C. Timing varies by machine. This small linear-in-coefficients example checks agreement on observed data. It does not measure browser speed or establish performance on general nonlinear models.
