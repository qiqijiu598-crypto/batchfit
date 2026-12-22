# batchfit for Chrome · 0.1.0

[English](#english) · [简体中文](#简体中文) · [日本語](#日本語) · [Español](#español)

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

## Models / 模型 / モデル / Modelos

| Model | Equation | Input |
|---|---|---|
| Linear | y = m + c x | ≥ 3 rows, distinct x values |
| Seasonal | y = m + c cos(πx/6) + s sin(πx/6) | ≥ 4 rows, x in months, ≥ 3 distinct phases |

```csv
month,A,B
1,12,20
2,14,18
3,16,16
4,18,14
```

Both models use ordinary least squares in JavaScript, independent of the Python LM engine. RMSE = √(Σ residual² / n). CSV column names stay in English for interoperability. Files are processed in the tab. Only the language preference is saved by the app. No site access or remote scripts are required.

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
