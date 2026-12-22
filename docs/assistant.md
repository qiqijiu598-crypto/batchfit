# Compact summaries · GPT 摘要

[Curve Lab](https://qiqijiu598-crypto.github.io/batchfit/) · [Plugin ZIP](https://github.com/qiqijiu598-crypto/batchfit/releases/download/v1.3.0/batchfit-plugin-1.3.0.zip)

## 使用方法

在网页或 Chrome 0.3.0 中完成拟合后，选中想讨论的曲线，展开「GPT 摘要」，核对内容后复制。可附上问题“请解释当前曲线的参数和误差，并指出还需要哪些数据才能判断模型是否合适”。建议补充 x、y 的单位。不要用摘要替代原始数据进行复算或残差诊断。

网页端按当前模型给出误差最大的三列和选中曲线的系数。Python 端报告收敛且数值有效的拟合、失败数量、误差中位数和误差最大的几条有效曲线。编号均从第一列响应值开始，x 不计入。量纲不同时，不能仅凭 RMSE 大小比较不同指标。

## Local Python

From the repository root with Python 3.10 or later:

```sh
python -m pip install -e .
batchfit summary data.csv --model linear --limit 3
```

Choose linear, gaussian or exponential explicitly. The first row must contain a text x label and response labels. Use complete finite numeric CSV or TSV data, ≤ 16 MB, ≤ 1,000 series and ≤ 1 million numeric cells. The default limit is 3. Use 0 for aggregates only and up to 10 for more examples. Failure counts include non-convergence and nonfinite coefficients or RMSE. Reported numbers use six significant digits. Convergence alone does not establish identifiability.

```python
import batchfit as bf
print(bf.summarize_file("data.csv", model="linear", limit=0))
# For an existing result from bf.fit, use bf.compact_summary(result).
```

The browser reports the selected curve, model counts and the highest RMSE values. It uses its own solver. It has no Python convergence flags. Browser linear coefficients follow y = m + c x, Python uses y = a x + b.

## Token benchmark

Install tiktoken and run `python benchmarks/bench_tokens.py`. The script uses a seeded synthetic linear dataset with five decimal places and the o200k_base tokenizer. It counts only a CSV pasted as text versus the default Python summary.

| Series × points | CSV tokens | JSON tokens | Change |
|---|---:|---:|---:|
| 1 × 5 | 54 | 86 | +59.26% |
| 20 × 100 | 10,542 | 125 | −98.81% |
| 100 × 200 | 101,202 | 124 | −99.88% |

These lossy summaries answer different questions from raw observations. File uploads, tool instructions, model reasoning, generated answers, subscription quotas and costs are outside this comparison.

## Privacy

The browser calculates locally. Clicking Copy writes the preview to your clipboard. The app does not send it to a model. Inspect it before sharing, as even coefficients may be sensitive. Local CLI computations make no network requests. The file runner excludes source headers and paths from successful JSON output. If using the general Python API with custom models, review the model and parameter names too.

In ChatGPT or Codex, files you provide are handled by that host and its execution environment. The plugin itself has no remote server, analytics or data storage. Its script reads the selected file and writes a summary to standard output. A hosted environment may process the original file. For data that must stay on your device, use local computation and share only approved results.

## Plugin package

This is a skills-only package for hosts supporting Python 3.10+ and NumPy. No MCP server, API key or external data service is needed. Build with `python tools/build_plugin.py` in a checkout. It includes the solver sources, icon, license, skill and manifest, then tests a temporary extraction. To test the extracted ZIP from its root:

```sh
python skills/summarize-batch-fits/scripts/fit_summary.py data.csv --model linear
```

The package is separate from the Chrome extension. A GitHub release does not publish it to the OpenAI directory. The publisher must use the [OpenAI portal](https://platform.openai.com/plugins), choose **Skills only**, upload the plugin ZIP and complete review and publication. See the [official submission guide](https://developers.openai.com/plugins/deploy/submission).

Suggested check: fit a CSV with header x,A and rows (0,1), (1,3), (2,5), (3,7). Verify slope 2, intercept 1 and one valid series. Ask for an unspecified model to check clarification. A table with a missing value should produce an error without echoing the data.
