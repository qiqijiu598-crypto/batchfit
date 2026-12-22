export function brief(results, mode, selected, formula) {
  const round = (v) => Number(v.toPrecision(6));
  const counts = {};
  const rows = results
    .map(({ values, model }, i) => {
      const key = model || mode;
      counts[key] = (counts[key] || 0) + 1;
      return [i + 1, key, values.at(model ? -2 : -1)];
    })
    .sort((a, b) => b[2] - a[2]);
  const mid = Math.floor(rows.length / 2);
  const median =
    rows.length % 2 ? rows[mid][2] : rows[mid - 1][2] / 2 + rows[mid][2] / 2;
  const { values, model, x } = results[selected];
  const key = model || mode;
  const names = {
    linear: ["m", "c"],
    annual: ["m", "c", "s"],
    decay: ["m", "c", "x0", "w"],
    gaussian: ["m", "c", "x0", "w"],
  }[key];
  return JSON.stringify({
    series: rows.length,
    points_per_series: x.length,
    selection: mode === "auto" ? "lowest BIC" : mode,
    model_counts: counts,
    median_rmse: round(median),
    largest_rmse_id1_model_error: rows
      .slice(0, 3)
      .map(([i, k, v]) => [i, k, round(v)]),
    selected: {
      id1: selected + 1,
      model: key,
      formula,
      coefficients: Object.fromEntries(
        names.map((name, i) => [name, round(values[i])]),
      ),
      rmse: round(values.at(model ? -2 : -1)),
    },
  });
}
