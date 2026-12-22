const sum = (a) => a.reduce((s, v) => s + v, 0);
const mean = (a) => sum(a) / a.length;
const dot = (a, b) => sum(a.map((v, i) => v * b[i]));
const angle = (x) => x * (Math.PI / 6);
const numeric = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;

export function fitCSV(text, annual) {
  const lines = text
    .replace(/^\uFEFF/, "")
    .trimEnd()
    .split(/\r?\n/);
  const sep = lines[0].includes("\t") ? "\t" : ",";
  const cells = (line) => line.split(sep).map((v) => v.trim());
  const names = cells(lines.shift());
  if (lines.length > 10000 || names.length > 101) throw Error("size");
  if (
    lines.length < (annual ? 4 : 3) ||
    names.length < 2 ||
    names.some((n) => !n || n.includes('"')) ||
    new Set(names).size !== names.length ||
    names.every((n) => numeric.test(n))
  )
    throw Error("invalid");
  const rows = lines.map((line) => {
    const row = cells(line);
    if (
      row.length !== names.length ||
      row.some((v) => !numeric.test(v) || !Number.isFinite(+v))
    )
      throw Error("invalid");
    return row.map(Number);
  });
  const x = rows.map((r) => r[0]);
  const u = annual ? x.map((t) => Math.cos(angle(t))) : x;
  const v = x.map((t) => (annual ? Math.sin(angle(t)) : 0));
  const mu = mean(u),
    mv = mean(v);
  const a = u.map((z) => z - mu),
    b = v.map((z) => z - mv);
  const aa = dot(a, a),
    ab = dot(a, b),
    bb = dot(b, b);
  const det = annual ? aa * bb - ab * ab : aa;
  if (
    !(det > 0) ||
    (annual && (det <= 1e-12 * aa * bb || Math.min(aa, bb) < 1e-20))
  )
    throw Error("rank");
  return names.slice(1).map((name, j) => {
    const y = rows.map((r) => r[j + 1]);
    const my = mean(y),
      d = y.map((z) => z - my);
    const ad = dot(a, d),
      bd = dot(b, d);
    const c = annual ? (ad * bb - bd * ab) / det : ad / aa;
    const s = annual ? (bd * aa - ad * ab) / det : 0;
    const m = my - c * mu - s * mv;
    const predict = (t) =>
      annual ? m + c * Math.cos(angle(t)) + s * Math.sin(angle(t)) : m + c * t;
    const residual = x.map((t, i) => y[i] - predict(t));
    const rmse = Math.sqrt(dot(residual, residual) / x.length);
    const values = annual ? [m, c, s, rmse] : [m, c, rmse];
    if (!values.every(Number.isFinite)) throw Error("rank");
    return { name, x, y, predict, values };
  });
}

export function exportCSV(headers, results) {
  return [
    headers.join(","),
    ...results.map(({ name, values, model }) => {
      const safe = /^[=+@-]/.test(name) ? "'" + name : name;
      return [
        '"' + safe.replaceAll('"', '""') + '"',
        ...(model ? [model] : []),
        ...values,
      ].join(",");
    }),
  ].join("\r\n");
}
// Profile out the intercept and amplitude; search the remaining shape parameters.
function search(x, y, kind) {
  const start = Math.min(...x),
    span = Math.max(...x) - start;
  const z = x.map((t) => (t - start) / span);
  const base = mean(y),
    centered = y.map((t) => t - base);
  const peak = kind === "gaussian";
  let best;
  function trial(logWidth, center = 0) {
    if (logWidth < -6 || logWidth > 4 || center < 0 || center > 1) return;
    const w = Math.exp(logWidth);
    const shape = (t) =>
      peak ? Math.exp(-0.5 * ((t - center) / w) ** 2) : Math.exp(-t / w);
    const u = z.map(shape),
      m = mean(u),
      a = u.map((v) => v - m);
    const aa = dot(a, a);
    if (aa < 1e-16) return;
    const c = dot(a, centered) / aa;
    const rss = sum(a.map((v, i) => (centered[i] - v * c) ** 2));
    if (!Number.isFinite(rss) || (best && best.rss <= rss)) return;
    const b = base - c * m;
    const params = peak
      ? [b, c, start + center * span, w * span]
      : [b, c, start, w * span];
    best = {
      logWidth,
      center,
      rss,
      params,
      predict: (t) => b + c * shape((t - start) / span),
    };
  }
  for (let j = -6; j <= 4; j++) {
    if (!peak) trial(j);
    else for (let k = 0; k <= 16; k++) trial(j, k / 16);
  }
  if (!best) throw Error("rank");
  for (let step = 0.5; step > 1e-7; step /= 2) {
    const { logWidth, center } = best;
    for (const i of [-1, 0, 1])
      for (const j of peak ? [-1, 0, 1] : [0])
        trial(logWidth + step * i, center + (step * j) / 16);
  }
  return best;
}

export function analyze(text, mode) {
  if (mode === "annual" || mode === "linear")
    return fitCSV(text, mode === "annual");
  const rows = fitCSV(text, false);
  if (rows.length * rows[0].x.length > 50000) throw Error("limit");
  return rows.map((row) => {
    const { name, x, y } = row,
      n = x.length;
    const options = [];
    function add(model, predict, params, k) {
      const rss = sum(x.map((t, i) => (y[i] - predict(t)) ** 2));
      const rmse = Math.sqrt(rss / n);
      const floor = Number.EPSILON ** 2 * Math.max(dot(y, y) / n, 1e-200);
      const bic = n * Math.log(Math.max(rss / n, floor)) + k * Math.log(n);
      if ([bic, rmse, ...params].every(Number.isFinite))
        options.push({
          name,
          x,
          y,
          predict,
          model,
          values: [...params, rmse, bic],
        });
    }
    if (mode === "auto")
      add("linear", row.predict, [row.values[0], row.values[1], 0, 0], 2);
    for (const kind of ["decay", "gaussian"]) {
      if (mode !== "auto" && mode !== kind) continue;
      const k = kind === "decay" ? 3 : 4;
      if (new Set(x).size <= k) continue;
      const fit = search(x, y, kind);
      add(kind, fit.predict, fit.params, k);
    }
    if (!options.length) throw Error("invalid");
    return options.sort((a, b) => a.values.at(-1) - b.values.at(-1))[0];
  });
}
