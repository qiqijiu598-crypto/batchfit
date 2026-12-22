const sum = a => a.reduce((s, v) => s + v, 0);
const mean = a => sum(a) / a.length;
const dot = (a, b) => sum(a.map((v, i) => v * b[i]));
const angle = x => x * (Math.PI / 6);
const numeric = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;

export function fitCSV(text, annual) {
  const lines = text.replace(/^\uFEFF/, "").trimEnd().split(/\r?\n/);
  const sep = lines[0].includes("\t") ? "\t" : ",";
  const cells = line => line.split(sep).map(v => v.trim());
  const names = cells(lines.shift());
  if (lines.length > 10000 || names.length > 101) throw Error("size");
  if (lines.length < (annual ? 4 : 3) || names.length < 2 ||
      names.some(n => !n || n.includes('"')) || new Set(names).size !== names.length ||
      names.every(n => numeric.test(n))) throw Error("invalid");
  const rows = lines.map(line => {
    const row = cells(line);
    if (row.length !== names.length || row.some(v => !numeric.test(v) || !Number.isFinite(+v)))
      throw Error("invalid");
    return row.map(Number);
  });
  const x = rows.map(r => r[0]);
  const u = annual ? x.map(t => Math.cos(angle(t))) : x;
  const v = x.map(t => annual ? Math.sin(angle(t)) : 0);
  const mu = mean(u), mv = mean(v);
  const a = u.map(z => z - mu), b = v.map(z => z - mv);
  const aa = dot(a,a), ab = dot(a,b), bb = dot(b,b);
  const det = annual ? aa * bb - ab * ab : aa;
  if (!(det > 0) || (annual && (det <= 1e-12 * aa * bb || Math.min(aa,bb) < 1e-20)))
    throw Error("rank");
  return names.slice(1).map((name, j) => {
    const y = rows.map(r => r[j+1]);
    const my = mean(y), d = y.map(z => z - my);
    const ad = dot(a,d), bd = dot(b,d);
    const c = annual ? (ad * bb - bd * ab) / det : ad / aa;
    const s = annual ? (bd * aa - ad * ab) / det : 0;
    const m = my - c * mu - s * mv;
    const predict = t => annual ? m + c*Math.cos(angle(t)) + s*Math.sin(angle(t)) : m + c*t;
    const residual = x.map((t,i) => y[i] - predict(t));
    const rmse = Math.sqrt(dot(residual,residual)/x.length);
    const values = annual ? [m,c,s,rmse] : [m,c,rmse];
    if (!values.every(Number.isFinite)) throw Error("rank");
    return {name,x,y,predict,values};
  });
}

export function exportCSV(headers, results) {
  return [headers.join(","), ...results.map(({name, values}) => {
    const safe = /^[=+@-]/.test(name) ? "'" + name : name;
    return ['"' + safe.replaceAll('"','""') + '"', ...values].join(",");
  })].join("\r\n");
}
