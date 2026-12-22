import { brief } from "./brief.mjs";
import { readSheet, workbook } from "./excel.mjs";
import { analyze, exportCSV } from "./fit.mjs";
import { labels } from "./labels.mjs";

const $ = (id) => document.getElementById(id);
const lang = $("lang"),
  data = $("data"),
  model = $("model"),
  series = $("series");
let results,
  headers,
  error,
  revision = 0;
const t = (key) => labels[key][lang.selectedIndex];
function translate() {
  document.documentElement.lang = lang.value;
  document
    .querySelectorAll("[data-t]")
    .forEach((el) => (el.textContent = t(el.dataset.t)));
  $("error").textContent = error ? t(error) : "";
  if (results) {
    document.querySelector("th").textContent = t("series");
    draw();
  }
}
lang.value =
  localStorage.language ||
  (["zh", "es", "ja", "fr", "de", "ko", "pt"].includes(
    navigator.language.slice(0, 2),
  )
    ? navigator.language.slice(0, 2)
    : "en");
lang.onchange = () => {
  localStorage.language = lang.value;
  translate();
};
translate();

function clear(key) {
  revision++;
  results = null;
  $("preview").value = "";
  $("feedback").textContent = "";
  $("results").hidden = true;
  error = key;
  $("error").textContent = key ? t(key) : "";
}
data.oninput = () => {
  $("sample").selectedIndex = -1;
  clear();
};
model.onchange = () => run();

function draw() {
  const { x, y, predict, model: kind } = results[series.selectedIndex];
  const key = kind || model.value;
  const formula = {
    annual: "m + c cos(πx/6) + s sin(πx/6)",
    linear: "m + c x",
    decay: "m + c exp(−(x−x₀)/w)",
    gaussian: "m + c exp(−½((x−x₀)/w)²)",
  };
  $("feedback").textContent = "";
  $("preview").value = brief(
    results,
    model.value,
    series.selectedIndex,
    formula[key],
  );
  $("formula").textContent = t(key) + "   ·   y = " + formula[key];
  document
    .querySelectorAll("tbody tr")
    .forEach((row, i) =>
      row.classList.toggle("active", i === series.selectedIndex),
    );
  const ctx = $("plot").getContext("2d");
  ctx.clearRect(0, 0, 1200, 560);
  const left = Math.min(...x),
    right = Math.max(...x);
  const grid = Array.from(
    { length: 1001 },
    (_, i) => left + ((right - left) * i) / 1000,
  );
  const fit = grid.map(predict);
  const low = Math.min(...y, ...fit),
    high = Math.max(...y, ...fit);
  const X = (v) => 140 + (980 * (v - left)) / (right - left);
  const Y = (v) =>
    high === low ? 260 : 490 - (450 * (v - low)) / (high - low);
  ctx.font = "22px system-ui";
  ctx.fillStyle = "#526980";
  for (let i = 0; i <= 5; i++) {
    const h = 490 - i * 90;
    ctx.textAlign = "right";
    ctx.fillText(
      (low + ((high - low) * i) / 5).toPrecision(4),
      124,
      h + 6,
      118,
    );
    ctx.textAlign = "center";
    ctx.fillText(
      (left + ((right - left) * i) / 5).toPrecision(4),
      140 + i * 196,
      536,
      145,
    );
    ctx.fillStyle = "#dae6ee";
    ctx.fillRect(140, h, 980, 2);
    ctx.fillStyle = "#526980";
  }
  ctx.lineWidth = 5;
  ctx.strokeStyle = "#008579";
  ctx.beginPath();
  grid.forEach((v, i) => ctx.lineTo(X(v), Y(fit[i])));
  ctx.stroke();
  ctx.fillStyle = "#2959ba";
  x.forEach((v, i) => {
    ctx.beginPath();
    ctx.arc(X(v), Y(y[i]), 7, 0, 2 * Math.PI);
    ctx.fill();
  });
}
series.onchange = draw;

function row(parent, tag, values) {
  const tr = document.createElement("tr");
  for (const value of values) {
    const cell = document.createElement(tag);
    cell.textContent = value;
    tr.append(cell);
  }
  parent.append(tr);
}
function run() {
  clear();
  const annual = model.value === "annual";
  if (new Blob([data.value]).size > 2000000) return clear("size");
  try {
    results = analyze(data.value, model.value);
  } catch (e) {
    return clear(
      ["rank", "size", "limit"].includes(e.message) ? e.message : "invalid",
    );
  }
  $("formula").textContent = annual
    ? "y = m + c cos(πx/6) + s sin(πx/6)"
    : "y = m + c x";
  headers = annual
    ? ["series", "m", "c", "s", "RMSE"]
    : ["series", "m", "c", "RMSE"];
  if (results[0].model)
    headers = ["series", "model", "m", "c", "x0", "w", "RMSE", "BIC"];
  const head = document.querySelector("thead"),
    body = document.querySelector("tbody");
  head.replaceChildren();
  body.replaceChildren();
  row(head, "th", [t("series"), ...headers.slice(1)]);
  series.replaceChildren();
  results.forEach(({ name, values, model: kind }) => {
    series.add(new Option(name));
    row(body, "td", [
      name,
      ...(kind ? [kind] : []),
      ...values.map((v) => +v.toPrecision(6)),
    ]);
  });
  $("results").hidden = false;
  draw();
}
$("run").onclick = run;
$("copy").onclick = async () => {
  const text = $("preview").value;
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    if (text === $("preview").value) $("feedback").textContent = t("copied");
  } catch {
    $("preview").select();
    $("feedback").textContent = t("manual");
  }
};
$("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob(["\uFEFF", exportCSV(headers, results)], { type: "text/csv" }),
  );
  link.download = "batchfit.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};
async function load(file) {
  clear();
  data.value = "";
  const current = revision;
  if (file?.size > 2000000) return clear("size");
  try {
    const text = file
      ? /\.xlsx$/i.test(file.name)
        ? await readSheet(file)
        : await file.text()
      : await (await fetch("sst.csv")).text();
    if (revision !== current) return;
    if (!file) model.value = "annual";
    else model.value = "auto";
    data.value = text;
    run();
  } catch (e) {
    if (revision === current) clear(e.message === "size" ? "size" : "invalid");
  }
}
$("file").onchange = (event) => {
  const file = event.target.files[0];
  if (file) {
    $("sample").selectedIndex = -1;
    load(file);
  }
  event.target.value = "";
};
$("xlsx").onclick = () => {
  const rows = results.map(({ name, model, values }) => [
    name,
    ...(model ? [model] : []),
    ...values,
  ]);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([workbook([headers, ...rows])]));
  link.download = "batchfit.xlsx";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};
$("demo").onclick = () => {
  $("sample").value = "sst";
  load();
};
$("sample").onchange = () => {
  const key = $("sample").value;
  if (key === "sst") return load();
  const examples = {
    hydro: [
      "day,Flow_A,Flow_B",
      (x) => [x, 4 + 76 * Math.exp(-x / 6), 7 + 51 * Math.exp(-x / 10)],
    ],
    env: ["hour,Concentration", (x) => [x, 0.12 + 8 * Math.exp(-x / 5)]],
    chem: ["mg_L,Absorbance", (x) => [x / 10, 0.02 + (0.13 * x) / 10]],
    spec: [
      "nm,Peak_A,Peak_B",
      (x) => [
        500 + x,
        0.1 + Math.exp(-0.5 * ((x - 19) / 4) ** 2),
        0.12 + 0.6 * Math.exp(-0.5 * ((x - 24) / 3) ** 2),
      ],
    ],
  };
  const [header, f] = examples[key];
  data.value = [
    header,
    ...Array.from({ length: 41 }, (_, x) =>
      f(x)
        .map((v, j) => (j ? (v + 0.002 * Math.sin(x * 7)).toFixed(6) : v))
        .join(","),
    ),
  ].join("\n");
  model.value = "auto";
  run();
};
load();
