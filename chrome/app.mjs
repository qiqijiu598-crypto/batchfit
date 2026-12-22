import {fitCSV, exportCSV} from "./fit.mjs";
import {labels} from "./labels.mjs";

const $ = id => document.getElementById(id);
const lang = $("lang"), data = $("data"), model = $("model"), series = $("series");
let results, headers, error, revision = 0;
const t = key => labels[key][lang.selectedIndex];
function translate() {
  document.documentElement.lang = lang.value;
  document.querySelectorAll("[data-t]").forEach(el => el.textContent = t(el.dataset.t));
  $("error").textContent = error ? t(error) : "";
  if (results) document.querySelector("th").textContent = t("series");
}
lang.value = localStorage.language || (["zh","es","ja"].includes(navigator.language.slice(0,2)) ?
  navigator.language.slice(0,2) : "en");
lang.onchange = () => { localStorage.language = lang.value; translate(); };
translate();

function clear(key) {
  revision++;
  results = null;
  $("results").hidden = true;
  error = key;
  $("error").textContent = key ? t(key) : "";
}
data.oninput = model.onchange = () => clear();

function draw() {
  const {x,y,predict} = results[series.selectedIndex];
  document.querySelectorAll("tbody tr").forEach((row,i) =>
    row.classList.toggle("active", i === series.selectedIndex));
  const ctx = $("plot").getContext("2d");
  ctx.clearRect(0,0,1200,560);
  const left = Math.min(...x), right = Math.max(...x);
  const grid = Array.from({length:1001}, (_,i) => left+(right-left)*i/1000);
  const fit = grid.map(predict);
  const low = Math.min(...y,...fit), high = Math.max(...y,...fit);
  const X = v => 140 + 980*(v-left)/(right-left);
  const Y = v => high === low ? 260 : 490 - 450*(v-low)/(high-low);
  ctx.font = "22px system-ui";
  ctx.fillStyle = "#526980";
  for (let i=0;i<=5;i++) {
    const h = 490-i*90;
    ctx.textAlign = "right";
    ctx.fillText((low+(high-low)*i/5).toPrecision(4),124,h+6,118);
    ctx.textAlign = "center";
    ctx.fillText((left+(right-left)*i/5).toPrecision(4),140+i*196,536,145);
    ctx.fillStyle = "#dae6ee";
    ctx.fillRect(140,h,980,2);
    ctx.fillStyle = "#526980";
  }
  ctx.lineWidth = 5;
  ctx.strokeStyle = "#008579";
  ctx.beginPath();
  grid.forEach((v,i) => ctx.lineTo(X(v),Y(fit[i])));
  ctx.stroke();
  ctx.fillStyle = "#2959ba";
  x.forEach((v,i) => {
    ctx.beginPath();
    ctx.arc(X(v),Y(y[i]),7,0,2*Math.PI);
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
    results = fitCSV(data.value,annual);
  } catch (e) {
    return clear(["rank","size"].includes(e.message) ? e.message : "invalid");
  }
  $("formula").textContent = annual ? "y = m + c cos(πx/6) + s sin(πx/6)" : "y = m + c x";
  headers = annual ? ["series","m","c","s","RMSE"] : ["series","m","c","RMSE"];
  const head = document.querySelector("thead"), body = document.querySelector("tbody");
  head.replaceChildren();
  body.replaceChildren();
  row(head,"th",[t("series"),...headers.slice(1)]);
  series.replaceChildren();
  results.forEach(({name,values}) => {
    series.add(new Option(name));
    row(body,"td",[name,...values.map(v => +v.toPrecision(6))]);
  });
  $("results").hidden = false;
  draw();
}
$("run").onclick = run;
$("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(["\uFEFF",exportCSV(headers,results)],{type:"text/csv"}));
  link.download = "batchfit.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),10000);
};
async function load(file) {
  clear();
  data.value = "";
  const current = revision;
  if (file?.size > 2000000) return clear("size");
  try {
    const text = file ? await file.text() : await (await fetch("sst.csv")).text();
    if (revision !== current) return;
    if (!file) model.value = "annual";
    data.value = text;
    run();
  } catch {
    if (revision === current) clear("invalid");
  }
}
$("file").onchange = event => {
  const file = event.target.files[0];
  if (file) load(file);
  event.target.value = "";
};
$("demo").onclick = () => load();
load();
