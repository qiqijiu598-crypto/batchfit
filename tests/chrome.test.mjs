import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fitCSV, exportCSV } from "../chrome/fit.mjs";
import { labels } from "../chrome/labels.mjs";

test("NOAA 1950 matches least squares reference", () => {
  const curves = fitCSV(
    readFileSync(new URL("../chrome/sst.csv", import.meta.url), "utf8"),
    true,
  );
  assert.equal(curves.length, 5);
  assert.ok(Math.abs(curves[0].values[3] - 0.389125145618006) < 1e-10);
});
test("TSV, BOM, CRLF, constant response and safe export", () => {
  const rows = fitCSV(
    "\ufeffx\t=cmd\tflat\r\n1\t3\t2\r\n2\t5\t2\r\n3\t7\t2",
    false,
  );
  assert.deepEqual(
    rows.map((r) => r.values),
    [
      [1, 2, 0],
      [2, 0, 0],
    ],
  );
  assert.ok(exportCSV(["series", "m", "c", "RMSE"], rows).includes("'=cmd"));
});
test("invalid data and rank deficiency", () => {
  for (const text of [
    "x,y\n0,2\n1,\n2,4",
    "x,y\n1,2\n1,3\n1,4",
    "0,1\n1,2\n2,3\n3,4",
  ])
    assert.throws(() => fitCSV(text, false));
  assert.throws(() => fitCSV("x,y\n1,2\n7,5\n13,3\n19,5", true));
});
test("every interface message has eight translations", () => {
  for (const row of Object.values(labels))
    assert.ok(row.length === 8 && row.every(Boolean));
});
import { analyze } from "../chrome/fit.mjs";
test("BIC selects trends, recession and single peaks", () => {
  const csv = ["x,line,recession,peak"];
  for (let x = 0; x <= 40; x++)
    csv.push(
      [
        x,
        2 * x + 1,
        5 + 8 * Math.exp(-x / 7),
        1 + 6 * Math.exp(-0.5 * ((x - 17) / 3) ** 2),
      ].join(","),
    );
  const out = analyze(csv.join("\n"), "auto");
  assert.deepEqual(
    out.map((r) => r.model),
    ["linear", "decay", "gaussian"],
  );
  for (const row of out) assert.ok(row.values[4] < 0.001);
});
