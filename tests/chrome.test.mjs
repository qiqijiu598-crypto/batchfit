import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {fitCSV,exportCSV} from "../chrome/fit.mjs";
import {labels} from "../chrome/labels.mjs";

test("NOAA 1950 matches least squares reference", () => {
  const curves = fitCSV(readFileSync(new URL("../chrome/sst.csv",import.meta.url),"utf8"),true);
  assert.equal(curves.length,5);
  assert.ok(Math.abs(curves[0].values[3]-0.389125145618006)<1e-10);
});
test("TSV, BOM, CRLF, constant response and safe export", () => {
  const rows = fitCSV("\ufeffx\t=cmd\tflat\r\n1\t3\t2\r\n2\t5\t2\r\n3\t7\t2",false);
  assert.deepEqual(rows.map(r=>r.values),[[1,2,0],[2,0,0]]);
  assert.ok(exportCSV(["series","m","c","RMSE"],rows).includes("'=cmd"));
});
test("invalid data and rank deficiency", () => {
  for (const text of ["x,y\n0,2\n1,\n2,4","x,y\n1,2\n1,3\n1,4","0,1\n1,2\n2,3\n3,4"])
    assert.throws(()=>fitCSV(text,false));
  assert.throws(()=>fitCSV("x,y\n1,2\n7,5\n13,3\n19,5",true));
});
test("every interface message has four translations", () => {
  for (const row of Object.values(labels)) assert.ok(row.length===4 && row.every(Boolean));
});
