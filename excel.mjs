import { unzipSync, zipSync, strToU8, strFromU8 } from "./zip.mjs";
const ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const rel =
  "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const xml = (v) =>
  String(v)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
export function workbook(rows) {
  const files = {};
  const put = (name, body) =>
    (files[name] = strToU8('<?xml version="1.0" encoding="UTF-8"?>' + body));
  const link = (type, target) =>
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="' +
    rel +
    "/" +
    type +
    '" Target="' +
    target +
    '"/></Relationships>';
  put(
    "[Content_Types].xml",
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
  );
  put("_rels/.rels", link("officeDocument", "xl/workbook.xml"));
  put("xl/_rels/workbook.xml.rels", link("worksheet", "worksheets/sheet1.xml"));
  put(
    "xl/workbook.xml",
    '<workbook xmlns="' +
      ns +
      '" xmlns:r="' +
      rel +
      '"><sheets><sheet name="Fits" sheetId="1" r:id="rId1"/></sheets></workbook>',
  );
  put(
    "xl/worksheets/sheet1.xml",
    '<worksheet xmlns="' +
      ns +
      '"><sheetData>' +
      rows
        .map(
          (row, i) =>
            '<row r="' +
            (i + 1) +
            '">' +
            row
              .map(
                (v, j) =>
                  '<c r="' +
                  String.fromCharCode(65 + j) +
                  (i + 1) +
                  '" ' +
                  (typeof v === "number"
                    ? 't="n"><v>' + v + "</v>"
                    : 't="inlineStr"><is><t>' + xml(v) + "</t></is>") +
                  "</c>",
              )
              .join("") +
            "</row>",
        )
        .join("") +
      "</sheetData></worksheet>",
  );
  return zipSync(files);
}
export async function readSheet(file) {
  let total = 0;
  const files = unzipSync(new Uint8Array(await file.arrayBuffer()), {
    filter: (f) => {
      if (
        f.name !== "xl/_rels/workbook.xml.rels" &&
        !/^xl\/(sharedStrings|workbook|worksheets\/sheet\d+)\.xml$/.test(f.name)
      )
        return false;
      if ((total += f.originalSize) > 12000000) throw Error("size");
      return true;
    },
  });
  function parse(path) {
    const raw = strFromU8(files[path]);
    if (/<!DOCTYPE/i.test(raw)) throw Error();
    const doc = new DOMParser().parseFromString(raw, "application/xml");
    if (doc.querySelector("parsererror")) throw Error();
    return doc;
  }
  const id = parse("xl/workbook.xml")
    .querySelector("sheet")
    .getAttributeNS(rel, "id");
  const target = Array.from(
    parse("xl/_rels/workbook.xml.rels").querySelectorAll("Relationship"),
  )
    .find((n) => n.getAttribute("Id") === id)
    .getAttribute("Target");
  const sheet = parse(
    target.startsWith("/") ? target.slice(1) : "xl/" + target,
  );
  const strings = files["xl/sharedStrings.xml"]
    ? Array.from(
        parse("xl/sharedStrings.xml").querySelectorAll("si"),
        (s) => s.textContent,
      )
    : [];
  const rows = [];
  for (const row of sheet.querySelectorAll("sheetData row")) {
    const cells = [];
    for (const cell of row.querySelectorAll("c")) {
      if (cell.querySelector("f")) throw Error();
      const value = cell.querySelector("v,is")?.textContent;
      if (value === undefined) continue;
      const col = cell.getAttribute("r").match(/^[A-Z]+/)[0];
      const index = [...col].reduce((n, c) => n * 26 + c.charCodeAt(0) - 64, 0);
      if (index > 101) throw Error();
      const type = cell.getAttribute("t") || "n";
      if (!["n", "s", "inlineStr", "str"].includes(type)) throw Error();
      const v = type === "s" ? strings[+value] : value;
      if (!v || /[\t\r\n]/.test(v)) throw Error();
      cells[index - 1] = v;
    }
    if (cells.length) rows.push(cells.join("\t"));
  }
  return rows.join("\n");
}
