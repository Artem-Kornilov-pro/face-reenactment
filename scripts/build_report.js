// Minimal markdown -> docx converter for the report.
// Supports: # / ## / ### headings, paragraphs, "- " bullets, "1. " numbered items,
// | tables | (first row = header), ![caption](path){width_cm}, **bold**, `code`, page break "\pagebreak".
// usage: npm install docx && node scripts/build_report.js report/report.md report/report.docx
//        soffice --headless --convert-to pdf --outdir report report/report.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType,
  AlignmentType, ImageRun, BorderStyle, LevelFormat, ShadingType, PageBreak, Footer, PageNumber,
} = require("docx");

const [, , src, out] = process.argv;
const baseDir = path.dirname(path.resolve(src));
const lines = fs.readFileSync(src, "utf8").split("\n");

const FONT = "Times New Roman";
const PAGE_W = 11906, MARG_L = 1701, MARG_R = 850; // A4, 30 mm / 15 mm
const TEXT_W = PAGE_W - MARG_L - MARG_R;

function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: "Courier New", size: (base.size || 24) - 2, ...base, ...{ font: "Courier New" } }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

function pngSize(buf) {
  return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(rows) {
  const cells = rows.map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const ncol = cells[0].length;
  const weights = cells[0].map((_, j) => Math.max(...cells.map((r) => Math.min((r[j] || "").length, 40)), 4));
  const sum = weights.reduce((a, b) => a + b, 0);
  const widths = weights.map((w) => Math.floor((w / sum) * TEXT_W));
  widths[ncol - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: TEXT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: cells.map((r, i) => new TableRow({
      tableHeader: i === 0,
      children: r.map((c, j) => new TableCell({
        borders,
        width: { size: widths[j], type: WidthType.DXA },
        shading: i === 0 ? { fill: "EDEDED", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 40, bottom: 40, left: 80, right: 80 },
        children: [new Paragraph({ spacing: { line: 240, before: 0, after: 0 },
          children: runs(c, { size: 20, font: FONT, bold: i === 0 }) })],
      })),
    })),
  });
}

const body = [];
let para = [], tbl = [];
let figNo = 0;
const flushPara = () => {
  if (para.length) {
    body.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 709 },
      children: runs(para.join(" ")) }));
    para = [];
  }
};
const flushTbl = () => {
  if (tbl.length) {
    body.push(table(tbl.filter((r) => !/^\|\s*-{2,}/.test(r))));
    body.push(new Paragraph({ spacing: { after: 60 }, children: [] }));
    tbl = [];
  }
};

for (const raw of lines) {
  const l = raw.trimEnd();
  if (l.startsWith("|")) { flushPara(); tbl.push(l); continue; } else flushTbl();
  if (!l.trim()) { flushPara(); continue; }
  if (l === "\\pagebreak") { flushPara(); body.push(new Paragraph({ children: [new PageBreak()] })); continue; }
  let m;
  if ((m = l.match(/^(#{1,3}) (.*)$/))) {
    flushPara();
    const lvl = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][m[1].length - 1];
    body.push(new Paragraph({ heading: lvl, children: runs(m[2]) }));
    continue;
  }
  if ((m = l.match(/^!\[(.*)\]\((.*)\)(\{([\d.]+)\})?$/))) {
    flushPara();
    const buf = fs.readFileSync(path.resolve(baseDir, m[2]));
    const { w, h } = pngSize(buf);
    const wcm = m[4] ? parseFloat(m[4]) : 16;
    const wpx = Math.round(wcm / 2.54 * 96), hpx = Math.round(wpx * h / w);
    figNo += 1;
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: wpx, height: hpx } })] }));
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160, line: 240 },
      children: runs(`Рисунок ${figNo} — ${m[1]}`, { size: 22 }) }));
    continue;
  }
  if ((m = l.match(/^Таблица (\d+[А-Яа-я]?) — (.*)$/))) {
    flushPara();
    body.push(new Paragraph({ keepNext: true, spacing: { before: 120, after: 60, line: 240 },
      children: runs(l, { size: 22 }) }));
    continue;
  }
  if ((m = l.match(/^- (.*)$/))) {
    flushPara();
    body.push(new Paragraph({ numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, children: runs(m[1]) }));
    continue;
  }
  if ((m = l.match(/^\d+\. (.*)$/))) {
    flushPara();
    body.push(new Paragraph({ numbering: { reference: "num", level: 0 }, alignment: AlignmentType.JUSTIFIED, children: runs(m[1]) }));
    continue;
  }
  if ((m = l.match(/^>c (.*)$/))) { // centered line (title block)
    flushPara();
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: runs(m[1]) }));
    continue;
  }
  para.push(l.trim());
}
flushPara(); flushTbl();

const doc = new Document({
  creator: "Корнилов Артемий Александрович",
  title: "Оживление портретов и детекция дипфейков",
  styles: {
    default: { document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: 300, after: 60 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 120, after: 60 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 709, hanging: 283 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 709, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 },
      margin: { top: 1134, bottom: 1134, left: MARG_L, right: MARG_R } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("written", out); });
