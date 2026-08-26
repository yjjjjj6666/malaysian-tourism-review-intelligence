import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const __filename = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(__filename), "..");
const OUT = path.join(ROOT, "results", "annotation_packs", "complaint_topic_round3_2026-04-23");

const rows = JSON.parse(await fs.readFile(path.join(OUT, "round3_annotation_pack.json"), "utf8"));

const annotationColumns = [
  "round3_id",
  "priority_phase",
  "verified_lang",
  "verified_sentiment",
  "verified_complaint_topic",
  "secondary_topic_optional",
  "annotation_confidence",
  "notes",
  "candidate_topic",
  "candidate_reason",
  "keyword_hits",
  "keyword_hit_count",
  "weak_sent",
  "lang_group_final",
  "domain",
  "source_pool",
  "source",
  "item_name",
  "city",
  "country",
  "rating",
  "rating_norm",
  "review_id",
  "text",
  "text_key",
];

const workbook = Workbook.create();
const readme = workbook.worksheets.add("README");
const codebook = workbook.worksheets.add("CODEBOOK");
const summary = workbook.worksheets.add("SUMMARY");
const annotation = workbook.worksheets.add("ANNOTATION_PACK");
const external = workbook.worksheets.add("EXTERNAL_TEMPLATE");
const lists = workbook.worksheets.add("LISTS");

function safe(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "";
  return value;
}

function writeBlock(sheet, startCell, data) {
  const rowCount = data.length;
  const colCount = Math.max(...data.map((row) => row.length));
  const range = sheet.getRange(startCell).resize(rowCount, colCount);
  range.values = data.map((row) => {
    const out = [...row];
    while (out.length < colCount) out.push("");
    return out;
  });
  return range;
}

function styleHeader(range) {
  range.format = {
    fill: "#17324D",
    font: { bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
  };
}

function addTitle(sheet, title, subtitle = "") {
  sheet.showGridLines = false;
  sheet.getRange("A1:F1").merge();
  sheet.getRange("A1").values = [[title]];
  sheet.getRange("A1").format = {
    fill: "#0B1F33",
    font: { bold: true, color: "#FFFFFF", size: 16 },
    horizontalAlignment: "left",
  };
  if (subtitle) {
    sheet.getRange("A2:F2").merge();
    sheet.getRange("A2").values = [[subtitle]];
    sheet.getRange("A2").format = {
      fill: "#EAF2F8",
      font: { color: "#17324D", italic: true },
      wrapText: true,
    };
  }
}

addTitle(
  readme,
  "Round 3 Complaint Topic Annotation Pack",
  "Fill the verified columns only. Candidate topic is a retrieval hint, not a gold label.",
);
writeBlock(readme, "A4", [
  ["Recommended order", "What to do"],
  ["1", "Label all rows where priority_phase = P1_must_label."],
  ["2", "Continue with P2_strongly_recommended."],
  ["3", "Use P3_extra_if_time if you still have time."],
  ["4", "If you manually collect new reviews later, use the EXTERNAL_TEMPLATE sheet."],
  ["5", "After labeling, send back this workbook. Do not rename columns."],
]);
styleHeader(readme.getRange("A4:B4"));
readme.getRange("A:A").format.columnWidth = 20;
readme.getRange("B:B").format.columnWidth = 90;
readme.getRange("B4:B9").format.wrapText = true;

addTitle(codebook, "Complaint Topic Codebook", "Judge the text meaning, not the star rating.");
writeBlock(codebook, "A4", [
  ["Field", "Allowed values / rule"],
  ["verified_lang", "en, zh, ms_related, other, unclear"],
  ["verified_sentiment", "neg, neu, pos, irrelevant"],
  ["verified_complaint_topic", "food, service, facility_condition, cleanliness, value, location_access, other"],
  ["secondary_topic_optional", "Optional second complaint topic if the review has two strong complaints."],
  ["annotation_confidence", "high, medium, low"],
  ["food", "Taste, freshness, portion, wrong order, undercooked food, over-salty, poor ingredients."],
  ["service", "Rude staff, slow service, ignored complaints, poor attitude, check-in/reception/waiter problems."],
  ["facility_condition", "Room, air-conditioning, bed, bathroom hardware, broken facilities, damaged seating, maintenance, infrastructure."],
  ["cleanliness", "Dirty tableware, dirty room, insects, smell, unclean bathroom, hygiene problems."],
  ["value", "Overpriced, hidden charges, unfair pricing, poor value for money, scams."],
  ["location_access", "Hard to find, parking, transport, queue, crowding, entry, ticket, access management."],
  ["other", "A real complaint exists but does not fit the above."],
]);
styleHeader(codebook.getRange("A4:B4"));
codebook.getRange("A:A").format.columnWidth = 24;
codebook.getRange("B:B").format.columnWidth = 100;
codebook.getRange("B4:B16").format.wrapText = true;

const listData = [
  ["lang_values", "sentiment_values", "topic_values", "confidence_values"],
  ["en", "neg", "food", "high"],
  ["zh", "neu", "service", "medium"],
  ["ms_related", "pos", "facility_condition", "low"],
  ["other", "irrelevant", "cleanliness", ""],
  ["unclear", "", "value", ""],
  ["", "", "location_access", ""],
  ["", "", "other", ""],
];
writeBlock(lists, "A1", listData);
styleHeader(lists.getRange("A1:D1"));
lists.getRange("A:D").format.columnWidth = 24;

const annotationMatrix = [
  annotationColumns,
  ...rows.map((row) => annotationColumns.map((col) => safe(row[col]))),
];
writeBlock(annotation, "A1", annotationMatrix);
styleHeader(annotation.getRangeByIndexes(0, 0, 1, annotationColumns.length));
annotation.freezePanes.freezeRows(1);
annotation.getRange("A:A").format.columnWidth = 14;
annotation.getRange("B:B").format.columnWidth = 24;
annotation.getRange("C:H").format.columnWidth = 22;
annotation.getRange("I:W").format.columnWidth = 18;
annotation.getRange("X:X").format.columnWidth = 95;
annotation.getRange("Y:Y").format.columnWidth = 14;
annotation.getRange(`A1:Y${rows.length + 1}`).format.wrapText = true;
annotation.getRange(`A1:Y${rows.length + 1}`).format.verticalAlignment = "top";
annotation.tables.add(`A1:Y${rows.length + 1}`, true, "Round3AnnotationTable");

const lastRow = rows.length + 1;
annotation.getRange(`C2:C${lastRow}`).dataValidation = { rule: { type: "list", formula1: "LISTS!$A$2:$A$6" } };
annotation.getRange(`D2:D${lastRow}`).dataValidation = { rule: { type: "list", formula1: "LISTS!$B$2:$B$5" } };
annotation.getRange(`E2:F${lastRow}`).dataValidation = { rule: { type: "list", formula1: "LISTS!$C$2:$C$8" } };
annotation.getRange(`G2:G${lastRow}`).dataValidation = { rule: { type: "list", formula1: "LISTS!$D$2:$D$4" } };

const extCols = [
  "external_id",
  "platform",
  "review_url",
  "place_name",
  "domain",
  "city",
  "country",
  "rating",
  "review_date",
  "text",
  "verified_lang",
  "verified_sentiment",
  "verified_complaint_topic",
  "secondary_topic_optional",
  "annotation_confidence",
  "notes",
];
const extMatrix = [extCols, ...Array.from({ length: 300 }, (_, i) => [`EXT-${String(i + 1).padStart(4, "0")}`, "", "", "", "", "", "Malaysia", "", "", "", "", "", "", "", "", ""])];
writeBlock(external, "A1", extMatrix);
styleHeader(external.getRangeByIndexes(0, 0, 1, extCols.length));
external.freezePanes.freezeRows(1);
external.tables.add(`A1:P${extMatrix.length}`, true, "ExternalNewReviewsTable");
external.getRange("A:I").format.columnWidth = 18;
external.getRange("J:J").format.columnWidth = 95;
external.getRange("K:P").format.columnWidth = 22;
external.getRange(`A1:P${extMatrix.length}`).format.wrapText = true;
external.getRange(`K2:K${extMatrix.length}`).dataValidation = { rule: { type: "list", formula1: "LISTS!$A$2:$A$6" } };
external.getRange(`L2:L${extMatrix.length}`).dataValidation = { rule: { type: "list", formula1: "LISTS!$B$2:$B$5" } };
external.getRange(`M2:N${extMatrix.length}`).dataValidation = { rule: { type: "list", formula1: "LISTS!$C$2:$C$8" } };
external.getRange(`O2:O${extMatrix.length}`).dataValidation = { rule: { type: "list", formula1: "LISTS!$D$2:$D$4" } };

addTitle(summary, "Round 3 Candidate Summary", "These are retrieval statistics, not final gold-label statistics.");
const countBy = (field) => {
  const counts = new Map();
  for (const row of rows) counts.set(safe(row[field]), (counts.get(safe(row[field])) || 0) + 1);
  return [...counts.entries()].sort((a, b) => b[1] - a[1]);
};
writeBlock(summary, "A4", [["Candidate topic", "Count"], ...countBy("candidate_topic")]);
writeBlock(summary, "D4", [["Language group", "Count"], ...countBy("lang_group_final")]);
writeBlock(summary, "G4", [["Domain", "Count"], ...countBy("domain")]);
writeBlock(summary, "J4", [["Priority phase", "Count"], ...countBy("priority_phase")]);
for (const range of ["A4:B4", "D4:E4", "G4:H4", "J4:K4"]) styleHeader(summary.getRange(range));
summary.getRange("A:K").format.columnWidth = 22;

const check = await workbook.inspect({
  kind: "sheet,table",
  maxChars: 5000,
  tableMaxRows: 4,
  tableMaxCols: 6,
});
console.log(check.ndjson);

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 50 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(OUT, "round3_annotation_pack.xlsx"));
console.log(`Saved ${path.join(OUT, "round3_annotation_pack.xlsx")}`);
