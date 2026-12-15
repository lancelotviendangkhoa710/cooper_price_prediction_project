import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";


const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const outputDir = path.join(root, "results", "pp01", "fs01_fs06_model_metrics");
const fontFamily = "Arial";

function parseCsv(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  text = text.replace(/^\uFEFF/, "");
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (char === '"') quoted = false;
      else field += char;
    } else if (char === '"') quoted = true;
    else if (char === ",") { row.push(field); field = ""; }
    else if (char === "\n") { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
    else field += char;
  }
  if (field || row.length) { row.push(field.replace(/\r$/, "")); rows.push(row); }
  return rows;
}

async function loadCsv(name) {
  return parseCsv(await fs.readFile(path.join(outputDir, name), "utf8"));
}

function typed(rows, numericHeaders) {
  const headers = rows[0];
  const numeric = new Set(numericHeaders);
  return [headers, ...rows.slice(1).map(row => row.map((value, index) => {
    if (!numeric.has(headers[index]) || value === "") return value;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : value;
  }))];
}

function styleTitle(sheet, address) {
  const range = sheet.getRange(address);
  range.format.font = { name: fontFamily, size: 14, bold: true, color: "#172B4D" };
  range.format.rowHeight = 24;
}

function styleTable(sheet, address, headerAddress) {
  sheet.getRange(address).format.font = { name: fontFamily, size: 10, color: "#1F2937" };
  sheet.getRange(address).format.verticalAlignment = "center";
  sheet.getRange(headerAddress).format = {
    fill: "#1F4E78",
    font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "inside", style: "thin", color: "#FFFFFF" },
  };
  sheet.getRange(headerAddress).format.rowHeight = 30;
}

function addRankHighlight(range) {
  range.conditionalFormats.add("cellIs", {
    operator: "equal",
    formula: 1,
    format: { fill: "#C6EFCE", font: { bold: true, color: "#006100" } },
  });
  range.conditionalFormats.add("cellIs", {
    operator: "between",
    formula: [2, 3],
    format: { fill: "#FFF2CC", font: { bold: true, color: "#7F6000" } },
  });
}

const raw = typed(await loadCsv("all_metrics_by_seed.csv"), [
  "ratio", "seed", "n_test", "mae", "rmse", "mse", "mape_pct", "r2", "directional_accuracy_pct", "mase",
]);
const configRanking = typed(await loadCsv("ranking_90_expanding_by_fs.csv"), [
  "rank_in_feature_set", "n_seeds", "mae_mean", "mae_std", "rmse_mean", "mape_pct_mean", "r2_mean", "directional_accuracy_pct_mean",
]);
const modelRanking = typed(await loadCsv("model_ranking_90_expanding.csv"), [
  "rank", "feature_sets", "mean_mae_across_fs", "std_mae_across_fs", "best_mae", "min_seeds_per_fs", "max_seeds_per_fs",
]);
const coverage = typed(await loadCsv("metric_coverage.csv"), [
  "rows", "seeds", "mae_rows", "rmse_rows", "mape_rows", "r2_rows", "da_rows",
]);
const diffComparison = typed(await loadCsv("diff_lstm_comparison.csv"), [
  "n_pairs", "diff_lstm_mae", "fixed_residual_mae", "mae_improvement_pct", "diff_lstm_rmse",
  "fixed_residual_rmse", "rmse_improvement_pct", "seed_wins", "seed_losses", "two_sided_sign_p",
]);

if (raw.length < 2 || raw[0][0] !== "method_group") throw new Error("Raw metrics CSV failed shape/header check.");
if (raw.slice(1).some(row => row[3] === "walk_forward")) throw new Error("Walk-forward rows remain after filtering.");
if (modelRanking.length < 2 || configRanking.length < 2 || coverage.length < 2) throw new Error("A ranking or coverage CSV is empty.");
if (diffComparison.length !== 8) throw new Error("Diff-LSTM comparison must contain 6 FS plus ALL_FS.");

const modelHeaders = modelRanking[0];
const modelObjects = modelRanking.slice(1).map(values => Object.fromEntries(modelHeaders.map((header, index) => [header, values[index]])));
const configHeaders = configRanking[0];
const configObjects = configRanking.slice(1).map(values => Object.fromEntries(configHeaders.map((header, index) => [header, values[index]])));
const residualModels = modelObjects.filter(row => row.objective === "residual").sort((a, b) => a.rank - b.rank);
const directModels = modelObjects.filter(row => row.objective === "direct").sort((a, b) => a.rank - b.rank);
const bestConfig = configObjects.filter(row => row.objective === "residual").sort((a, b) => a.mae_mean - b.mae_mean)[0];
const bestModel = residualModels.find(row => row.feature_sets === 6);
const diffHeaders = diffComparison[0];
const diffObjects = diffComparison.slice(1).map(values => Object.fromEntries(diffHeaders.map((header, index) => [header, values[index]])));
const diffOverall = diffObjects.find(row => row.feature_set === "ALL_FS");

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const diffSheet = workbook.worksheets.add("Diff-LSTM");
const modelSheet = workbook.worksheets.add("Model Ranking");
const fsSheet = workbook.worksheets.add("Ranking by FS");
const rawSheet = workbook.worksheets.add("All Metrics");
const coverageSheet = workbook.worksheets.add("Coverage");

for (const sheet of [summary, diffSheet, modelSheet, fsSheet, rawSheet, coverageSheet]) sheet.showGridLines = false;
summary.tabColor = "#17365D";
diffSheet.tabColor = "#70AD47";
modelSheet.tabColor = "#2F75B5";
fsSheet.tabColor = "#5B9BD5";

summary.getRange("A2").values = [["Xếp hạng model dự báo Copper trên FS01–FS06"]];
styleTitle(summary, "A2:H2");
summary.getRange("A3").values = [["Mốc chính: 90/10, Expanding. Đã loại toàn bộ model Walk-Forward; Direct và Residual được xếp riêng."]];
summary.getRange("A3:H3").format.font = { name: fontFamily, size: 10, italic: true, color: "#475569" };

summary.getRange("A5:D5").values = [["Kết luận", "Model", "Feature set", "MAE (USD/lb)"]];
summary.getRange("A6:D7").values = [
  ["Cấu hình Residual tốt nhất", bestConfig.model, bestConfig.feature_set, bestConfig.mae_mean],
  ["Model Residual tốt nhất qua đủ 6 FS", bestModel.model, bestModel.best_feature_set, bestModel.mean_mae_across_fs],
];
styleTable(summary, "A5:D7", "A5:D5");
summary.getRange("D6:D7").format.numberFormat = "0.00000";
summary.getRange("A6:D7").format.fill = "#E2F0D9";
summary.getRange("A6:A7").format.font = { name: fontFamily, size: 10, bold: true, color: "#1F2937" };
summary.getRange("F5:I5").values = [["Đối chiếu Diff-LSTM", "MAE Diff", "MAE Residual", "Cải thiện"]];
summary.getRange("F6:I7").values = [
  ["Toàn bộ 30 cặp seed×FS", diffOverall.diff_lstm_mae, diffOverall.fixed_residual_mae, diffOverall.mae_improvement_pct / 100],
  ["Số FS cải thiện", "2/6", "Thắng seed", `${diffOverall.seed_wins}/${diffOverall.n_pairs}`],
];
styleTable(summary, "F5:I7", "F5:I5");
summary.getRange("G6:H6").format.numberFormat = "0.00000";
summary.getRange("I6").format.numberFormat = "+0.00%;-0.00%";
summary.getRange("F6:I7").format.fill = "#FCE4D6";

const summaryHeaders = ["Rank", "Model", "Protocol", "Số FS", "MAE TB", "ĐLC qua FS", "Best FS", "Best MAE", "Seeds/FS"];
summary.getRange("A10:I10").values = [summaryHeaders];
summary.getRange(`A11:I${10 + residualModels.length}`).values = residualModels.map(row => [
  row.rank, row.model, row.protocol, row.feature_sets, row.mean_mae_across_fs, row.std_mae_across_fs,
  row.best_feature_set, row.best_mae, `${row.min_seeds_per_fs}–${row.max_seeds_per_fs}`,
]);
styleTable(summary, `A10:I${10 + residualModels.length}`, "A10:I10");
summary.getRange("A9").values = [["Xếp hạng Residual theo MAE trung bình qua FS"]];
summary.getRange("A9:I9").format.font = { name: fontFamily, size: 11, bold: true, color: "#17365D" };
summary.getRange(`E11:H${10 + residualModels.length}`).format.numberFormat = "0.00000";
addRankHighlight(summary.getRange(`A11:A${10 + residualModels.length}`));

const directStart = 13 + residualModels.length;
summary.getRange(`A${directStart}`).values = [["Xếp hạng Direct theo MAE trung bình qua FS"]];
summary.getRange(`A${directStart}:I${directStart}`).format.font = { name: fontFamily, size: 11, bold: true, color: "#17365D" };
summary.getRange(`A${directStart + 1}:I${directStart + 1}`).values = [summaryHeaders];
summary.getRange(`A${directStart + 2}:I${directStart + 1 + directModels.length}`).values = directModels.map(row => [
  row.rank, row.model, row.protocol, row.feature_sets, row.mean_mae_across_fs, row.std_mae_across_fs,
  row.best_feature_set, row.best_mae, `${row.min_seeds_per_fs}–${row.max_seeds_per_fs}`,
]);
styleTable(summary, `A${directStart + 1}:I${directStart + 1 + directModels.length}`, `A${directStart + 1}:I${directStart + 1}`);
summary.getRange(`E${directStart + 2}:H${directStart + 1 + directModels.length}`).format.numberFormat = "0.00000";
addRankHighlight(summary.getRange(`A${directStart + 2}:A${directStart + 1 + directModels.length}`));

summary.getRange("K25").values = [["Lưu ý"]];
summary.getRange("L25").values = [["Đã loại mọi dòng có protocol Walk-Forward. PP1 dùng 1 seed cho Holdout; PP2/PP3/PP5 dùng 5 seeds. iTransformer FS01–FS05 chỉ lưu MAE; các metric khác để trống."]];
summary.getRange("K25:Q25").format.font = { name: fontFamily, size: 10, bold: true, color: "#9C5700" };
summary.getRange("L25:Q29").merge();
summary.getRange("L25:Q29").format = { fill: "#FFF2CC", font: { name: fontFamily, size: 10, color: "#7F6000" }, wrapText: true, verticalAlignment: "top" };

const chartDataEnd = 10 + residualModels.length;
const chart = summary.charts.add("bar", [summary.getRange(`B10:B${chartDataEnd}`), summary.getRange(`E10:E${chartDataEnd}`)]);
chart.title = "MAE trung bình của các model Residual (6 FS)";
chart.titleTextStyle.fontSize = 12;
chart.titleTextStyle.typeface = fontFamily;
chart.hasLegend = false;
chart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily, fontSize: 9 } };
chart.yAxis = { numberFormatCode: "0.000", numberFormatSourceLinked: false, textStyle: { typeface: fontFamily, fontSize: 9 } };
chart.setPosition("K5", "Q22");
if (chart.series.items.length) chart.series.items[0].fill = "#4472C4";

summary.getRange("A:Q").format.font = { name: fontFamily, size: 10 };
summary.getRange("A:A").format.columnWidth = 39;
summary.getRange("B:B").format.columnWidth = 34;
summary.getRange("C:C").format.columnWidth = 14;
summary.getRange("D:I").format.columnWidth = 13;
summary.getRange("K:Q").format.columnWidth = 12;

diffSheet.getRange("A2").values = [["Diff-LSTM so với LSTM Residual cùng fixed hyperparameters"]];
styleTitle(diffSheet, "A2:L2");
diffSheet.getRange("A3").values = [["Cải thiện dương nghĩa là Diff-LSTM giảm sai số. So sánh paired theo cùng feature set và seed."]];
diffSheet.getRange("A3:L3").format.font = { name: fontFamily, size: 10, italic: true, color: "#475569" };
diffSheet.getRange("A4").write(diffComparison);
const diffEnd = 3 + diffComparison.length;
styleTable(diffSheet, `A4:L${diffEnd}`, "A4:L4");
diffSheet.tables.add(`A4:L${diffEnd}`, true, "DiffLSTMComparisonTable");
diffSheet.getRange(`B5:B${diffEnd}`).format.numberFormat = "0";
diffSheet.getRange(`C5:D${diffEnd}`).format.numberFormat = "0.00000";
diffSheet.getRange(`E5:E${diffEnd}`).format.numberFormat = "+0.00;-0.00";
diffSheet.getRange(`F5:G${diffEnd}`).format.numberFormat = "0.00000";
diffSheet.getRange(`H5:H${diffEnd}`).format.numberFormat = "+0.00;-0.00";
diffSheet.getRange(`I5:J${diffEnd}`).format.numberFormat = "0";
diffSheet.getRange(`K5:K${diffEnd}`).format.numberFormat = "0.000";
diffSheet.getRange(`E5:E${diffEnd}`).conditionalFormats.add("cellIs", {
  operator: "greaterThan", formula: 0,
  format: { fill: "#C6EFCE", font: { bold: true, color: "#006100" } },
});
diffSheet.getRange(`E5:E${diffEnd}`).conditionalFormats.add("cellIs", {
  operator: "lessThan", formula: 0,
  format: { fill: "#FFC7CE", font: { bold: true, color: "#9C0006" } },
});
diffSheet.getRange(`A${diffEnd}:L${diffEnd}`).format.font = { name: fontFamily, size: 10, bold: true, color: "#1F2937" };
const diffChart = diffSheet.charts.add("bar", [
  diffSheet.getRange("A4:A10"),
  diffSheet.getRange("C4:C10"),
  diffSheet.getRange("D4:D10"),
]);
diffChart.title = "MAE Diff-LSTM và Residual theo feature set";
diffChart.titleTextStyle.fontSize = 12;
diffChart.titleTextStyle.typeface = fontFamily;
diffChart.legend = { position: "top", textStyle: { typeface: fontFamily } };
diffChart.xAxis = { axisType: "textAxis", textStyle: { typeface: fontFamily, fontSize: 9 } };
diffChart.yAxis = { numberFormatCode: "0.000", numberFormatSourceLinked: false, textStyle: { typeface: fontFamily, fontSize: 9 } };
diffChart.setPosition("N4", "U20");
if (diffChart.series.items.length > 0) diffChart.series.items[0].fill = "#70AD47";
if (diffChart.series.items.length > 1) diffChart.series.items[1].fill = "#A5A5A5";
diffSheet.freezePanes.freezeRows(4);
diffSheet.getRange("A:L").format.columnWidth = 15;
diffSheet.getRange("A:A").format.columnWidth = 14;
diffSheet.getRange("L:L").format.columnWidth = 14;

modelSheet.getRange("A2").values = [["Xếp hạng model tại 90/10 Expanding"]];
styleTitle(modelSheet, "A2:L2");
modelSheet.getRange("A4").write(modelRanking);
const modelEnd = 3 + modelRanking.length;
styleTable(modelSheet, `A4:L${modelEnd}`, "A4:L4");
modelSheet.tables.add(`A4:L${modelEnd}`, true, "ModelRankingTable");
modelSheet.getRange(`A5:A${modelEnd}`).format.numberFormat = "0";
modelSheet.getRange(`F5:F${modelEnd}`).format.numberFormat = "0";
modelSheet.getRange(`G5:J${modelEnd}`).format.numberFormat = "0.00000";
addRankHighlight(modelSheet.getRange(`A5:A${modelEnd}`));
modelSheet.freezePanes.freezeRows(4);
modelSheet.getRange("A:L").format.columnWidth = 14;
modelSheet.getRange("C:C").format.columnWidth = 25;
modelSheet.getRange("D:D").format.columnWidth = 36;

fsSheet.getRange("A2").values = [["Xếp hạng trong từng feature set tại 90/10 Expanding"]];
styleTitle(fsSheet, "A2:M2");
fsSheet.getRange("A4").write(configRanking);
const configEnd = 3 + configRanking.length;
styleTable(fsSheet, `A4:M${configEnd}`, "A4:M4");
fsSheet.tables.add(`A4:M${configEnd}`, true, "FeatureSetRankingTable");
fsSheet.getRange(`A5:A${configEnd}`).format.numberFormat = "0";
fsSheet.getRange(`G5:G${configEnd}`).format.numberFormat = "0";
fsSheet.getRange(`H5:M${configEnd}`).format.numberFormat = "0.00000";
addRankHighlight(fsSheet.getRange(`A5:A${configEnd}`));
fsSheet.freezePanes.freezeRows(4);
fsSheet.freezePanes.freezeColumns(2);
fsSheet.getRange("A:M").format.columnWidth = 14;
fsSheet.getRange("C:C").format.columnWidth = 24;
fsSheet.getRange("D:D").format.columnWidth = 36;

rawSheet.getRange("A1").write(raw);
const rawEnd = raw.length;
styleTable(rawSheet, `A1:Q${rawEnd}`, "A1:Q1");
rawSheet.tables.add(`A1:Q${rawEnd}`, true, "AllMetricsTable");
rawSheet.getRange(`F2:F${rawEnd}`).format.numberFormat = "0.000";
rawSheet.getRange(`I2:I${rawEnd}`).format.numberFormat = "0";
rawSheet.getRange(`J2:P${rawEnd}`).format.numberFormat = "0.00000";
rawSheet.freezePanes.freezeRows(1);
rawSheet.freezePanes.freezeColumns(7);
rawSheet.getRange("A:Q").format.columnWidth = 13;
rawSheet.getRange("A:A").format.columnWidth = 24;
rawSheet.getRange("B:B").format.columnWidth = 36;
rawSheet.getRange("C:D").format.columnWidth = 16;
rawSheet.getRange("Q:Q").format.columnWidth = 58;

coverageSheet.getRange("A2").values = [["Độ phủ metric theo model và feature set"]];
styleTitle(coverageSheet, "A2:J2");
coverageSheet.getRange("A4").write(coverage);
const coverageEnd = 3 + coverage.length;
styleTable(coverageSheet, `A4:J${coverageEnd}`, "A4:J4");
coverageSheet.tables.add(`A4:J${coverageEnd}`, true, "CoverageTable");
coverageSheet.getRange(`D5:J${coverageEnd}`).format.numberFormat = "0";
coverageSheet.freezePanes.freezeRows(4);
coverageSheet.getRange("A:J").format.columnWidth = 14;
coverageSheet.getRange("A:A").format.columnWidth = 24;
coverageSheet.getRange("B:B").format.columnWidth = 36;

workbook.recalculate();

const summaryCheck = await workbook.inspect({
  kind: "table",
  range: `Summary!A2:I${Math.min(directStart + 1 + directModels.length, 36)}`,
  include: "values,formulas",
  tableMaxRows: 36,
  tableMaxCols: 9,
  maxChars: 7000,
});
console.log(summaryCheck.ndjson);
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 100 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

const qaDir = path.join(os.tmpdir(), "codex_fs_metrics_qa");
await fs.mkdir(qaDir, { recursive: true });
for (const [sheetName, range] of [
  ["Summary", "A1:Q35"],
  ["Diff-LSTM", "A1:V21"],
  ["Model Ranking", `A1:L${Math.min(modelEnd, 30)}`],
  ["Ranking by FS", "A1:M30"],
  ["All Metrics", "A1:Q30"],
  ["Coverage", "A1:J30"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(path.join(qaDir, `${sheetName.replaceAll(" ", "_")}.png`), new Uint8Array(await preview.arrayBuffer()));
}

const output = await SpreadsheetFile.exportXlsx(workbook);
const outputPath = path.join(outputDir, "FS01_FS06_All_Model_Metrics.xlsx");
await output.save(outputPath);
const reopened = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const reopenedCheck = await reopened.inspect({
  kind: "sheet,table",
  maxChars: 4000,
  tableMaxRows: 3,
  tableMaxCols: 5,
});
console.log(reopenedCheck.ndjson);
console.log(`Saved ${outputPath}`);
