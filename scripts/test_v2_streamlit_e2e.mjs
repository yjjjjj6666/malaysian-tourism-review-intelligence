import { chromium } from "playwright";
import { spawn } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";

const root = process.cwd();
const baseUrl = process.env.STREAMLIT_URL || "http://127.0.0.1:8503";
const outDir = path.resolve(root, "software_testing/v2_demo_e2e_20260809_final");
const screenshotDir = path.join(outDir, "screenshots");
const downloadDir = path.join(outDir, "downloads");
await fs.mkdir(screenshotDir, { recursive: true });
await fs.mkdir(downloadDir, { recursive: true });

const checks = [];
const artifacts = {};
let streamlitProcess = null;

async function serverIsReady() {
  try {
    const response = await fetch(`${baseUrl}/_stcore/health`);
    return response.ok;
  } catch {
    return false;
  }
}

async function ensureStreamlitServer() {
  if (await serverIsReady()) {
    return;
  }

  streamlitProcess = spawn(
    process.env.PYTHON_EXECUTABLE || "python",
    [
      "-m",
      "streamlit",
      "run",
      "app_upgrade.py",
      "--server.port",
      "8503",
      "--server.headless",
      "true",
      "--server.fileWatcherType",
      "none",
      "--browser.gatherUsageStats",
      "false",
    ],
    { cwd: root, stdio: "ignore", windowsHide: true },
  );

  for (let attempt = 0; attempt < 180; attempt += 1) {
    if (await serverIsReady()) {
      return;
    }
    if (streamlitProcess.exitCode !== null) {
      throw new Error(`Streamlit exited before becoming ready (code ${streamlitProcess.exitCode}).`);
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
  throw new Error("Streamlit did not become ready within 180 seconds.");
}

function addCheck(name, passed, detail = "") {
  checks.push({ check: name, passed: Boolean(passed), detail: String(detail) });
}

function pageUrl(pageName, extra = {}) {
  const target = new URL(baseUrl);
  target.searchParams.set("page", pageName);
  target.searchParams.set("time_mode", "Use preset");
  target.searchParams.set("preset", "all");
  for (const [key, value] of Object.entries(extra)) {
    target.searchParams.set(key, value);
  }
  return target.toString();
}

async function waitForStreamlit(page, marker) {
  await marker.waitFor({ state: "visible", timeout: 600_000 });
  await page.waitForFunction(
    () => document.querySelectorAll('[data-testid="stSkeleton"]').length === 0,
    null,
    { timeout: 600_000 },
  );
  await page.waitForFunction(
    () => !Array.from(document.querySelectorAll("button")).some(
      (button) => button.textContent?.trim() === "Stop",
    ),
    null,
    { timeout: 600_000 },
  );
  await page.waitForTimeout(500);
  const exceptions = await page.locator('[data-testid="stException"]').allTextContents();
  if (exceptions.length) {
    throw new Error(`Streamlit exception: ${exceptions.join(" | ")}`);
  }
}

async function openPage(page, url, marker) {
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 180_000 });
  await waitForStreamlit(page, marker);
}

async function checkLayout(page, name) {
  const layout = await page.evaluate(() => ({
    viewport: window.innerWidth,
    document: document.documentElement.scrollWidth,
    body: document.body.scrollWidth,
  }));
  const passed = layout.document <= layout.viewport + 4 && layout.body <= layout.viewport + 4;
  addCheck(`${name} has no page-level horizontal overflow`, passed, JSON.stringify(layout));
  return layout;
}

async function saveScreenshot(page, name) {
  const target = path.join(screenshotDir, name);
  await page.screenshot({ path: target, fullPage: true });
  artifacts[name] = path.relative(root, target).replaceAll("\\", "/");
}

async function downloadFrom(page, buttonName, fileName) {
  const [download] = await Promise.all([
    page.waitForEvent("download", { timeout: 120_000 }),
    page.getByRole("button", { name: buttonName, exact: true }).click(),
  ]);
  const target = path.join(downloadDir, fileName);
  await download.saveAs(target);
  const bytes = (await fs.stat(target)).size;
  addCheck(`${buttonName} download`, bytes > 0, `${bytes} bytes`);
  return target;
}

await ensureStreamlitServer();
console.log(`[e2e] Streamlit ready at ${baseUrl}`);

const browser = await chromium.launch({
  headless: true,
  executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe",
});
const context = await browser.newContext({
  viewport: { width: 1440, height: 1100 },
  acceptDownloads: true,
});
const page = await context.newPage();
page.setDefaultTimeout(600_000);
console.log("[e2e] Chromium ready");

try {
  console.log("[e2e] Checking desktop home");
  await openPage(
    page,
    pageUrl("Home / Research Overview"),
    page.getByText("Final v2 Controlled Model Claim", { exact: true }),
  );
  addCheck("Home shows five-seed main result", await page.getByText("0.7122", { exact: true }).count() > 0);
  addCheck("Home shows deployed seed-42 result", await page.getByText("0.7155", { exact: true }).count() > 0);
  addCheck("Home shows 44/44 integration status", await page.getByText("44/44", { exact: true }).count() > 0);
  addCheck("Home states that lexical cues do not override v2", await page.getByText("never override the model output", { exact: false }).count() > 0);
  await page.getByText("v2 deployment file and database evidence", { exact: true }).click();
  await page.getByText("Deployed weight fingerprints", { exact: true }).waitFor();
  const fingerprintBlock = page.locator("pre, code").filter({ hasText: "Topic SHA-256:" }).first();
  await fingerprintBlock.waitFor({ state: "visible" });
  addCheck("Home exposes deployed weight fingerprints", await fingerprintBlock.count() > 0);
  await checkLayout(page, "Desktop home");
  await saveScreenshot(page, "01_home_evidence.png");

  console.log("[e2e] Checking place intelligence");
  await openPage(page, pageUrl("Place Intelligence"), page.getByRole("heading", { name: "Place Intelligence", exact: true }));
  const placeBody = await page.locator("body").innerText();
  addCheck("Place page renders KPI metrics", placeBody.includes("Complaint Ratio") && placeBody.includes("Reply Coverage"));
  const placeCharts = await page.locator('[data-testid="stPlotlyChart"], .js-plotly-plot').count();
  addCheck("Place page renders both charts", placeCharts >= 2, placeCharts);
  const placeCsv = await downloadFrom(page, "Download selected place escalations as CSV", "place_escalations.csv");
  addCheck("Place CSV has a header", (await fs.readFile(placeCsv, "utf8")).trim().length > 0);
  await waitForStreamlit(page, page.getByRole("heading", { name: "Place Intelligence", exact: true }));
  await checkLayout(page, "Desktop place page");
  await saveScreenshot(page, "02_place_intelligence.png");

  console.log("[e2e] Checking manual multilingual example selection");
  await openPage(
    page,
    pageUrl("Review Intelligence Lab"),
    page.getByRole("heading", { name: "Review Intelligence Lab", exact: true }),
  );
  const exampleSelector = page.getByRole("combobox", { name: /Verified multilingual example/ });
  await exampleSelector.click();
  await page.getByRole("option", { name: "Chinese complaint", exact: true }).click();
  const reviewInput = page.getByLabel("Input a review");
  await reviewInput.waitFor();
  await page.waitForFunction(
    () => document.querySelector('textarea[aria-label="Input a review"]')?.value.includes("房间有异味"),
    null,
    { timeout: 120_000 },
  );
  addCheck(
    "Selecting a language example automatically loads its review",
    (await reviewInput.inputValue()).includes("房间有异味"),
  );
  const runAnalysisButton = page.getByRole("button", { name: "Run Analysis", exact: true });
  addCheck("Run Analysis is enabled after example selection", await runAnalysisButton.isEnabled());
  await runAnalysisButton.click();
  await waitForStreamlit(page, page.getByRole("tab", { name: "Prediction" }));
  addCheck(
    "Manual language-selection flow renders analysis",
    await page.getByRole("tab", { name: "Prediction" }).count() > 0,
  );

  const complaintText = "The staff were slow，厕所不干净，dan bilik berbau.";
  await openPage(
    page,
    pageUrl("Review Intelligence Lab", {
      lab_mode: "Operational theme evidence",
      demo_text: complaintText,
      autorun: "true",
    }),
    page.getByRole("tab", { name: "Prediction" }),
  );
  addCheck("Complaint example uses the v2 complaint gate", await page.getByText("complaint", { exact: true }).count() > 0);
  const complaintBody = await page.locator("body").innerText();
  addCheck(
    "Trilingual complaint exposes its two model-selected topics",
    ["service", "cleanliness"].every(
      (label) => complaintBody.includes(label),
    ),
    "service;cleanliness",
  );
  await saveScreenshot(page, "03_review_prediction.png");

  await page.getByRole("tab", { name: "Two-Stage Pipeline" }).click();
  await page.getByText("Complete v2 Two-Stage Complaint Pipeline", { exact: true }).waitFor();
  const analysisJson = await downloadFrom(page, "Download analysis as JSON", "review_analysis.json");
  const analysisCsv = await downloadFrom(page, "Download summary as CSV", "review_analysis.csv");
  const jsonPayload = JSON.parse(await fs.readFile(analysisJson, "utf8"));
  addCheck("JSON export names the complete v2 pipeline", jsonPayload.model_pipeline === "complete v2 gate + v2 topic pipeline", jsonPayload.model_pipeline);
  addCheck("JSON export keeps two threshold-selected topics", jsonPayload.multi_label_topics.length === 2, JSON.stringify(jsonPayload.multi_label_topics));
  addCheck("CSV export keeps the input review", (await fs.readFile(analysisCsv, "utf8")).includes("The staff were slow"));

  await page.getByRole("tab", { name: "Reasoning & Evidence" }).click();
  await page.getByRole("heading", { name: "Reasoning and Evidence", exact: true }).waitFor();
  addCheck("Reasoning tab exposes human-review support", await page.getByText("Human review support", { exact: true }).count() > 0);

  await page.getByRole("tab", { name: "Governance Action" }).click();
  await page.getByRole("heading", { name: "Governance Recommendation", exact: true }).waitFor();
  addCheck("Review governance tab exposes recommended action", await page.getByText("Recommended action", { exact: true }).count() > 0);

  await page.getByRole("tab", { name: "Human Review" }).click();
  await page.getByRole("heading", { name: "Human Review Feedback", exact: true }).waitFor();
  addCheck("Human-review tab exposes correction controls", await page.getByText("Reviewer decision", { exact: true }).count() > 0);

  await page.getByRole("tab", { name: "Two-Stage Pipeline" }).click();
  await waitForStreamlit(page, page.getByText("Complete v2 Two-Stage Complaint Pipeline", { exact: true }));
  await checkLayout(page, "Desktop review pipeline");
  await saveScreenshot(page, "04_two_stage_pipeline.png");

  console.log("[e2e] Complaint pipeline and exports passed; checking no-complaint flow");
  const positiveText = "Great location, easy parking, clean room, and very helpful staff.";
  await openPage(
    page,
    pageUrl("Review Intelligence Lab", {
      lab_mode: "Operational theme evidence",
      demo_text: positiveText,
      autorun: "true",
    }),
    page.getByRole("tab", { name: "Prediction" }),
  );
  addCheck("Positive review gate output is no complaint", await page.getByText("no_complaint", { exact: true }).count() > 0);
  const positiveBody = await page.locator("body").innerText();
  addCheck(
    "Positive review has no operational complaint topics",
    positiveBody.includes("Selected topics: None (the v2 gate selected no complaint)"),
    "0 selected",
  );
  await saveScreenshot(page, "05_positive_no_complaint.png");

  await openPage(
    page,
    pageUrl("Governance & Action Center"),
    page.getByRole("heading", { name: "Governance & Action Center", exact: true }),
  );
  const governanceCharts = await page.locator('[data-testid="stPlotlyChart"], .js-plotly-plot').count();
  addCheck("Governance priority chart renders", governanceCharts >= 1, governanceCharts);
  const governanceCsv = await downloadFrom(page, "Download governance summary as CSV", "governance_summary.csv");
  const governanceJson = await downloadFrom(page, "Download governance package as JSON", "governance_package.json");
  addCheck("Governance CSV is non-empty", (await fs.stat(governanceCsv)).size > 20);
  const governancePayload = JSON.parse(await fs.readFile(governanceJson, "utf8"));
  addCheck("Governance JSON includes theme evidence", Array.isArray(governancePayload.theme_summary) && governancePayload.theme_summary.length > 0);
  await waitForStreamlit(page, page.getByRole("heading", { name: "Governance & Action Center", exact: true }));
  await checkLayout(page, "Desktop governance page");
  await saveScreenshot(page, "06_governance_action_center.png");

  await page.setViewportSize({ width: 430, height: 932 });
  await openPage(
    page,
    pageUrl("Home / Research Overview"),
    page.getByText("Final v2 Controlled Model Claim", { exact: true }),
  );
  await checkLayout(page, "Mobile home");
  await saveScreenshot(page, "07_mobile_home.png");

  await openPage(
    page,
    pageUrl("Review Intelligence Lab", {
      lab_mode: "Operational theme evidence",
      demo_text: complaintText,
      autorun: "true",
    }),
    page.getByRole("tab", { name: "Prediction" }),
  );
  await page.getByRole("tab", { name: "Two-Stage Pipeline" }).click();
  await page.getByText("Complete v2 Two-Stage Complaint Pipeline", { exact: true }).waitFor();
  await checkLayout(page, "Mobile review pipeline");
  await saveScreenshot(page, "08_mobile_pipeline.png");
} catch (error) {
  addCheck("Browser execution completed", false, String(error));
  await saveScreenshot(page, "99_failure_debug.png").catch(() => {});
} finally {
  await browser.close();
  if (streamlitProcess && streamlitProcess.exitCode === null) {
    streamlitProcess.kill();
  }
}

const passed = checks.filter((item) => item.passed).length;
const summary = {
  total: checks.length,
  passed,
  failed: checks.length - passed,
  all_passed: passed === checks.length,
};
const payload = { summary, checks, artifacts };
await fs.writeFile(
  path.join(outDir, "v2_demo_e2e_results.json"),
  JSON.stringify(payload, null, 2),
  "utf8",
);

const lines = [
  "# Final v2 Browser End-to-End Test Report",
  "",
  `Result: **${summary.passed}/${summary.total} checks passed; ${summary.failed} failed**.`,
  "",
  "These checks use a real Chromium browser. They cover all four pages, two-stage complaint and no-complaint flows, exports, desktop layout, and mobile layout. They are software tests, not an accuracy estimate.",
  "",
  "| Check | Result | Detail |",
  "|---|---|---|",
  ...checks.map((item) => `| ${item.check} | ${item.passed ? "PASS" : "FAIL"} | ${item.detail.replaceAll("|", "/")} |`),
];
await fs.writeFile(path.join(outDir, "FINAL_V2_BROWSER_E2E_REPORT.md"), `${lines.join("\n")}\n`, "utf8");

console.log(JSON.stringify(summary, null, 2));
if (!summary.all_passed) {
  process.exitCode = 1;
}
