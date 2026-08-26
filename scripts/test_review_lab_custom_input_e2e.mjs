import { chromium } from "playwright";
import fs from "node:fs/promises";
import path from "node:path";

const root = process.cwd();
const baseUrl = process.env.STREAMLIT_URL || "http://127.0.0.1:8501";
const outDir = path.resolve(root, "software_testing/v2_review_lab_custom_input_20260814");
await fs.mkdir(outDir, { recursive: true });

const cases = [
  {
    id: "CUSTOM_EN",
    text: "The booking was confirmed, but the room was dirty and customer support never replied.",
    expectedGate: "complaint",
  },
  {
    id: "CUSTOM_ZH",
    text: "酒店房间很脏，厕所也有异味，而且员工一直没有处理。",
    expectedGate: "complaint",
  },
  {
    id: "CUSTOM_MS",
    text: "Bilik sangat kotor, penghawa dingin rosak, dan staf tidak membantu.",
    expectedGate: "complaint",
  },
  {
    id: "CUSTOM_MIXED_UNICODE",
    text: "<script>alert('demo')</script> Refund RM487 belum diterima，客服没有回复 😡.",
    expectedGate: "complaint",
  },
  {
    id: "CUSTOM_POSITIVE",
    text: "Bilik bersih, staff were friendly, 房间很舒服，而且位置非常方便。",
    expectedGate: "no_complaint",
  },
  {
    id: "CUSTOM_LONG",
    text: Array(90).fill("The room was dirty, service was slow, and parking was difficult.").join(" "),
    expectedGate: "complaint",
  },
];

async function waitForStreamlit(page, marker) {
  await marker.waitFor({ state: "visible", timeout: 300_000 });
  await page.waitForFunction(
    () => document.querySelectorAll('[data-testid="stSkeleton"]').length === 0,
    null,
    { timeout: 300_000 },
  );
  await page.waitForFunction(
    () => !Array.from(document.querySelectorAll("button")).some(
      (button) => button.textContent?.trim() === "Stop",
    ),
    null,
    { timeout: 300_000 },
  );
  const exceptions = await page.locator('[data-testid="stException"]').allTextContents();
  if (exceptions.length) {
    throw new Error(`Streamlit exception: ${exceptions.join(" | ")}`);
  }
}

function reviewLabUrl() {
  const target = new URL(baseUrl);
  target.searchParams.set("page", "Review Intelligence Lab");
  target.searchParams.set("time_mode", "Use preset");
  target.searchParams.set("preset", "all");
  return target.toString();
}

const response = await fetch(`${baseUrl}/_stcore/health`);
if (!response.ok) {
  throw new Error(`Streamlit health check failed at ${baseUrl}`);
}

const browser = await chromium.launch({
  headless: true,
  executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe",
});
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
let page = await context.newPage();
page.setDefaultTimeout(300_000);

const checks = [];
const rows = [];
const addCheck = (name, passed, detail = "") => checks.push({ name, passed: Boolean(passed), detail: String(detail) });

try {
  await page.goto(reviewLabUrl(), { waitUntil: "domcontentloaded", timeout: 180_000 });
  await waitForStreamlit(page, page.getByRole("heading", { name: "Review Intelligence Lab", exact: true }));

  let input = page.getByLabel("Input a review");
  let runButton = page.getByRole("button", { name: "Run Analysis", exact: true });
  await input.fill("   \n\t  ");
  await input.press("Tab");
  await waitForStreamlit(page, page.getByRole("heading", { name: "Review Intelligence Lab", exact: true }));
  runButton = page.getByRole("button", { name: "Run Analysis", exact: true });
  addCheck("Whitespace-only input remains disabled", !(await runButton.isEnabled()));
  await page.close();

  for (const item of cases) {
    page = await context.newPage();
    page.setDefaultTimeout(300_000);
    await page.goto(reviewLabUrl(), { waitUntil: "domcontentloaded", timeout: 180_000 });
    await waitForStreamlit(page, page.getByRole("heading", { name: "Review Intelligence Lab", exact: true }));
    input = page.getByLabel("Input a review");
    await input.fill(item.text);
    await input.press("Tab");
    await waitForStreamlit(page, page.getByRole("heading", { name: "Review Intelligence Lab", exact: true }));

    await page.waitForFunction(
      () => Array.from(document.querySelectorAll("button")).some(
        (button) => button.textContent?.trim() === "Run Analysis" && !button.disabled,
      ),
      null,
      { timeout: 120_000 },
    );
    runButton = page.getByRole("button", { name: "Run Analysis", exact: true });
    const enabled = await runButton.isEnabled();
    addCheck(`${item.id} enables analysis`, enabled);

    const started = Date.now();
    await runButton.click();
    await waitForStreamlit(page, page.getByRole("tab", { name: "Prediction" }));
    const latencySeconds = Math.round((Date.now() - started) / 100) / 10;

    const unavailable = await page.getByText("The complete v2 pipeline is not available", { exact: false }).count();
    const gateText = await page.locator('[data-testid="stMetric"]')
      .filter({ hasText: "v2 Gate" })
      .first()
      .innerText();
    const topicsText = await page.locator('[data-testid="stMetric"]')
      .filter({ hasText: "Selected Topics" })
      .first()
      .innerText();
    const gate = gateText.includes("no_complaint") ? "no_complaint" : gateText.includes("complaint") ? "complaint" : "unknown";

    addCheck(`${item.id} keeps complete v2 pipeline available`, unavailable === 0, gateText);
    addCheck(`${item.id} returns expected gate`, gate === item.expectedGate, gate);
    addCheck(`${item.id} returns legal topic state`, !topicsText.toLowerCase().includes("unavailable"), topicsText);
    if (item.expectedGate === "no_complaint") {
      addCheck(`${item.id} suppresses operational topics`, topicsText.includes("0 selected"), topicsText);
    }
    rows.push({
      id: item.id,
      characters: item.text.length,
      expected_gate: item.expectedGate,
      observed_gate: gate,
      topic_metric: topicsText.replaceAll("\n", " | "),
      latency_seconds: latencySeconds,
    });
    if (item.id === "CUSTOM_LONG") {
      await page.screenshot({ path: path.join(outDir, "custom_input_final_state.png"), fullPage: true });
    }
    await page.close();
  }
} catch (error) {
  addCheck("Browser execution completed", false, String(error));
  if (!page.isClosed()) {
    await page.screenshot({ path: path.join(outDir, "custom_input_failure.png"), fullPage: true }).catch(() => {});
  }
} finally {
  await browser.close();
}

const passed = checks.filter((item) => item.passed).length;
const summary = { total: checks.length, passed, failed: checks.length - passed, all_passed: passed === checks.length };
await fs.writeFile(
  path.join(outDir, "custom_input_e2e_results.json"),
  JSON.stringify({ summary, checks, cases: rows }, null, 2),
  "utf8",
);

const report = [
  "# Review Lab Custom-Input Browser Test",
  "",
  `Result: **${passed}/${checks.length} checks passed**.`,
  "",
  "These are software robustness checks, not an accuracy estimate.",
  "",
  "| Check | Result | Detail |",
  "|---|---|---|",
  ...checks.map((item) => `| ${item.name} | ${item.passed ? "PASS" : "FAIL"} | ${item.detail.replaceAll("|", "/").replaceAll("\n", " ")} |`),
];
await fs.writeFile(path.join(outDir, "CUSTOM_INPUT_E2E_REPORT.md"), `${report.join("\n")}\n`, "utf8");

console.log(JSON.stringify(summary, null, 2));
if (!summary.all_passed) {
  process.exitCode = 1;
}
