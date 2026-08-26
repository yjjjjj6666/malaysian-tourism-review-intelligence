const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(
  "C:\\Users\\huahu\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\node\\node_modules\\playwright"
);

const root = path.resolve(__dirname, "..");
const url = process.argv[2] || "http://127.0.0.1:8507/";
const output = process.argv[3] || path.join(
  root,
  "P2",
  "software_engineering_materials",
  "v2_final_20260814",
  "screenshots",
  "final_v2_review_lab_live.png"
);
const metadataOutput = output.replace(/\.png$/i, ".json");
const chrome = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const review = "The breakfast was cold, \u670d\u52a1\u5f88\u6162, parking susah, dan tandas tidak bersih.";

async function main() {
  fs.mkdirSync(path.dirname(output), { recursive: true });
  const browser = await chromium.launch({
    executablePath: chrome,
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });

  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 1600 },
      deviceScaleFactor: 1,
      locale: "en-US",
    });
    const page = await context.newPage();
    page.setDefaultTimeout(180000);

    const launchUrl = new URL(url);
    launchUrl.searchParams.set("page", "Review Intelligence Lab");
    launchUrl.searchParams.set("demo_text", review);
    launchUrl.searchParams.set("autorun", "1");

    await page.goto(launchUrl.toString(), { waitUntil: "domcontentloaded", timeout: 60000 });
    await page.getByRole("heading", {
      name: "Malaysian Tourism Review Intelligence System",
    }).waitFor({ state: "visible", timeout: 180000 });

    await page.getByRole("heading", { name: "Review Intelligence Lab" }).waitFor();

    const input = page.getByLabel("Input a review", { exact: true });
    await input.waitFor({ state: "visible" });
    await input.fill(review);
    await input.press("Tab");
    await page.waitForTimeout(1500);

    const runButton = page.getByRole("button", { name: "Run Analysis", exact: true });
    if (!(await runButton.isEnabled())) {
      await page.screenshot({ path: output.replace(/\.png$/i, "_disabled_debug.png"), fullPage: false });
      throw new Error("Run Analysis remained disabled after filling the live text area.");
    }
    await runButton.click();

    await page.getByText("Selected topics:", { exact: false }).waitFor({
      state: "visible",
      timeout: 180000,
    });
    const selectedTopics = await page.getByText("Selected topics:", { exact: false }).first().innerText();

    await page.getByRole("tab", { name: "Two-Stage Pipeline", exact: true }).click();
    await page.getByRole("heading", {
      name: "Complete v2 Two-Stage Complaint Pipeline",
    }).waitFor({ state: "visible" });
    await page.waitForTimeout(800);

    await page.screenshot({ path: output, fullPage: false });

    const pageText = await page.locator("body").innerText();
    const metadata = {
      captured_at: new Date().toISOString(),
      url: launchUrl.toString(),
      source_app: "app_upgrade.py",
      screenshot_is_live_browser_output: true,
      input_review: review,
      selected_topics_text: selectedTopics,
      contains_complete_v2_pipeline: pageText.includes("Complete v2 Two-Stage Complaint Pipeline"),
      contains_gate_stage: pageText.includes("v2 complaint gate"),
      contains_topic_stage: pageText.includes("v2 multi-label topics"),
      viewport: { width: 1440, height: 1600 },
    };
    fs.writeFileSync(metadataOutput, JSON.stringify(metadata, null, 2) + "\n", "utf8");
    console.log(JSON.stringify({ output, metadataOutput, ...metadata }, null, 2));
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
