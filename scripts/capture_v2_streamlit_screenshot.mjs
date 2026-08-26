import { chromium } from "playwright";
import fs from "node:fs/promises";
import path from "node:path";

const url = process.env.STREAMLIT_URL || "http://127.0.0.1:8503";
const output = process.env.SCREENSHOT_OUT || path.resolve(
  "P2/software_engineering_materials/v2_final_20260807/screenshots/v2_review_intelligence_lab.png",
);
const outputDir = path.dirname(output);
const homeOutput = path.join(outputDir, "v2_home_overview.png");
const predictionOutput = path.join(outputDir, "v2_review_prediction_tab.png");
const mobileHomeOutput = path.join(outputDir, "v2_home_mobile.png");
const mobileHomeKpisOutput = path.join(outputDir, "v2_home_mobile_kpis.png");
const mobilePipelineOutput = path.join(outputDir, "v2_pipeline_mobile.png");
const mobilePipelineDetailOutput = path.join(outputDir, "v2_pipeline_mobile_detail.png");
const failureOutput = path.join(outputDir, "v2_ui_failure_debug.png");

await fs.mkdir(outputDir, { recursive: true });

async function waitForStreamlit(page, marker, timeout = 600_000) {
  await marker.waitFor({ state: "visible", timeout });
  await page.waitForFunction(
    () => document.querySelectorAll('[data-testid="stSkeleton"]').length === 0,
    null,
    { timeout },
  );
  const exceptions = await page.locator('[data-testid="stException"]').allTextContents();
  if (exceptions.length) {
    throw new Error(`Streamlit rendered an exception: ${exceptions.join(" | ")}`);
  }
}

async function readLayout(page) {
  return page.evaluate(() => ({
    viewport_width: window.innerWidth,
    document_scroll_width: document.documentElement.scrollWidth,
    body_scroll_width: document.body.scrollWidth,
  }));
}

const browser = await chromium.launch({
  headless: true,
  executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe",
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1200 }, deviceScaleFactor: 1 });
page.setDefaultTimeout(600_000);

try {
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 180_000 });
  await waitForStreamlit(
    page,
    page.getByText("Final v2 Controlled Model Claim", { exact: true }),
  );
  await page.getByText("0.7122", { exact: true }).first().waitFor({ state: "visible" });
  await page.waitForTimeout(1200);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: homeOutput, fullPage: true });

  const review = "The breakfast was cold，服务很慢，parking susah，dan tandas tidak bersih.";
  const labUrl = new URL(url);
  labUrl.searchParams.set("page", "Review Intelligence Lab");
  labUrl.searchParams.set("lab_mode", "Operational hybrid");
  labUrl.searchParams.set("demo_text", review);
  labUrl.searchParams.set("autorun", "true");
  await page.goto(labUrl.toString(), { waitUntil: "domcontentloaded", timeout: 180_000 });
  await waitForStreamlit(page, page.getByRole("tab", { name: "Prediction" }));
  await page.waitForTimeout(1200);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: predictionOutput, fullPage: true });

  await page.getByRole("tab", { name: "Two-Stage Pipeline" }).click();
  await waitForStreamlit(
    page,
    page.getByText("Complete v2 Two-Stage Complaint Pipeline", { exact: false }),
  );
  await page.waitForTimeout(800);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: output, fullPage: true });

  await page.setViewportSize({ width: 430, height: 932 });
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 180_000 });
  await waitForStreamlit(
    page,
    page.getByText("Final v2 Controlled Model Claim", { exact: true }),
  );
  await page.waitForTimeout(800);
  await page.screenshot({ path: mobileHomeOutput, fullPage: true });
  await page.getByText("0.7122", { exact: true }).first().scrollIntoViewIfNeeded();
  await page.waitForTimeout(500);
  await page.screenshot({ path: mobileHomeKpisOutput });
  const mobileHomeLayout = await readLayout(page);

  await page.goto(labUrl.toString(), { waitUntil: "domcontentloaded", timeout: 180_000 });
  await waitForStreamlit(page, page.getByRole("tab", { name: "Two-Stage Pipeline" }));
  await page.getByRole("tab", { name: "Two-Stage Pipeline" }).click();
  await page.getByText("Complete v2 Two-Stage Complaint Pipeline", { exact: false }).waitFor();
  await page.waitForTimeout(800);
  await page.screenshot({ path: mobilePipelineOutput, fullPage: true });
  await page.getByText("3. v2 multi-label topics", { exact: true }).scrollIntoViewIfNeeded();
  await page.waitForTimeout(500);
  await page.screenshot({ path: mobilePipelineDetailOutput });
  const mobilePipelineLayout = await readLayout(page);

  for (const [name, layout] of Object.entries({ mobile_home: mobileHomeLayout, mobile_pipeline: mobilePipelineLayout })) {
    if (layout.document_scroll_width > layout.viewport_width + 4 || layout.body_scroll_width > layout.viewport_width + 4) {
      throw new Error(`${name} has page-level horizontal overflow: ${JSON.stringify(layout)}`);
    }
  }

  console.log(JSON.stringify({
    home: homeOutput,
    prediction: predictionOutput,
    pipeline: output,
    mobile_home: mobileHomeOutput,
    mobile_home_kpis: mobileHomeKpisOutput,
    mobile_pipeline: mobilePipelineOutput,
    mobile_pipeline_detail: mobilePipelineDetailOutput,
    mobile_layout: {
      home: mobileHomeLayout,
      pipeline: mobilePipelineLayout,
    },
  }, null, 2));
} catch (error) {
  await page.screenshot({ path: failureOutput, fullPage: true }).catch(() => {});
  const exceptions = await page.locator('[data-testid="stException"]').allTextContents().catch(() => []);
  const tabs = await page.getByRole("tab").allTextContents().catch(() => []);
  const body = await page.locator("body").innerText().catch(() => "");
  console.error(JSON.stringify({
    message: String(error),
    url: page.url(),
    exceptions,
    tabs,
    body_excerpt: body.slice(0, 4000),
    screenshot: failureOutput,
  }, null, 2));
  process.exitCode = 1;
} finally {
  await browser.close();
}
