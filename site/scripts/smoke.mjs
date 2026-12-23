// The browser check before publishing: serves the static export as Pages will, opens it in a headless Chromium,
// loads the demo's index, searches it under a filter, reads a chart, and fails on any error on the page.
//   npm run build && npm run smoke
import { readFileSync } from "node:fs";
import { chromium } from "playwright";
import { start } from "./serve.mjs";

const expected = JSON.parse(readFileSync(new URL("../public/demo/expected.json", import.meta.url), "utf8"));
const meta = JSON.parse(readFileSync(new URL("../public/demo/meta.json", import.meta.url), "utf8"));
const port = 4321;
const server = await start(port);
const browser = await chromium.launch();
const fail = (m) => {
  throw new Error(m);
};
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await page.goto(`http://127.0.0.1:${port}/`);

  // before the engine is loaded, both 3D figures are drawn (flat, where there is no WebGL)
  for (const id of ["papers-field", "filter-field"]) {
    await page.getByTestId(id).scrollIntoViewIfNeeded();
    await page.getByTestId(id).locator("canvas").first().waitFor();
  }

  // the engine is not fetched until it is asked for
  const wasm = page.waitForResponse((r) => r.url().endsWith("/wasm/lodestone.wasm"));
  await page.getByRole("button", { name: /Load the index/ }).click();
  const w = await wasm;
  if (w.status() !== 200) fail(`lodestone.wasm: HTTP ${w.status()}`);
  if (!(w.headers()["content-type"] ?? "").startsWith("application/wasm")) fail(`lodestone.wasm served as ${w.headers()["content-type"]}`);
  const results = page.getByTestId("demo-results");
  await results.waitFor({ timeout: 30000 });
  if (!(await results.innerText()).includes(expected.checksum)) fail(`the page's index is not ${expected.checksum}`);

  // the third preset query without a filter gives the native engine's papers, in its order
  await page.getByLabel("Find papers like").selectOption("2");
  await page.getByLabel("In category").selectOption("-1");
  const native = expected.cases.find((c) => c.q === 2 && c.label === -1 && !c.range && c.plan === "auto");
  const titles = await results.locator("ol li a").allInnerTexts();
  const wanted = native.ids.map((i) => meta.titles[i].trim());
  if (JSON.stringify(titles.map((t) => t.trim())) !== JSON.stringify(wanted)) fail(`demo returned\n${titles.join("\n")}\nnot\n${wanted.join("\n")}`);

  // a date filter keeps to its range
  await page.getByLabel("First posted").selectOption("2018");
  const years = await results.locator("ol li span").allInnerTexts();
  if (!years.length || years.some((y) => Number(y.slice(0, 4)) < 2018)) fail(`papers before 2018 passed the filter: ${years}`);

  // a click on a pin searches from that paper; without WebGL there are no pins to click
  const field = page.getByTestId("papers-field");
  const pins = field.locator("canvas.pin-canvas");
  let picked = "no WebGL, so no pins to click";
  if (await pins.count()) {
    await page.getByLabel("First posted").selectOption({ index: 0 });
    await pins.scrollIntoViewIfNeeded();
    const box = await pins.boundingBox();
    const chosen = () => page.getByLabel("Find papers like").evaluate((s) => [s.value, s.selectedOptions[0].textContent.trim()]);
    await page.mouse.click(box.x + box.width * 0.4, box.y + box.height * 0.6);
    await page.waitForFunction(() => document.querySelector("[data-testid=demo-results] select").value === "-1", null, { timeout: 15000 });
    const [, title] = await chosen();
    const near = await results.locator("ol li a").allInnerTexts();
    if (near.length !== 10 || near.some((t) => t.trim() === title)) fail(`searching from "${title}" returned\n${near.join("\n")}`);
    picked = "a paper picked on the map can be searched from";
  }

  // a chart answers the keyboard, and the dataset can be switched
  await page.locator("#filters svg").first().focus();
  await page.keyboard.press("ArrowRight");
  await page.locator("#filters .tip").first().waitFor();
  await page.locator("#filters").getByRole("button", { name: "GloVe-100" }).click();
  if (await page.locator("#filters svg").first().isVisible()) fail("the first dataset is still shown");

  // no sideways scrolling on a phone
  await page.setViewportSize({ width: 375, height: 812 });
  const wide = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  if (wide > 0) fail(`the page is ${wide}px too wide at 375px`);

  if (errors.length) fail(`errors on the page:\n${errors.join("\n")}`);
  console.log(`smoke: index ${expected.checksum} loaded, filtered search matches the native engine, ${picked}, charts and phone width fine`);
} finally {
  await browser.close();
  server.close();
}
