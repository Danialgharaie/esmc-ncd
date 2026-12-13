const { chromium } = require("playwright-core");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");
const names = require("./out/order.json");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  });
  try {
    const page = await browser.newPage({ offline: true });
    const errors = [];
    page.on("pageerror", (err) => errors.push(err.message));
    await page.goto(pathToFileURL("out/index.html").href);
    page.setDefaultTimeout(10000);
    const ready = async (k) => {
      await page.waitForFunction(
        (k) =>
          document.querySelector("aside [aria-current]")?.dataset.key === k &&
          document.querySelector("iframe").contentDocument?.documentElement
            ?.dataset.ncdReady === "true" &&
          document
            .querySelector("iframe")
            .contentDocument.title.startsWith(titles[k]),
        k,
      );
      assert.equal(
        await page.frameLocator("iframe").locator(".katex-error").count(),
        0,
      );
    };
    for (const k of names) {
      await page.locator('aside [data-key="' + k + '"]').click();
      await ready(k);
      console.log(k);
    }
    await page.locator("#leave").click();
    await ready("encoder");
    await page.locator('#related [data-key="sae"]').click();
    await ready("sae");
    await page.locator("#up").click();
    await ready("encoder");
    await page.locator("#whole").click();
    await ready("complete");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})();
