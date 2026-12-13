const pw = require("playwright-core"),
  fs = require("fs"),
  { execFileSync: exec } = require("child_process");
(async () => {
  let b = await pw.chromium.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  });
  try {
    let names = require("./out/order.json");
    for (let folder of ["png", "svg", "pdf"])
      fs.mkdirSync("out/" + folder, { recursive: true });
    async function run(name) {
      let p = await b.newPage({
        viewport: { width: 1600, height: 800 },
        deviceScaleFactor: 2,
      });
      let errors = [];
      p.on("pageerror", (e) => errors.push(e.message));
      await p.goto(require("url").pathToFileURL("out/" + name + ".html").href);
      await p.waitForSelector("html[data-ncd-ready=true]", { timeout: 45000 });
      let [w, h] = await p.evaluate(() => {
        let c = document.querySelector(".ncd-camera");
        return [c.offsetWidth, c.offsetHeight];
      });
      await p.setViewportSize({ width: w, height: h });
      await p.waitForTimeout(160);
      await p.evaluate(() => {
        document.querySelector(".ncd-camera").style.transform = "none";
      });
      await p.evaluate(() => {
        for (let e of document.querySelectorAll("body *"))
          if (
            e.children.length === 0 &&
            e.textContent.includes("click a row to lock") &&
            e.tagName !== "SCRIPT"
          )
            e.style.visibility = "hidden";
      });
      let result = await p.evaluate(() => [
        document.querySelectorAll("tr").length - 1,
        document.querySelectorAll(".katex-error").length,
        document.querySelectorAll(".katex").length,
      ]);
      if (result[0] < 1 || result[1] || errors.length)
        throw Error(name + JSON.stringify([errors, result]));
      let key = String(names.indexOf(name) + 1).padStart(2, "0") + "-" + name;
      await p.screenshot({ path: "out/png/" + key + ".png" });
      await p.emulateMedia({ media: "screen" });
      await p.addStyleTag({
        content:
          "@page{margin:0;size:" +
          w +
          "px " +
          h +
          "px} *{-webkit-print-color-adjust:exact!important} .ncd-camera{transform:none!important;will-change:auto!important}",
      });
      await p.pdf({
        path: "out/pdf/" + key + ".pdf",
        preferCSSPageSize: true,
        printBackground: true,
        pageRanges: "1",
      });
      exec("pdftocairo", [
        "-svg",
        "out/pdf/" + key + ".pdf",
        "out/svg/" + key + ".svg",
      ]);
      console.log(key, w, h, result);
      await p.close();
    }
    for (let i = 0; i < names.length; i += 2)
      await Promise.all(names.slice(i, i + 2).map(run));
  } finally {
    await b.close();
  }
})();
