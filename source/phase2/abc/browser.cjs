// Headless local-only rendering for the report and the measured simulation data.
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require(fs.existsSync(path.resolve(__dirname,"../playwright-core/package.json"))
    ? "../playwright-core" : "playwright-core");
async function localPage(html, size, fn) {
  const bins = [process.env.CHROME, "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome","/usr/bin/chromium"].filter(x => x && fs.existsSync(x));
  const browser = await chromium.launch({headless:true,chromiumSandbox:true,executablePath:bins[0],
    args:["--disable-background-networking","--use-angle=swiftshader","--disable-gpu-compositing"]});
  try {
    const page = await browser.newPage({viewport:size,locale:"zh-CN"});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("console", m=> { if (m.type()==="error") errors.push(m.text()); });
    await page.route('**/*',route=>route.abort());
    await page.setContent(fs.readFileSync(html,"utf8"),{waitUntil:"load"});
    await page.evaluate(()=>document.fonts.ready);
    await fn(page);
    if (errors.length) throw Error(errors.join("\n"));
  } finally { await browser.close(); }
}
module.exports = {localPage};

