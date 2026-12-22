// Renders the CC0 SVG decks to PNG sheets (13 ranks x 4 suits, 250x350 per card).
// usage: node render_deck.cjs <package images dir> <output dir>
// A real browser is needed: cairosvg ignores the viewBox of <symbol>.
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const [src, out] = process.argv.slice(2);
const W = 250, H = 350;

(async () => {
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 13 * W, height: 4 * H } });
  for (const variant of ["2color", "2color-bf", "4color", "4color-bf"]) {
    const cards = [..."SHDC"].flatMap((s) => [..."A23456789TJQK"].map((r) => {
      const svg = fs.readFileSync(path.join(src, variant, `${r}${s}.svg`)).toString("base64");
      return `<img width=${W} height=${H} src="data:image/svg+xml;base64,${svg}">`;
    }));
    await page.setContent(`<style>body{margin:0;display:grid;grid-template-columns:repeat(13,${W}px)}img{display:block}</style>${cards.join("")}`);
    await page.waitForFunction(() => [...document.images].every((i) => i.complete));
    await page.screenshot({ path: path.join(out, `${variant}.png`) });
  }
  await browser.close();
})();
