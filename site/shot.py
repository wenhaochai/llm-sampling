"""Screenshot exps/llm-sampling.html at 1280 and 375 px in EN and ZH; report horizontal scroll, drawn
figures, overlapping SVG text and console errors.  usage: shot.py SITE OUTDIR"""
import json, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
site, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
CHECK = """() => {
  const figs = [...document.querySelectorAll('figure.viz')].map(f => {
    const svg = f.querySelector('svg'); if (!svg) return {id: f.id, drawn: false};
    const ts = [...svg.querySelectorAll('text')].filter(t => t.getBBox().width > 0 && getComputedStyle(t).visibility !== 'hidden');
    const bb = ts.map(t => t.getBoundingClientRect()); const hits = [];
    for (let i = 0; i < bb.length; i++) for (let j = i + 1; j < bb.length; j++) {
      const a = bb[i], b = bb[j];
      if (a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1) hits.push([ts[i].textContent, ts[j].textContent]);
    }
    const r = svg.getBoundingClientRect(), fr = f.getBoundingClientRect();
    return {id: f.id, drawn: svg.querySelectorAll('path,rect,circle').length > 10, overlaps: hits.slice(0, 6), svgw: Math.round(r.width), figw: Math.round(fr.width)};
  });
  return {scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth, figs,
          record: document.querySelectorAll('#record table tr').length, qmap: document.querySelectorAll('#questions li').length};
}"""
with sync_playwright() as p:
    b = p.chromium.launch(args=["--allow-file-access-from-files"])
    for w in (1280, 375):
        for lang in ("en", "zh"):
            pg = b.new_page(viewport={"width": w, "height": 900})
            errs = []
            pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto((site / "exps/llm-sampling.html").as_uri() + f"?lang={lang}")
            pg.wait_for_timeout(2500)
            pg.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
            pg.wait_for_timeout(500)
            r = pg.evaluate(CHECK)
            print(w, lang, json.dumps(r, ensure_ascii=False), "errors:", [e for e in errs if "favicon" not in e][:5])
            pg.screenshot(path=str(out / f"page-{w}-{lang}.png"), full_page=True)
            for f in ("fig-m0", "fig-counter", "fig-frontier", "fig-adaptive", "pipeline"):
                pg.locator("#" + f).screenshot(path=str(out / f"{f}-{w}-{lang}.png"))
            pg.close()
    b.close()
