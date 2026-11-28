"""Render site/pipeline_site.html and write its SVG inline into exps/llm-sampling.html, between the markers
<!-- pipeline:begin --> and <!-- pipeline:end -->. Class styles become attributes; the font is the page's own.

    PLAYWRIGHT_BROWSERS_PATH=/scratch/gpfs/KARTHIKN/wc9403/cache/ms-playwright \
      /scratch/gpfs/KARTHIKN/wc9403/project/frozen-critic/.venv-shot/bin/python site/export_pipeline.py --site <checkout>
"""
import argparse, os, re
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
JS = r"""() => {
  const svg = document.getElementById('fig');
  const S = { '': ['8', '400', '#1b1b1d'], h: ['9.6', '600', '#1b1b1d'], pool: ['8', '400', '#6b6b6b'], n: ['8', '600', '#fff'] };
  svg.querySelectorAll('text').forEach(t => {
    const c = t.getAttribute('class') || '', s = S[c] || S[''];
    t.removeAttribute('class');
    t.setAttribute('font-size', s[0]); t.setAttribute('font-weight', s[1]); t.setAttribute('fill', s[2]);
  });
  svg.removeAttribute('width'); svg.removeAttribute('height'); svg.removeAttribute('id');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'The task pipeline: measurement, counter, train judge, calibration, agent and final judge');
  svg.setAttribute('style', 'width:100%;height:auto;display:block;font-family:var(--font-chart, sans-serif)');
  return svg.outerHTML;
}"""

ap = argparse.ArgumentParser()
ap.add_argument("--site", required=True)
a = ap.parse_args()
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto("file://" + os.path.join(HERE, "pipeline_site.html"))
    pg.wait_for_function("document.title.startsWith('{')")
    out = pg.evaluate(JS)
    b.close()
out = re.sub(r"\s+xmlns=\"http://www.w3.org/2000/svg\"", "", out, count=1)
page = os.path.join(a.site, "exps/llm-sampling.html")
s = open(page, encoding="utf-8").read()
pat = re.compile(r"(<!-- pipeline:begin -->).*?(<!-- pipeline:end -->)", re.S)
assert len(pat.findall(s)) == 1
s = pat.sub(lambda m: m.group(1) + "\n    " + out + "\n    " + m.group(2), s)
open(page, "w", encoding="utf-8").write(s)
print("pipeline svg", len(out), "chars")
