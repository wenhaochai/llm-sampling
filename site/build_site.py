"""Data files of the experiment page exps/llm-sampling.html ("Sampling Inkling 2 Mini at a Fixed Budget"):
assets/data/lls-figs.js (figures, the epoch format of assets/article-charts.js) and assets/data/lls-record.js (the
experiment record). Regenerate rather than hand-edit.

    python3 -I site/build_site.py --site /path/to/website/checkout      (stdlib only; a vis node or a pilot CPU)

Sources
  fig-m0       figs/m0_pass.py, ported: the starter's pass rate per set (M0, wq w5518; Inkling 2 Mini, temperature 1.0,
               8 samples per problem, at most 32,768 tokens each), from results/m0_problems.jsonl (pass_rate after the
               2026-11-28 regrade), with a second panel: the share of each set's samples cut at 32k (field cut).
  fig-counter  figs/counter_check.py, ported: tokens the in-graph counter adds beyond prompt + generated - 1 per
               sequence, against extra samples per prompt (C0, wq w5522), results/counter_proto/{graph,eager}_n*.json,
               with the least-squares line through both modes.
  record       one row per main GPU job (M0, C0, calibration v1 and v2); other compute = every other wq job of the
               project (smoke tests, the harness smoke, the Pumpkin lease smoke).
"""
import argparse, collections, datetime as dt, glob, json, os, time
from zoneinfo import ZoneInfo

SITE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SITE_DIR)
WQJ = "/scratch/gpfs/KARTHIKN/wc9403/wq/jobs"
NY = ZoneInfo("America/New_York")
NOW = time.time()
E = lambda en, zh: {"en": en, "zh": zh}
# GM2 tones as in figs/m0_pass.py (blue 400 for dev, red 400 for final) and figs/counter_check.py (blue, light blue)
DEV, FINAL = "#669DF6", "#EE675C"
BLUE, LIGHT, GREY = "#1A73E8", "#8AB4F8", "#9AA0A6"

NAMES = {"aime_old": "AIME 2000–2024", "aime_2025": "AIME 2025", "aime_2026": "AIME 2026", "brumo_2025": "BRUMO 2025",
         "smt_2025": "SMT 2025", "cmimc_2025": "CMIMC 2025", "hmmt_feb_2025": "HMMT Feb 2025", "hmmt_nov_2025": "HMMT Nov 2025",
         "hmmt_feb_2026": "HMMT Feb 2026", "beyond_aime": "BeyondAIME", "omni_math": "Omni-MATH",
         "apex_2025": "Apex 2025", "apex-shortlist": "Apex shortlist"}


def set_name(key):
    if key.startswith("smallmath L"):
        lv = key.split("L")[1]
        return E(f"smallmath level {lv}", f"smallmath 第 {lv} 级")
    if key.startswith("arxivmath-"):
        m = key.split("-")[1]
        return E(f"arXivMath {m[:2]}/{m[2:]}", f"arXivMath {m[:2]}/{m[2:]}")
    return E(NAMES[key], NAMES[key])


def jl(p):
    return [json.loads(l) for l in open(p)]


# ------------------------------------------------------------------------------------------------------------ fig 1
def fig_m0():
    rows = jl(os.path.join(ROOT, "results/m0_problems.jsonl"))
    g = collections.defaultdict(list)
    for r in rows:
        g[f"smallmath L{r['level']}" if r["pool"] == "smallmath" else r["pool"]].append(r)
    final = {"smallmath L4", "smallmath L5", "smallmath L6"}
    items = sorted(((sum(r["pass_rate"] for r in v) / len(v), sum(r["cut"] for r in v) / len(v), k, len(v)) for k, v in g.items()),
                   key=lambda t: (-t[0], t[2]))
    n = len(items)
    names = [set_name(k) for _, _, k, _ in items]
    labels = [E(f"{nm['en']} ({c})", f"{nm['zh']}（{c}）") for nm, (_, _, _, c) in zip(names, items)]
    col = lambda k: FINAL if k in final else DEV
    ylim = [-n + 0.4, 0.6]

    def panel(idx, xlim, xticks, with_labels):
        marks = []
        for color in (DEV, FINAL):
            pts = [[-i, 0, it[idx]] for i, it in enumerate(items) if col(it[2]) == color]
            marks.append({"type": "hbars", "color": color, "w": 0.66, "pts": pts})
        if with_labels:
            marks.append({"type": "text", "color": "var(--ink-2)", "anchor": "end", "size": 10.5,
                          "pts": [[-0.03, -i] for i in range(n)], "labels": labels})
        return {"xlim": xlim, "ylim": ylim, "xticks": xticks, "yticks": [], "marks": marks,
                "rows": [{"y": -i, "name": E(f"{names[i]['en']} · {it[3]} problems", f"{names[i]['zh']} · {it[3]} 道题"),
                          "pts": [[it[idx], col(it[2])]]} for i, it in enumerate(items)]}

    ticks = [[0, "0"], [0.25, "0.25"], [0.5, "0.5"], [0.75, "0.75"], [1.0, "1"]]
    p1 = panel(0, [-0.78, 1.0], ticks, True)
    p2 = panel(1, [0, 1.0], [[0, "0"], [0.5, "0.5"], [1.0, "1"]], False)
    fig = {"title": E("Starter pass rate per set", "各题集上 starter 的通过率"),
           "quantity": [E("Pass rate", "通过率"), E("Samples cut at 32k tokens", "在 32k token 处截断的样本占比")],
           "cols": 2, "widths": [1.78, 1], "height": 16 * n,
           "legend": [[E("Dev pool", "dev 来源"), DEV, "box"], [E("Final set", "final 集"), FINAL, "box"]],
           "panels": [p1, p2]}
    # numbers for the page's Details folds
    fin = [r for r in rows if r["pool"] == "smallmath" and r["level"] >= 4]
    ids = lambda f: {json.loads(l)["id"] for l in open(os.path.join(ROOT, "data", f))}
    by = {r["id"]: r for r in rows}
    dev, lite = ids("dev_v1.jsonl"), ids("dev_lite_v1.jsonl")
    mean = lambda xs, k: sum(r[k] for r in xs) / len(xs)
    stats = {"problems": len(rows), "samples": sum(r["n"] for r in rows), "pass": round(mean(rows, "pass_rate"), 3),
             "cut": round(mean(rows, "cut"), 3),
             "final": {"n": len(fin), "pass": round(mean(fin, "pass_rate"), 3), "band": sum(0.1 <= r["pass_rate"] <= 0.9 for r in fin),
                       "zero": sum(r["pass_rate"] == 0 for r in fin), "pass_at_8": round(sum(r["pass_rate"] > 0 for r in fin) / len(fin), 3),
                       "cut": round(mean(fin, "cut"), 3), "mean_tok": round(mean(fin, "mean_tok"))},
             "dev": {"n": len(dev), "pass": round(mean([by[i] for i in dev], "pass_rate"), 3)},
             "lite": {"n": len(lite), "pass": round(mean([by[i] for i in lite], "pass_rate"), 3)},
             "sets": {k: (round(p, 3), round(c, 3), m) for p, c, k, m in items}}
    return fig, stats


# ------------------------------------------------------------------------------------------------------------ fig 2
def fig_counter():
    R = os.path.join(ROOT, "results/counter_proto")
    pts, sec = {}, {}
    for mode in ("graph", "eager"):
        xs = []
        for f in sorted(glob.glob(os.path.join(R, f"{mode}_n*.json"))):
            r = json.load(open(f))
            n = r["n"]
            xs.append([16 * (n - 1), r["counted"] - (r["prompt_tokens"] + r["generated"] - 16 * n)])
            sec[(mode, n)] = (round(r["seconds"], 1), r["warmup_counted"])
        pts[mode] = sorted(xs)
    allp = pts["graph"] + pts["eager"]
    mx, my = sum(p[0] for p in allp) / len(allp), sum(p[1] for p in allp) / len(allp)
    a = sum((p[0] - mx) * (p[1] - my) for p in allp) / sum((p[0] - mx) ** 2 for p in allp)
    b = my - a * mx
    p = {"xlim": [-6, 120], "ylim": [0, 4400], "xticks": [[0, "0"], [16, "16"], [48, "48"], [112, "112"]],
         "yticks": [[v, f"{v:,}"] for v in range(0, 4001, 1000)],
         "marks": [{"type": "line", "color": GREY, "width": 1.4, "alpha": 1.0, "pts": [[0, round(b, 1)], [112, round(b + 112 * a, 1)]]},
                   {"type": "rings", "color": LIGHT, "pts": pts["eager"]},
                   {"type": "dots", "color": BLUE, "r": 2.6, "pts": pts["graph"]}]}
    fig = {"title": E("Forward-token counter", "前向 token 计数器"),
           "quantity": E("Counted tokens beyond prompt and output", "超出提示与输出的计数 token"),
           "xlabel": E("Extra samples drawn", "额外抽取的样本数"), "cols": 1, "height": 200,
           "legend": [[E("CUDA graphs", "CUDA graph"), BLUE, "dot"], [E("Eager", "eager 模式"), LIGHT, "ring"],
                      [E("Least-squares line", "最小二乘直线"), GREY, "line"]], "panels": [p]}
    return fig, {"slope": round(a, 2), "intercept": round(b, 1), "points": pts, "seconds_warmup": {f"{k[0]}_n{k[1]}": v for k, v in sec.items()}}


# ------------------------------------------------------------------------------------------------------------ record
def iso(ts):
    return dt.datetime.fromtimestamp(ts, NY).strftime("%Y-%m-%dT%H:%M%z")


MAIN = {  # wq id: (setup, figure or question)
    5518: (E("Starter, 8 samples per problem", "starter，每题 8 个样本"), {"figs": [[None, "fig-m0"]]}),
    5522: (E("Forward-token counter, graphs and eager", "前向 token 计数器，graph 与 eager"), {"figs": [[None, "fig-counter"]]}),
    5642: (E("Starter budget, problems in chunks of four", "starter 预算，每 4 题一组"), {"q": "h-q3"}),
    5658: (E("Starter budget, continuous refill", "starter 预算，连续补位"), {"q": "h-q3"}),
}
PROJECTS = ("llm-sampling", "Pumpkin-lease")   # Pumpkin-lease: the 8-H100 lease smoke of the Pumpkin-della port (P1)


def jobs():
    out = []
    for d in os.listdir(WQJ):
        if not d.isdigit():
            continue
        try:
            s, t = json.load(open(os.path.join(WQJ, d, "spec.json"))), json.load(open(os.path.join(WQJ, d, "state.json")))
        except (OSError, ValueError):
            continue
        if s.get("project") not in PROJECTS:
            continue
        hist = t.get("history") or ([{"start": t["start"], "end": t.get("end")}] if t.get("start") else [])
        segs = [(h["start"], h.get("end")) for h in hist if h.get("start")]
        if t.get("state") == "running" and t.get("start") and not any(abs(a - t["start"]) < 1 for a, _ in segs):
            segs.append((t["start"], None))
        out.append((int(d), s, t, segs))
    return sorted(out)


def record():
    rows, cost = [], {"main": [0.0, 0], "other": [0.0, 0]}
    for i, s, t, segs in jobs():
        g = s.get("gpus") or 0
        h = sum(((b or NOW) - a) / 3600 for a, b in segs)
        kind = "main" if i in MAIN else "other"
        cost[kind][0] += g * h
        cost[kind][1] += 1
        if i not in MAIN:
            continue
        setup, where = MAIN[i]
        st = t.get("state")
        rows.append({"setup": setup, "job": f"w{i}", "gpus": g, "hours": round(h, 2), "url": "none", "code": "",
                     "segments": [[iso(a), iso(b) if b else None] for a, b in segs], "submitted": iso(s["submitted"]),
                     "state": {"running": "running", "queued": "queued", "cancelled": "stopped", "failed": "failed"}.get(st, ""),
                     **where, **({} if "figs" in where else {"figs": []})})
    return {"rows": rows, "cost": {k: {"h100_hours": round(v[0], 1), "jobs": v[1]} for k, v in cost.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    a = ap.parse_args()
    m0, m0s = fig_m0()
    ctr, cs = fig_counter()
    F = {"fig-m0": m0, "fig-counter": ctr}
    R = record()
    head = "/* Generated by llm-sampling site/build_site.py; regenerate rather than hand-edit. */\n"
    d = os.path.join(a.site, "assets/data")
    open(os.path.join(d, "lls-figs.js"), "w").write(head + "window.LLS_FIGS = " + json.dumps(F, ensure_ascii=False, separators=(",", ":")) + ";\n")
    open(os.path.join(d, "lls-record.js"), "w").write(head + "window.LLS_RECORD = " + json.dumps(R, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("fig-m0:", json.dumps({k: v for k, v in m0s.items() if k != "sets"}))
    print("fig-counter:", json.dumps(cs))
    print("record:", [(r["job"], r["hours"], r["state"]) for r in R["rows"]], R["cost"])


if __name__ == "__main__":
    main()
