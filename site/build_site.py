"""Data files of the experiment page exps/llm-sampling.html ("Pushing the Accuracy-Compute Frontier of a Base Model"):
assets/data/lls-figs.js (figures, the epoch format of assets/article-charts.js) and assets/data/lls-record.js (the
experiment record). Regenerate rather than hand-edit.

    python3 -I site/build_site.py --site /path/to/website/checkout      (stdlib only; a vis node or a pilot CPU)

Sources
  fig-m0       figs/m0_pass.py, ported: the starter's pass rate per set (M0, wq w5518; Inkling 2 Mini, temperature 1.0,
               8 samples per problem, at most 32,768 tokens each), from results/m0_problems.jsonl (pass_rate after the
               2026-11-28 regrade), with a second panel: the share of each set's samples cut at 32k (field cut).
  fig-counter  figs/counter_check.py, ported: tokens the in-graph counter adds beyond prompt + generated - 1 per
               sequence, against extra samples per prompt (C0, wq w5522), results/counter_proto/{graph,eager}_n*.json,
               graph and eager points only (no fit line: the site draws no fit or reference lines unless the owner
               asks; the least-squares slope and intercept are printed for the Details fold).
  fig-budget   the starter's forward tokens per problem, ranked, one line each for dev lite, dev and final (the
               starter's total on a suite is its budget unit; the judge runs 1, 2, 4 and 8 units). Placeholder approved by the owner 2026-11-28:
               axes, legend and the status word Running while calibration (wq w5642 kept, w5658 running) measures it;
               its lines are added when the calibration has finished.
  fig-adaptive adaptive stopping on final, src/adaptive_sim.py (results/frontier/adaptive_{full,final}.json, no GPU):
               one policy, chosen on dev, against the frontier; approved by the owner 2026-11-29 (popup via the
               controller), then one policy instead of the Pareto set (owner: 「就是一个策略」).
  record       one row per main GPU job (M0, C0, calibration, the Snowball measurements, power sampling, the temperature
               frontier, the Pumpkin reference and agent runs' lease jobs); other compute = every other wq job of the
               project (smoke tests, the harness smoke, the Pumpkin lease smoke). Code = the public repo at the last
               origin/main commit made before the job started (30 s grace), github.com/wenhaochai/llm-sampling.
"""
import argparse, collections, datetime as dt, glob, json, os, subprocess, time
from zoneinfo import ZoneInfo

SITE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SITE_DIR)
WQJ = "/scratch/gpfs/KARTHIKN/wc9403/wq/jobs"
NY = ZoneInfo("America/New_York")
NOW = time.time()
E = lambda en, zh: {"en": en, "zh": zh}
# GM2 tones as in figs/m0_pass.py (blue 400 for dev, red 400 for final) and figs/counter_check.py (blue, light blue)
DEV, FINAL = "#669DF6", "#EE675C"
BLUE, LIGHT, GREY, RED = "#1A73E8", "#8AB4F8", "#9AA0A6", "#D93025"   # GM2 blue 600, blue 300, grey 500, red 600
REPO = "https://github.com/wenhaochai/llm-sampling"

NAMES = {"aime_old": "AIME 2000–2024", "aime_2025": "AIME 2025", "aime_2026": "AIME 2026", "brumo_2025": "BRUMO 2025",
         "smt_2025": "SMT 2025", "cmimc_2025": "CMIMC 2025", "hmmt_feb_2025": "HMMT Feb 2025", "hmmt_nov_2025": "HMMT Nov 2025",
         "hmmt_feb_2026": "HMMT Feb 2026", "beyond_aime": "BeyondAIME", "omni_math": "Omni-MATH",
         "apex_2025": "Apex 2025", "apex-shortlist": "Apex shortlist", "math500": "MATH500"}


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
    rows = jl(os.path.join(ROOT, "results/m0c_problems.jsonl"))   # M0c: Snowball base, wq w5757 (src/m0c_problems.py)
    g = collections.defaultdict(list)
    for r in rows:
        g[f"smallmath L{r['level']}" if r["pool"] == "smallmath" else r["pool"]].append(r)
    final = {"smallmath L3"}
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
           "quantity": [E("Pass rate", "通过率"), E("Samples cut at 4,096 tokens", "在 4,096 token 处截断的样本占比")],
           "cols": 2, "widths": [1.78, 1], "height": 16 * n,
           "legend": [[E("Dev pool", "dev 来源"), DEV, "box"], [E("Final set", "final 集"), FINAL, "box"]],
           "panels": [p1, p2]}
    # numbers for the page's Details folds
    fin = [r for r in rows if r["pool"] == "smallmath" and str(r["level"]) == "3"]
    ids = lambda f: {json.loads(l)["id"] for l in open(os.path.join(ROOT, "data", f))}
    by = {r["id"]: r for r in rows}
    dev, lite = ids("dev_v3.jsonl"), ids("dev_lite_v3.jsonl")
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
         "marks": [{"type": "rings", "color": LIGHT, "pts": pts["eager"]},
                   {"type": "dots", "color": BLUE, "r": 2.6, "pts": pts["graph"]}]}
    fig = {"title": E("Forward-token counter", "前向 token 计数器"),
           "quantity": E("Counted tokens beyond prompt and output", "超出提示与输出的计数 token"),
           "xlabel": E("Extra samples drawn", "额外抽取的样本数"), "cols": 1, "height": 200,
           "legend": [[E("CUDA graphs", "CUDA graph"), BLUE, "dot"], [E("Eager", "eager 模式"), LIGHT, "ring"]], "panels": [p]}
    return fig, {"slope": round(a, 2), "intercept": round(b, 1), "points": pts, "seconds_warmup": {f"{k[0]}_n{k[1]}": v for k, v in sec.items()}}


# ------------------------------------------------------------------------------------------------------------ fig 3
def fig_frontier():
    """The baseline frontier per suite (results/frontier/frontier.json, src/frontier_fit.py over wq w5763): majority voting
    over k of 16 samples cut at L tokens; the running maximum of accuracy over forward tokens (start-up not counted), as a
    step; the starter (k = 1, no cut) as a dot."""
    res = json.load(open(os.path.join(ROOT, "results/frontier/frontier.json")))
    panels, stats = [], {}
    for key, label in (("lite", E("Dev lite", "dev lite")), ("full", E("Dev", "dev")), ("final", E("Final", "final"))):
        pts = sorted((p["tokens"], p["accuracy"]) for p in res[key]["all"])
        step, best = [], -1
        for t, acc in pts:
            if acc > best:
                if step:
                    step.append([t, step[-1][1]])
                step.append([t, acc]); best = acc
        hi = pts[-1][0] * 1.3
        step.append([hi, best])
        top = max(q["L"] for q in res[key]["all"])
        s0 = next(p for p in res[key]["all"] if p["k"] == 1 and p["L"] == top and p.get("T", 1.0) == 1.0)   # the starter samples at T = 1.0
        lo = min(t for t, _ in pts) / 1.3
        ticks = [[v, n] for v, n in ((1e4, "10k"), (1e5, "100k"), (1e6, "1M"), (1e7, "10M")) if lo <= v <= hi]
        panels.append({"xlim": [lo, hi], "xlog": True, "ylim": [0, 0.8], "label": label, "xticks": ticks,
                       "yticks": [[v, f"{v:.1f}"] for v in (0, 0.2, 0.4, 0.6, 0.8)],
                       "marks": [{"type": "line", "color": BLUE, "width": 2, "pts": step},
                                 {"type": "dots", "color": FINAL, "r": 4, "pts": [[s0["tokens"], s0["accuracy"]]]}]})
        f = res[key]["frontier"][-1]
        stats[key] = {"starter": [round(s0["tokens"]), round(s0["accuracy"], 3)], "top": [round(f["tokens"]), round(f["accuracy"], 3), f["k"], f["L"]]}
    fig = {"title": E("Majority-vote frontier", "多数投票前沿"), "quantity": E("Accuracy", "准确率"),
           "xlabel": E("Forward tokens", "前向 token"), "cols": 3, "height": 190,
           "legend": [[E("Frontier", "前沿"), BLUE, "line"], [E("Starter", "starter"), FINAL, "dot"]], "panels": panels}
    return fig, stats


# ------------------------------------------------------------------------------------------------------------ fig 4
def fig_adaptive():
    """Adaptive stopping on final (src/adaptive_sim.py over the x16 banks at four temperatures, no GPU): of 432 policies
    (T, cut L, batch B, stop at m agreeing answers with a clear lead, at most K samples) one is chosen on dev, the largest
    margin over the dev frontier (results/frontier/adaptive_full.json), and drawn as one dot at its final accuracy and
    tokens against the majority-vote frontier of fig-frontier, from 200k tokens on (owner 2026-11-29: 「就是一个策略」)."""
    res = json.load(open(os.path.join(ROOT, "results/frontier/frontier.json")))["final"]
    key = lambda q: (q["T"], q["L"], q["B"], q["m"], q["K"])
    dev = json.load(open(os.path.join(ROOT, "results/frontier/adaptive_full.json")))
    fin = {key(q): q for q in json.load(open(os.path.join(ROOT, "results/frontier/adaptive_final.json")))}
    pick = max(dev, key=lambda q: q["margin"])
    q = fin[key(pick)]
    lo, hi = 2e5, 2.5e6
    step, best = [], -1
    for t, acc in sorted((r["tokens"], r["accuracy"]) for r in res["all"]):
        if acc > best:
            if step:
                step.append([t, step[-1][1]])
            step.append([t, acc]); best = acc
    step.append([hi, best])
    before = [r for r in step if r[0] < lo]
    line = ([[lo, before[-1][1]]] if before else []) + [r for r in step if r[0] >= lo]
    panel = {"xlim": [lo, hi], "xlog": True, "ylim": [0.4, 0.8], "label": E("Final", "final"),
             "xticks": [[3e5, "300k"], [1e6, "1M"]], "yticks": [[v, f"{v:.1f}"] for v in (0.4, 0.5, 0.6, 0.7)],
             "marks": [{"type": "line", "color": BLUE, "width": 2, "pts": line},
                       {"type": "dots", "color": RED, "r": 4, "pts": [[round(q["tokens"]), round(q["acc"], 4)]]}]}
    fig = {"title": E("Adaptive stopping on final", "final 上的自适应停止"), "quantity": E("Accuracy", "准确率"),
           "xlabel": E("Forward tokens", "前向 token"), "cols": 1, "height": 220,
           "legend": [[E("Majority-vote frontier", "多数投票前沿"), BLUE, "line"],
                      [E("Adaptive stopping", "自适应停止"), RED, "dot"]], "panels": [panel]}
    return fig, {"policy": key(pick), "dev": [round(pick["tokens"]), round(pick["acc"], 3), round(pick["margin"], 1)],
                 "final": [round(q["tokens"]), round(q["acc"], 3), round(q["margin"], 1)],
                 "dev_ties": sorted(key(r) for r in dev if r["margin"] >= pick["margin"] - 0.05)}

# ------------------------------------------------------------------------------------------------------------ record
def iso(ts):
    return dt.datetime.fromtimestamp(ts, NY).strftime("%Y-%m-%dT%H:%M%z")


MAIN = {  # wq id: (setup, figure or question)
    5518: (E("Inkling 2 Mini, 8 samples per problem", "Inkling 2 Mini，每题 8 个样本"), {"figs": []}),
    5522: (E("Forward-token counter on Inkling 2 Mini", "Inkling 2 Mini 上的前向 token 计数器"), {"figs": [[None, "fig-counter"]]}),
    5642: (E("Inkling starter tokens, chunks of four", "Inkling starter token，每 4 题一组"), {"figs": []}),
    5658: (E("Inkling starter tokens, continuous refill", "Inkling starter token，连续补位"), {"figs": []}),
    5723: (E("Qwen3.5-4B-Base, 8 samples per problem", "Qwen3.5-4B-Base，每题 8 个样本"), {"figs": []}),
    5749: (E("Snowball base, three prompt formats", "Snowball base，三种提示格式"), {"figs": []}),
    5757: (E("Snowball base, 8 samples per problem", "Snowball base，每题 8 个样本"), {"figs": [[None, "fig-m0"]]}),
    5763: (E("Snowball base, 16 samples per problem", "Snowball base，每题 16 个样本"), {"figs": [[None, "fig-frontier"]]}),
    5778: (E("Judge meter on Snowball, start-up paused", "Snowball 上的 judge 计数器，暂停启动计数"), {"figs": [[None, "fig-counter"]]}),
    5799: (E("Judge run on the local node, meter peak check", "本地节点 judge 运行，计数器峰值检查"), {"figs": []}),
    5806: (E("Reference run 25, train call", "参考运行 25，train 调用"), {"figs": []}),
    5810: (E("Reference run 25, final call", "参考运行 25，final 调用"), {"figs": []}),
    5821: (E("Power sampling on dev lite, 3 and 10 MCMC steps", "dev lite 上的 power sampling，3 与 10 步 MCMC"), {"figs": []}),
    5829: (E("One sample at temperature 0.25", "温度 0.25 下单个样本"), {"figs": []}),
    5830: (E("Power sampling on final, 3 MCMC steps", "final 上的 power sampling，3 步 MCMC"), {"figs": []}),
    5851: (E("Snowball base, 16 samples at temperature 0.25", "Snowball base，温度 0.25 下 16 个样本"), {"figs": [[None, "fig-frontier"]]}),
    5852: (E("Snowball base, 16 samples at temperature 0.5", "Snowball base，温度 0.5 下 16 个样本"), {"figs": [[None, "fig-frontier"]]}),
    5853: (E("Snowball base, 16 samples at temperature 0.75", "Snowball base，温度 0.75 下 16 个样本"), {"figs": [[None, "fig-frontier"]]}),
    5839: (E("Agent run 1, train call", "agent 运行 1，train 调用"), {"figs": []}),
    5840: (E("Agent run 1, agent lease", "agent 运行 1，agent 租约"), {"figs": []}),
    6120: (E("Agent run 2, train call", "agent 运行 2，train 调用"), {"figs": []}),
    6165: (E("Agent run 3, train call", "agent 运行 3，train 调用"), {"figs": []}),
    6184: (E("Agent run 4, train call", "agent 运行 4，train 调用"), {"figs": []}),
    6260: (E("Agent run 5, train call 1", "agent 运行 5，第 1 次 train 调用"), {"figs": []}),
    6853: (E("Agent run 5, train call 2", "agent 运行 5，第 2 次 train 调用"), {"figs": []}),
    6888: (E("Agent run 5, train call 3", "agent 运行 5，第 3 次 train 调用"), {"figs": []}),
}


def commits():
    """[(commit time, full sha)] of origin/main, oldest first: the code links point only at pushed commits."""
    out = subprocess.run(["git", "-C", ROOT, "log", "--format=%ct %H", "origin/main"], capture_output=True, text=True, check=True).stdout
    return sorted((int(t), h) for t, h in (l.split() for l in out.splitlines()))


def code_at(cs, ts):
    """The repo at the last origin/main commit made before ts (30 s grace: a commit made as the job was submitted)."""
    before = [h for t, h in cs if t <= ts + 30]
    return f"{REPO}/tree/{before[-1]}" if before else REPO
PROJECTS = ("llm-sampling", "fcs2-llm-sampling", "Pumpkin-lease")   # Pumpkin-lease: Pumpkin lease jobs (smoke, reference and agent runs)


def jobs():
    out = []
    for d in os.listdir(WQJ):
        if not d.isdigit() or int(d) < 5500:   # the project's jobs start at w5514; skip reading thousands of older records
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
    rows, cost, cs = [], {"main": [0.0, 0], "other": [0.0, 0]}, commits()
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
        rows.append({"setup": setup, "job": f"w{i}", "gpus": g, "hours": round(h, 2), "url": "none",
                     "code": code_at(cs, segs[0][0] if segs else s["submitted"]),
                     "segments": [[iso(a), iso(b) if b else None] for a, b in segs], "submitted": iso(s["submitted"]),
                     "state": {"running": "running", "queued": "queued", "cancelled": "stopped", "failed": "failed"}.get(st, ""),
                     **where})
    return {"rows": rows, "cost": {k: {"h100_hours": round(v[0], 1), "jobs": v[1]} for k, v in cost.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    a = ap.parse_args()
    m0, m0s = fig_m0()
    ctr, cs = fig_counter()
    fr, frs = fig_frontier()
    ad, ads = fig_adaptive()
    F = {"fig-m0": m0, "fig-counter": ctr, "fig-frontier": fr, "fig-adaptive": ad}
    R = record()
    head = "/* Generated by llm-sampling site/build_site.py; regenerate rather than hand-edit. */\n"
    d = os.path.join(a.site, "assets/data")
    open(os.path.join(d, "lls-figs.js"), "w").write(head + "window.LLS_FIGS = " + json.dumps(F, ensure_ascii=False, separators=(",", ":")) + ";\n")
    open(os.path.join(d, "lls-record.js"), "w").write(head + "window.LLS_RECORD = " + json.dumps(R, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("fig-m0:", json.dumps({k: v for k, v in m0s.items() if k != "sets"}))
    print("fig-counter:", json.dumps(cs))
    print("fig-frontier:", json.dumps(frs))
    print("fig-adaptive:", json.dumps(ads))
    print("record:", [(r["job"], r["hours"], r["state"], r["code"].rsplit("/", 1)[-1][:9]) for r in R["rows"]], R["cost"])


if __name__ == "__main__":
    main()
