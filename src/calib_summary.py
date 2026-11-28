"""Summarize the calibration (results/calibrate): per suite, the starter's accuracy and forward tokens, and the K=4 budget.
Forward tokens of one starter sample = prompt + generated - 1 (C0); a run adds 8 engine start-ups (one per GPU, 57,875
each, measured). A problem without a result (the run was cut) counts at the context limit, 262,144 tokens.
Writes results/calibrate/summary.json."""
import glob, json, statistics as st
STARTUP, ENGINES, K, CONTEXT = 57875, 8, 4, 262144
rows = {}
for f in glob.glob("results/calibrate/done/c*.jsonl"):
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
for f in glob.glob("results/calibrate/done/p*.json"):
    r = json.load(open(f)); rows[r["id"]] = r
out = {}
for suite, path in (("lite", "data/dev_lite_v2.jsonl"), ("full", "data/dev_v2.jsonl"), ("final", "data/final_v2.jsonl")):
    probs = [json.loads(l) for l in open(path)]
    toks, correct, missing, gens = 0, 0, [], []
    for p in probs:
        r = rows.get(p["id"])
        if r is None:
            missing.append(p["id"]); toks += CONTEXT; continue
        t = r["prompt_tok"] + r["gen_tok"] - 1
        toks += t; correct += r["correct"]; gens.append(r["gen_tok"])
    starter = toks + ENGINES * STARTUP
    out[suite] = dict(problems=len(probs), accuracy=correct / len(probs), correct=correct, missing=missing,
                      starter_forward_tokens=starter, budget_tokens=K * starter, mean_gen=st.mean(gens),
                      median_gen=st.median(gens), max_gen=max(gens),
                      cut=sum(rows[p["id"]]["finish"] == "length" for p in probs if p["id"] in rows))
    print(suite, json.dumps({k: v for k, v in out[suite].items()}))
json.dump(out, open("results/calibrate/summary.json", "w"), indent=1)
