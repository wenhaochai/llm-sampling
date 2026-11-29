"""C0d: the judge's meter as the judge installs it (fcs2 tasks/llm_sampling/judge/runner/prepare.py constants and
_judge_meter.py), on Snowball DP8+EP with vLLM's default executor. Builds <work>/run/vllm = the env's vLLM with the meter
call in GrugMoeForCausalLM.forward and the Worker pause wrappers, runs src/measure_dp.py with PYTHONPATH=<work>/run and
JUDGE_METER_FILE set, then compares the sum of the meter files (one per process that ran the model) with the engine's
prompt-once + generated tokens summed over ranks. Start-up should now add about 0.
    python src/meter_check.py --work /path/to/tmp --tag c0d_snowball
"""
import argparse, glob, gzip, importlib.util, json, os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = "/scratch/gpfs/KARTHIKN/wc9403/project/fcs2-llm-sampling/tasks/llm_sampling/judge/runner"

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--tag", default="c0d_snowball")
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("prep", os.path.join(RUNNER, "prepare.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
import vllm
base = os.path.dirname(vllm.__file__)
run = os.path.join(a.work, "run")
shutil.rmtree(run, ignore_errors=True)
shutil.copytree(base, os.path.join(run, "vllm"), symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
shutil.copyfile(os.path.join(RUNNER, "_judge_meter.py"), os.path.join(run, "vllm", "_judge_meter.py"))
loop = os.path.join(run, "vllm", str(prep.LOOP)); t = open(loop).read()
assert t.count(prep.ANCHOR) == 1
open(loop, "w").write(t.replace(prep.ANCHOR, prep.METER_CALL + prep.ANCHOR))
w = os.path.join(run, "vllm", str(prep.WORKER)); open(w, "a").write(prep.PAUSE)
meter = os.path.join(a.work, "meter", "m"); os.makedirs(os.path.dirname(meter), exist_ok=True)
for f in glob.glob(meter + ".*"):
    os.remove(f)
env = dict(os.environ, PYTHONPATH=run + os.pathsep + os.environ.get("PYTHONPATH", ""), JUDGE_METER_FILE=meter)
out = os.path.join(ROOT, "results", a.tag); shutil.rmtree(out, ignore_errors=True)
rc = subprocess.call([sys.executable, os.path.join(ROOT, "src/measure_dp.py"), "--tag", a.tag, "--pool",
                      os.path.join(ROOT, "data/prompt_test.jsonl"), "--prompt", "ps", "--n", "4", "--max_tokens", "1024",
                      "--chunk", "8"], env=env)
counted = sum(int(open(f).read().strip() or 0) for f in glob.glob(meter + ".*") if not f.endswith(".tmp"))
engine = 0
for f in glob.glob(os.path.join(out, "rank*.c*.jsonl.gz")):
    by = {}
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        by.setdefault(r["id"], [r["prompt_tok"], 0])[1] += r["n_tok"]
    engine += sum(p + g for p, g in by.values())
res = dict(rc=rc, meter_files=len(glob.glob(meter + ".*")), counted=counted, engine_prompt_once_plus_generated=engine,
           diff=counted - engine, ratio=counted / max(engine, 1))
print(json.dumps(res)); json.dump(res, open(os.path.join(out, "meter_check.json"), "w"))
