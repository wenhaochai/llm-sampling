"""Prototype of the judge's forward-token counter for Inkling 2 Mini in vLLM (docs/TASK_DESIGN.md, contract v2).

The counter adds, inside Inkling2LoopModel.forward, the step's real token count read from the attention metadata's
query_start_loc (its padded tail holds the real total, gpu/model_runner.py:1574). The add is a device op, so it is
captured into the CUDA graph and runs on every replay. The test compares the counter with the tokens the engine reports:
prompt tokens not served from the prefix cache plus generated tokens, in eager mode and with CUDA graphs.
"""
import argparse, json, os, time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # engine in this process, so the patch reaches the model

import torch
from vllm.forward_context import get_forward_context
from vllm.models.inkling2.nvidia import loop as loop_mod

COUNTER = {}


def _real_tokens():
    md = get_forward_context().attn_metadata
    if md is None:
        return None
    if isinstance(md, list):
        md = md[0]
    for v in md.values():
        q = getattr(v, "query_start_loc", None)
        if q is not None:
            return q[-1:]
    return None


_orig = loop_mod.Inkling2LoopModel.forward


def counted_forward(self, positions, inputs_embeds):
    c = COUNTER.get(inputs_embeds.device)
    if c is None:
        c = COUNTER[inputs_embeds.device] = torch.zeros(1, dtype=torch.int64, device=inputs_embeds.device)
    n = _real_tokens()
    if n is not None:
        c.add_(n.to(torch.int64))
    else:  # no metadata (profiling / dummy runs): count nothing, but record that it happened
        COUNTER["no_metadata_calls"] = COUNTER.get("no_metadata_calls", 0) + 1
    return _orig(self, positions, inputs_embeds)


loop_mod.Inkling2LoopModel.forward = counted_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM("thinkingmachines/Inkling-2-Mini", max_model_len=8192, enforce_eager=a.eager, seed=0,
              gpu_memory_utilization=0.85, trust_remote_code=True)
    dev = next(k for k in COUNTER if isinstance(k, torch.device)) if any(isinstance(k, torch.device) for k in COUNTER) else None
    base = int(COUNTER[dev].item()) if dev else 0          # tokens counted during warmup / graph capture
    probs = [json.loads(l)["problem"] for l in open("data/pool_v1.jsonl")][:16]
    msgs = [[{"role": "user", "content": p + "\n\nPut your final answer within \\boxed{}."}] for p in probs]
    t0 = time.time()
    outs = llm.chat(msgs, SamplingParams(n=a.n, temperature=1.0, max_tokens=a.max_tokens), use_tqdm=False)
    dt = time.time() - t0
    dev = next(k for k in COUNTER if isinstance(k, torch.device))
    counted = int(COUNTER[dev].item()) - base
    prompt = sum(len(o.prompt_token_ids) for o in outs)
    cached = sum((o.num_cached_tokens or 0) for o in outs)
    gen = sum(len(c.token_ids) for o in outs for c in o.outputs)
    # n samples of one prompt share its prefill; the engine reports cached tokens per request
    res = dict(eager=a.eager, n=a.n, counted=counted, warmup_counted=base, prompt_tokens=prompt, cached_tokens=cached,
               generated=gen, expected_upper=prompt * a.n + gen, expected_prompt_once=prompt + gen, seconds=dt,
               no_metadata_calls=COUNTER.get("no_metadata_calls", 0))
    print(json.dumps(res), flush=True)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
