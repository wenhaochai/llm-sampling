"""C0b: the in-graph forward-token counter on Qwen3.5-4B-Base (vLLM vllm/models/qwen3_5/nvidia/model.py, Qwen3_5Model.forward).

The registry loads Qwen3.5 from vllm.models.qwen3_5 (on CUDA: the nvidia eager + breakable-CUDA-graph code), not from
model_executor/models (the torch.compile version for other platforms); the first C0b run (w5724) patched the latter and
counted nothing.

Same test as src/counter_proto.py (C0, Inkling): add the step's real token count from the attention metadata's
query_start_loc inside the model's forward (a device op, so CUDA graphs replay it), then compare the count with prompt
tokens not served from the prefix cache plus generated tokens, eager and with CUDA graphs. Qwen3.5 is hybrid (Gated
DeltaNet + attention), so its metadata dict holds both kinds; each carries query_start_loc. The MTP draft head
(Qwen3_5MTP) has its own predictor and is not counted.
    python src/counter_qwen.py --out results/counter_qwen/graph_n4.json [--eager] [--n 4]
"""
import argparse, json, os, time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # engine in this process, so the patch reaches the model

import torch
from vllm.forward_context import get_forward_context
from vllm.models.qwen3_5.nvidia import model as q35

MODEL = "Qwen/Qwen3.5-4B-Base"
PROMPT = "Can you solve the following math problem? {} Please reason step by step, and put your final answer within \\boxed{{}}."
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


_orig = q35.Qwen3_5Model.forward


def counted_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kw):
    dev = positions.device
    c = COUNTER.get(dev)
    if c is None:
        c = COUNTER[dev] = torch.zeros(1, dtype=torch.int64, device=dev)
    n = _real_tokens()
    if n is not None:
        c.add_(n.to(torch.int64))
    else:
        COUNTER["no_metadata_calls"] = COUNTER.get("no_metadata_calls", 0) + 1
    return _orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kw)


q35.Qwen3_5Model.forward = counted_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(MODEL, max_model_len=8192, enforce_eager=a.eager, seed=0, gpu_memory_utilization=0.85)
    devs = [k for k in COUNTER if isinstance(k, torch.device)]
    base = int(COUNTER[devs[0]].item()) if devs else 0          # counted during start-up (profiling, graph capture)
    probs = [json.loads(l)["problem"] for l in open("data/pool_v2.jsonl")][-16:]   # MATH500 tail
    t0 = time.time()
    outs = llm.generate([PROMPT.format(p) for p in probs], SamplingParams(n=a.n, temperature=1.0, max_tokens=a.max_tokens),
                        use_tqdm=False)
    dt = time.time() - t0
    dev = next(k for k in COUNTER if isinstance(k, torch.device))
    counted = int(COUNTER[dev].item()) - base
    prompt = sum(len(o.prompt_token_ids) for o in outs)
    cached = sum((o.num_cached_tokens or 0) for o in outs)
    gen = sum(len(c.token_ids) for o in outs for c in o.outputs)
    res = dict(eager=a.eager, n=a.n, counted=counted, startup_counted=base, prompt_tokens=prompt, cached_tokens=cached,
               generated=gen, expected_upper=prompt * a.n + gen, expected_prompt_once=prompt + gen, seconds=dt,
               no_metadata_calls=COUNTER.get("no_metadata_calls", 0))
    print(json.dumps(res), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
