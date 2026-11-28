"""The judge's forward-token meter (task llm_sampling). Not part of the edit scope.

Inkling2LoopModel.forward calls count() once per step. count() adds the step's real token count, the last entry of the
attention metadata's query_start_loc (the model runner fills its padded tail with the real total), to a device counter.
The add and a copy of the counter into pinned host memory are device ops, so CUDA graphs capture them and every replay
runs them. A daemon thread writes the host copy to $JUDGE_METER_FILE.<pid> every 0.25 s; the judge's supervisor, outside
the submission's processes, sums those files and stops the run past its budget. Every step counts, engine start-up
included (profiling and graph capture: about 50k tokens per engine).
"""
import os
import threading
import time

import torch

_STATE = {}
_FILE = os.environ.get("JUDGE_METER_FILE")


def _real_tokens():
    from vllm.forward_context import get_forward_context
    try:
        md = get_forward_context().attn_metadata
    except Exception:
        return None
    if md is None:
        return None
    if isinstance(md, list):
        md = md[0] if md else None
        if md is None:
            return None
    for v in md.values():
        q = getattr(v, "query_start_loc", None)
        if q is not None:
            return q[-1:]
    return None


def _writer(host):
    path = f"{_FILE}.{os.getpid()}"
    tmp = path + ".tmp"
    while True:
        with open(tmp, "w") as f:
            f.write(str(int(host[0])))
        os.replace(tmp, path)
        time.sleep(0.25)


def count(inputs_embeds):
    dev = inputs_embeds.device
    st = _STATE.get(dev)
    if st is None:
        counter = torch.zeros(1, dtype=torch.int64, device=dev)
        host = torch.zeros(1, dtype=torch.int64).pin_memory()
        st = _STATE[dev] = (counter, host)
        if _FILE:
            threading.Thread(target=_writer, args=(host,), daemon=True).start()
    counter, host = st
    n = _real_tokens()
    if n is not None:
        counter.add_(n.to(torch.int64))
        host.copy_(counter, non_blocking=True)
