#!/bin/sh
# Install the meter into a vLLM package directory ($1): copy _judge_meter.py and insert one call at the top of
# Inkling2LoopModel.forward (vllm/models/inkling2/nvidia/loop.py), then check both are there.
set -eu
V="$1"; HERE=$(dirname "$0")
cp "$HERE/_judge_meter.py" "$V/_judge_meter.py"
F="$V/models/inkling2/nvidia/loop.py"
grep -q '_judge_meter.count(inputs_embeds)' "$F" && exit 0
python3 - "$F" <<'PY'
import sys, re
p = sys.argv[1]; s = open(p).read()
anchor = '        num_tokens, hidden = inputs_embeds.shape\n'
assert s.count(anchor) == 1, "forward anchor moved"
s = s.replace(anchor, '        from vllm import _judge_meter\n        _judge_meter.count(inputs_embeds)\n' + anchor)
open(p, "w").write(s)
PY
grep -q '_judge_meter.count(inputs_embeds)' "$F"
