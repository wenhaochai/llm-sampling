#!/bin/bash
#SBATCH -J lls-harness
#SBATCH --gres=gpu:8
#SBATCH --time=01:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Judge harness smoke (task_src/): build the starter tree (vLLM package copy + meter + task/solve.py) in TMPDIR, then 8
# harness runs side by side, one GPU each, on 8 disjoint 24-problem slices of pool_v1: 6 at an unlimited budget (starter
# accuracy and forward tokens), 2 at 150k tokens (the supervisor must stop them and grade what was reported).
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-nightly/bin/activate
P=/scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; cd $P; git rev-parse --short HEAD
BASE=$(python -c "import vllm, os; print(os.path.dirname(vllm.__file__))")
MODEL=$(python -c "from huggingface_hub import snapshot_download as s; print(s('thinkingmachines/Inkling-2-Mini', local_files_only=True))")
TREE=$TMPDIR/tree; mkdir -p $TREE
rsync -a --exclude='__pycache__' --exclude='*.so' $BASE/ $TREE/vllm/
sh task_src/meter/install.sh $TREE/vllm && cp -r task_src/repo/task $TREE/task
python - <<'PY'
import json, random
rows = [json.loads(l) for l in open("data/pool_v1.jsonl")]
random.Random(1).shuffle(rows)
for k in range(8):
    with open(f"/scratch/gpfs/KARTHIKN/wc9403/tmp/job/{__import__('os').environ.get('FETCHED_JOB_ID') or __import__('os').environ['SLURM_JOB_ID']}/slice{k}.jsonl", "w") as f:
        for r in rows[24 * k: 24 * (k + 1)]:
            f.write(json.dumps(r) + "\n")
PY
OUT=$P/results/harness_smoke; mkdir -p $OUT
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
for k in 0 1 2 3 4 5 6 7; do
  B=1000000000; [ $k -ge 6 ] && B=150000
  env CUDA_VISIBLE_DEVICES=${G[$k]} python task_src/judge/harness.py --tree $TREE --problems $TMPDIR/slice$k.jsonl \
    --budget $B --wall 3000 --model $MODEL --work $TMPDIR/work$k --base_vllm $BASE --out $OUT/slice$k.json \
    > $OUT/slice$k.log 2>&1 &
done
wait
for k in 0 1 2 3 4 5 6 7; do cp $TMPDIR/work$k/run.log $OUT/run$k.log 2>/dev/null; tail -n 1 $OUT/slice$k.log; done
