#!/bin/bash
#SBATCH -J lls-calib
#SBATCH --gres=gpu:8
#SBATCH --time=03:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Budget calibration (docs/TASK_DESIGN.md, K=4): the starter (one sample, no length cap) through the judge harness on
# final_v1 (300) in 4 parts, dev_v1 (280) in 3 parts and dev_lite_v1 (32) in 1, one GPU per part. Gives each set's starter accuracy and forward
# tokens; budget = 4 x tokens. Each slice includes one engine start-up (~50-66k tokens).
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
split -n l/4 -d --additional-suffix=.jsonl data/final_v1.jsonl $TMPDIR/final_
split -n l/3 -d --additional-suffix=.jsonl data/dev_v1.jsonl $TMPDIR/dev_
cp data/dev_lite_v1.jsonl $TMPDIR/lite_00.jsonl
OUT=$P/results/calibrate; mkdir -p $OUT
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
k=0
for si in final:00 final:01 final:02 final:03 dev:00 dev:01 dev:02 lite:00; do s=${si%:*}; i=${si#*:}
  env CUDA_VISIBLE_DEVICES=${G[$k]} python task_src/judge/harness.py --tree $TREE --problems $TMPDIR/${s}_$i.jsonl \
    --budget 100000000000 --wall 10200 --model $MODEL --work $TMPDIR/work_${s}_$i --base_vllm $BASE \
    --out $OUT/${s}_$i.json > $OUT/${s}_$i.log 2>&1 &
  k=$((k+1))
done
wait
for f in $OUT/*.log; do tail -n 1 $f; done
