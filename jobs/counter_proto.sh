#!/bin/bash
#SBATCH -J lls-counter
#SBATCH --gres=gpu:8
#SBATCH --time=00:45:00
#SBATCH --mem=200G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Forward-token counter prototype (docs/TASK_DESIGN.md): 4 configs on 4 GPU pairs' first GPU each, side by side.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-nightly/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling
mkdir -p results/counter_proto
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
run() { local i=$1; shift; env CUDA_VISIBLE_DEVICES=${G[$i]} python src/counter_proto.py "$@" > results/counter_proto/run$i.log 2>&1 & }
run 0 --out results/counter_proto/graph_n1.json --n 1
run 1 --out results/counter_proto/graph_n4.json --n 4
run 2 --out results/counter_proto/eager_n1.json --n 1 --eager
run 3 --out results/counter_proto/eager_n4.json --n 4 --eager
run 4 --out results/counter_proto/graph_n8_long.json --n 8 --max_tokens 6144
run 5 --out results/counter_proto/eager_n8_long.json --n 8 --max_tokens 6144 --eager
run 6 --out results/counter_proto/graph_n2.json --n 2
run 7 --out results/counter_proto/eager_n2.json --n 2 --eager
wait
cat results/counter_proto/*.json; echo
