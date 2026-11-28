#!/bin/bash
#SBATCH -J lls-c0b
#SBATCH --gres=gpu:8
#SBATCH --time=00:30:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# C0b: the forward-token counter on Qwen3.5-4B-Base (src/counter_qwen.py): graph and eager, n = 1, 4, 16, 64 on 8 GPUs at once.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-nightly/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; git rev-parse --short HEAD
g=0
for mode in graph eager; do for n in 1 4 16 64; do
  E=""; [ $mode = eager ] && E="--eager"
  CUDA_VISIBLE_DEVICES=$g python src/counter_qwen.py $E --n $n --out results/counter_qwen/${mode}_n$n.json > logs/c0b_${mode}_n$n.log 2>&1 &
  g=$((g+1))
done; done
wait
cat results/counter_qwen/*.json
