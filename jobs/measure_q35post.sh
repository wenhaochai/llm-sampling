#!/bin/bash
#SBATCH -J lls-m0-q35post
#SBATCH --gres=gpu:8
#SBATCH --time=03:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# M0 of the post-trained Qwen3.5-4B (RL-side reference) on pool_v2, 8 samples, T=1.0, chat template, <=16,384 tokens.
# Chunked: finished chunks are kept on a rerun.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-nightly/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; git rev-parse --short HEAD
python src/measure.py --pool data/pool_v2.jsonl --tag m0_q35_4b_post --model Qwen/Qwen3.5-4B --prompt chat --n 8 --max_tokens 16384 --chunk 64 &
PID=$!; trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM INT
wait $PID
