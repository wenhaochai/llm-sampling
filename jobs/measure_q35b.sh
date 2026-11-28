#!/bin/bash
#SBATCH -J lls-m0b
#SBATCH --gres=gpu:8
#SBATCH --time=01:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# M0b: Qwen3.5-4B-Base on pool_v2 (pool_v1 1,699 + MATH500), 8 samples per problem, temperature 1.0, at most 4,096 tokens,
# Karan & Du's base prompt. Chunked: finished chunks are kept on a rerun.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-nightly/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; git rev-parse --short HEAD
python src/measure.py --pool data/pool_v2.jsonl --tag m0b_q35_4b_base --model Qwen/Qwen3.5-4B-Base --prompt base --n 8 --max_tokens 4096 --chunk 256 &
PID=$!; trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM INT
wait $PID
