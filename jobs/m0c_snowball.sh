#!/bin/bash
#SBATCH -J lls-m0c_snowball
#SBATCH --gres=gpu:8
#SBATCH --time=03:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# M0c: Snowball 67B-A2B base on pool_v2 (2,199 problems) x 8 samples, T=1.0, <=4,096 tokens, base prompt. Chunked, resumable.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-marin/bin/activate
# FlashInfer's JIT needs curand.h, which the pip CUDA packages put here (w5735 failed without it)
export CPATH=/scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-marin/lib/python3.12/site-packages/nvidia/cu13/include${CPATH:+:$CPATH}
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; git rev-parse --short HEAD
python src/measure_dp.py --tag m0c_snowball --pool data/pool_v2.jsonl --n 8 --max_tokens 4096 --chunk 64 &
PID=$!; trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM INT
wait $PID
