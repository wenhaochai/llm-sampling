#!/bin/bash
#SBATCH -J lls-smoke_snowball
#SBATCH --gres=gpu:8
#SBATCH --time=00:45:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Smoke + C0c: Snowball 67B-A2B base on Marin's vLLM, DP 8 + EP; 64 problems x 4 samples; the meter vs the engine's counts per rank.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-marin/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; git rev-parse --short HEAD
python src/measure_dp.py --tag smoke_snowball --pool data/pool_v2.jsonl --limit 64 --n 4 --max_tokens 2048 --chunk 8 --meter &
PID=$!; trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM INT
wait $PID
