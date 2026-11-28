#!/bin/bash
#SBATCH -J lls-frontier_final
#SBATCH --gres=gpu:8
#SBATCH --time=08:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Baseline frontier samples (src/frontier.py): final_v2 (100 problems) x 16 uncapped samples.
# Resumable: finished samples are kept; exit 99 = samples left (wq requeues), 0 = all done.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-nightly/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; git rev-parse --short HEAD
python src/frontier.py --out results/frontier/final --problems data/final_v2.jsonl &
PID=$!; trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM INT
wait $PID
