#!/bin/bash
#SBATCH -J lls-calib-smoke
#SBATCH --gres=gpu:8
#SBATCH --time=00:45:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Smoke of calibration v2 (src/calibrate.py, continuous refill): the first 96 final_v1 problems, 6 in flight per GPU
# (each GPU refills about 6 times), into results/calibrate_smoke. Checks: every problem done, request ids map, prompt
# token counts equal v1's for the problems v1 already finished.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-nightly/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; git rev-parse --short HEAD
rm -rf results/calibrate_smoke
timeout 2400 python src/calibrate.py --out results/calibrate_smoke --problems data/final_v1.jsonl --limit 96 --inflight 6
echo "exit $?"
