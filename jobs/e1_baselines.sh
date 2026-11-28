#!/bin/bash
#SBATCH -J lls-e1
#SBATCH --gres=gpu:8
#SBATCH --time=01:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# E1: sampling baselines on MATH500 (docs/PLAN.md step 2). Usage: e1_baselines.sh [smoke]
set -euo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling
git rev-parse --short HEAD; nvidia-smi -L
if [ "${1:-}" = smoke ]; then
  python src/sample_vllm.py --model qwen_math --configs 0:1,0.25:4 --limit 2 --out results/e1_smoke
  exit 0
fi
python src/sample_vllm.py --model qwen_math --configs 0:1,0.25:16,0.5:16,0.7:16,1.0:16
python src/sample_vllm.py --model qwen_math_grpo --configs 0:1,1.0:16
python src/sample_vllm.py --model qwen_math_1.5b --configs 0:1,0.25:16,0.5:16,0.7:16,1.0:16
