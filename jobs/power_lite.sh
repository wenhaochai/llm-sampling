#!/bin/bash
#SBATCH -J lls-power-lite
#SBATCH --gres=gpu:8
#SBATCH --time=01:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Power sampling reference (ref_solutions/power) through the local judge on dev lite: MCMC 10 steps, then 3 steps.
set -uo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-marin/bin/activate
# FlashInfer's JIT: the pip CUDA 13 toolkit (the node's /usr/local/cuda nvcc does not match the cu13 headers, w5737; its
# curand.h was not on the include path, w5735), a libcudart.so link, and the cache prebuilt on vis2
# (wheels/marin-vllm/prebuild_flashinfer.sh).
NV=/scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-marin/lib/python3.12/site-packages/nvidia/cu13
export CUDA_HOME=$NV PATH=$NV/bin:$PATH LIBRARY_PATH=/scratch/gpfs/KARTHIKN/wc9403/wheels/marin-vllm/linklib:$NV/lib FLASHINFER_CUDA_ARCH_LIST=9.0a
export FLASHINFER_WORKSPACE_BASE=/scratch/gpfs/KARTHIKN/wc9403/cache/flashinfer-marin
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling; git rev-parse --short HEAD
for S in 10 3; do
  timeout 1700 python src/judge_local.py --work /scratch/gpfs/KARTHIKN/wc9403/tmp/power_lite_s${S}_$JID --suite dev_lite --wall 1500 \
    --task-dir ref_solutions/power/task --env POWER_MCMC_STEPS=$S
  mkdir -p results/power; cp /scratch/gpfs/KARTHIKN/wc9403/tmp/power_lite_s${S}_$JID/score.json results/power/lite_s$S.json 2>/dev/null
done
