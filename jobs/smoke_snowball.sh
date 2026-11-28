#!/bin/bash
#SBATCH -J lls-smoke_snowball
#SBATCH --gres=gpu:8
#SBATCH --time=01:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Smoke + C0c: Snowball 67B-A2B base on Marin's vLLM, DP 8 + EP; 64 problems x 4 samples; the meter vs the engine's counts per rank.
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
# Step 1 (gates M0c): DP8+EP generation. Step 2: the meter check, model in-process; its result is recorded, not gating.
python src/measure_dp.py --tag smoke_snowball --pool data/pool_v2.jsonl --limit 64 --n 4 --max_tokens 2048 --chunk 8
rc=$?
echo "step 1 exit $rc"
timeout 1200 python src/measure_dp.py --tag smoke_snowball_meter --pool data/pool_v2.jsonl --limit 32 --n 4 --max_tokens 1024 --chunk 4 --meter
echo "step 2 (meter) exit $?"
cat results/smoke_snowball_meter/meter_rank*.json 2>/dev/null
exit $rc
