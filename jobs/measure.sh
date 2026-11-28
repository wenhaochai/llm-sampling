#!/bin/bash
#SBATCH -J lls-measure
#SBATCH --gres=gpu:8
#SBATCH --time=06:00:00
#SBATCH --mem=400G
#SBATCH -o /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling/logs/%x-%j.out
#FETCHABLE
# Inkling 2 Mini default-sampling measurement (docs/TASK_DESIGN.md step 2). Usage: measure.sh smoke | measure.sh full
set -euo pipefail
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$TMPDIR/vllm TRITON_CACHE_DIR=$TMPDIR/triton FLASHINFER_WORKSPACE_BASE=$TMPDIR/flashinfer
source /scratch/gpfs/KARTHIKN/wc9403/envs/llm-sampling-nightly/bin/activate
cd /scratch/gpfs/KARTHIKN/wc9403/project/llm-sampling
git rev-parse --short HEAD; nvidia-smi -L; python -c "import vllm; print(vllm.__version__)"
case "${1:-smoke}" in
  smoke) python src/measure.py --tag measure_smoke --limit 3 --n 4 --max_tokens 16384 ;;
  full)  # resumable: chunk files are skipped on restart; a stop signal exits 143 so wq requeues
          python src/measure.py --tag measure_v1 --n 8 --max_tokens 32768 --chunk 128 &
          PID=$!; trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM INT
          wait $PID ;;
esac
