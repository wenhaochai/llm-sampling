#!/bin/bash
# Start a reference run of tasks/llm_sampling on della-vis2 (detached). Usage: tools_ref_run.sh TAG
cd /scratch/gpfs/KARTHIKN/wc9403/project/fcs2-llm-sampling
P=/scratch/gpfs/KARTHIKN/wc9403/project/pumpkin-della-lease/.pumpkin/bin/pumpkin
C=${CONFIG:-/scratch/gpfs/KARTHIKN/wc9403/project/Pumpkin-lease/pumpkin.toml}
rm -rf /scratch/gpfs/KARTHIKN/wc9403/tmp/pumpkin-lease/work/build-*
setsid -f bash -c "nice -n 19 $P run --config $C --wait tasks/llm_sampling/task.star --arg agent=reference > /scratch/gpfs/KARTHIKN/wc9403/tmp/llms_$1.json 2> /scratch/gpfs/KARTHIKN/wc9403/tmp/llms_$1.log" < /dev/null > /dev/null 2>&1
echo started $1
