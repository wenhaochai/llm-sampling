#!/bin/bash
# Start an llm_sampling agent run (claude-code on Carbon) detached, on della-vis2. Usage: tools_agent_run.sh TAG
cd /scratch/gpfs/KARTHIKN/wc9403/project/fcs2-llm-sampling
P=/scratch/gpfs/KARTHIKN/wc9403/project/pumpkin-della-lease/.pumpkin/bin/pumpkin
C=/scratch/gpfs/KARTHIKN/wc9403/project/Pumpkin-lease/pumpkin-agent.toml
setsid -f bash -c "nice -n 19 $P run --config $C --wait tasks/llm_sampling/task.star --arg agent=claude-code --arg model=carbon-g > /scratch/gpfs/KARTHIKN/wc9403/tmp/llms_$1.json 2> /scratch/gpfs/KARTHIKN/wc9403/tmp/llms_$1.log" < /dev/null > /dev/null 2>&1
echo started $1
