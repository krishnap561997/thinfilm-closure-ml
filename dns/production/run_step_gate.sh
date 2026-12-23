#!/bin/bash
# Gate of docs/plans/step-burst-plan.md (task 4): step_budget.py on all finished step-burst blocks, cases in parallel.
#   sbatch dns/production/run_step_gate.sh [extra step_budget.py args]
#SBATCH --job-name=stepgate
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --cpus-per-task=16
#SBATCH --mem=48gb
#SBATCH -t 01:00:00
#SBATCH -o /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/datasets/BasC/DNS/stepburst/gate/gate_%j.out
set -x
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml
source env.sh
OUT=$THINFILM_DATA/BasC/DNS/stepburst/gate/gate_$(date +%m%d_%H%M).csv
$THINFILM_ENV/bin/python pipeline/burst/step_budget.py --jobs 16 --csv "$OUT" "$@"
