#!/bin/bash
# q_xx at the step-burst states, one case per array task: sbatch --array=0-21 pipeline/burst/run_step_qxx.sh
#SBATCH --job-name=stepqxx
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=01:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/datasets/BasC/DNS/stepburst/logs/qxx_%A_%a.out
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml; source env.sh
C=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $THINFILM_DATA/BasC/DNS/stepburst/lists/cases.txt)
$THINFILM_ENV/bin/python -I pipeline/burst/build_step_targets.py --qxx --cases "$C"
