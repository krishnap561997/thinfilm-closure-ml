#!/bin/bash
# Part B1 neighbourhood-input probe: 4 variants x 3 seeds, at most 2 GPU jobs at a time.
#   sbatch --array=0-11%2 ml/structured_closure/run_nbr_probe.sh
#   ARGS="--lam_lin 10 --variants base,both" sbatch --export=ALL --array=0-5%2 ml/structured_closure/run_nbr_probe.sh
#SBATCH --job-name=nbr_probe
#SBATCH --account=bala1s
#SBATCH --qos=bala1s
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/nbr_probe_%A_%a.out
set -euo pipefail
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml
source ./env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib
$THINFILM_ENV/bin/python -I ml/structured_closure/nbr_probe.py --task "$SLURM_ARRAY_TASK_ID" ${ARGS:-}
