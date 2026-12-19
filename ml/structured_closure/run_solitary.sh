#!/bin/bash
#SBATCH --job-name=solitary
#SBATCH --account=bala1s
#SBATCH --qos=bala1s
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=08:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/solitary_%A_%a.out
# Steady ROM solitary waves (solitary.py), one model per array task.
#   MODELS="lavalle abl22_tgt_mxtw_osfull_seed0 ..." (space-separated; task i takes the i-th), SG=sg2|none,
#   ARGS="..." extra solitary.py arguments (e.g. --set c2, or --point 20 0.01 45 --Lmax 600).
#   ARGS_LIST="args0;args1;..." (optional): task i takes the i-th ';'-separated argument set in place of ARGS;
#   the model is MODELS[i mod len(MODELS)].
# Example: sbatch --array=0-0 --export=ALL,MODELS=lavalle,ARGS="--point 20 0.01 45 --Lmax 600" run_solitary.sh
set -u
source /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
read -r -a M <<< "${MODELS:-lavalle}"
TASK=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${M[$((TASK % ${#M[@]}))]}
if [ -n "${ARGS_LIST:-}" ]; then IFS=';' read -r -a AL <<< "$ARGS_LIST"; ARGS=${AL[$TASK]}; fi
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml/ml/structured_closure
"$THINFILM_ENV/bin/python" -u solitary.py --model "$MODEL" --sg "${SG:-sg2}" ${ARGS:-}
