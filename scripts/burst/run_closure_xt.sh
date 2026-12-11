#!/bin/bash
# Space-time correlations of the closure terms: extract -> fit (local model + memory test) -> stats.
# Figures afterwards on the login node:  python scripts/burst/closure_xt.py figs
#SBATCH --job-name=closure_xt
#SBATCH --account=bala1s
#SBATCH --qos=bala1s
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=16
#SBATCH --mem=64gb
#SBATCH --time=12:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/closure_xt_%j.out
set -euo pipefail
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml
source ./env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib
PY="$THINFILM_ENV/bin/python -I scripts/burst/closure_xt.py"
STEPS=${STEPS:-extract,fit,stats}
[[ $STEPS == *extract* ]] && $PY extract --procs 16
[[ $STEPS == *fit* ]] && $PY fit --procs 16
[[ $STEPS == *stats* ]] && $PY stats
echo done
