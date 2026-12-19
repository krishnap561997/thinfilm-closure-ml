#!/bin/bash
# Solitary-wave time-march runs written by scripts/paper/solitary_march.py make. Task i runs line i+1 of
# rom/solitary/${LIST}. OpenMP threads: THREADS (a space-separated list indexed by task, e.g. "1 2 4 8"), else
# SLURM_CPUS_PER_TASK. Wall time per run is appended to run.log ("wall <s>").
#   LIST=full.txt sbatch --export=ALL --cpus-per-task=4 --array=0-<n-1> scripts/paper/run_solitary_march.sh
#SBATCH --job-name=sol_march
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=12:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/sol_march_%A_%a.out
module load gcc/14.2.0 hdf5
if [ -n "$THREADS" ]; then T=($THREADS); export OMP_NUM_THREADS=${T[$SLURM_ARRAY_TASK_ID]}
else export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}; fi
BIN=${BIN:-/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml/rom/lavalle-cpp/thinfilm}
L=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/rom/solitary/${LIST}
D=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$L")
cd "$D" || exit 1
SECONDS=0
if [ -f closure.txt ]; then "$BIN" input.txt none closure.txt > run.log 2>&1; else "$BIN" input.txt none > run.log 2>&1; fi
rc=$?; echo "exit $rc" >> run.log; echo "wall $SECONDS threads $OMP_NUM_THREADS" >> run.log
echo "$D exit $rc ${SECONDS}s threads $OMP_NUM_THREADS"
