#!/bin/bash
#SBATCH --job-name=periodic
#SBATCH -o %x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH -t 4-00:00:00
#SBATCH --qos=bala1s-b
# Periodic validation set (scripts/periodic/make_cases.py --write). One task per line of LIST (case names under DATA).
# Usage: sbatch --array=0-25 dns/periodic/run_periodic_array.sh <list.txt>   (log also copied into the case dir)
set -euo pipefail
LIST=${1:?list file}
DATA=$(dirname "$(dirname "$(readlink -f "$LIST")")")
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
[ -n "$NAME" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $LIST"; exit 1; }
EXE=${THINFILM_ROOT:-/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml}/dns/periodic/filmflow_periodic
cd "$DATA/$NAME"
date; hostname; echo "case $NAME"
module purge; module load gcc/14.2.0 hdf5
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=spread OMP_PLACES=cores
export LD_LIBRARY_PATH=$HPC_HDF5_LIB:$LD_LIBRARY_PATH
cp "$EXE" ./filmflow_periodic
set +e
./filmflow_periodic params.in > stdout.log 2> run.log
rc=$?
echo "exit $rc"; date
exit $rc
