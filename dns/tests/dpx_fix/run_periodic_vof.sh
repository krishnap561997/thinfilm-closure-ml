#!/bin/bash
#SBATCH --job-name=pvof
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16gb
#SBATCH -t 12:00:00
#SBATCH --account=bala1s
#SBATCH --qos=bala1s
#SBATCH --array=0-3
# dpx-fix Stage 2: periodic boxes with the VOF + tension.h solver (build_variants.sh periodic_vof).
# One array task per case directory listed in $THINFILM_DATA/BasC/DNS/periodic_vof/cases.txt.
#   sbatch --output=$THINFILM_DATA/BasC/DNS/periodic_vof/logs/pvof_%A_%a.out run_periodic_vof.sh
set -euo pipefail
ROOT="${THINFILM_ROOT:-/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml}"
source "${ROOT}/env.sh"
PV="${THINFILM_DATA}/BasC/DNS/periodic_vof"
CASE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${PV}/cases.txt")
cd "${PV}/${CASE}"
echo "task ${SLURM_ARRAY_TASK_ID}: ${CASE} on $(hostname); commit $(git -C "${ROOT}" rev-parse --short HEAD)"; date
module purge; module load gcc/14.2.0 hdf5
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=spread OMP_PLACES=cores
export LD_LIBRARY_PATH=$HPC_HDF5_LIB:$LD_LIBRARY_PATH
cp "${PV}/build/filmflow_periodic" ./filmflow_periodic
./filmflow_periodic params.in > log.out 2> log.err
echo "exit $?"; date
