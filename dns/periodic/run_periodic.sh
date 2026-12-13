#!/bin/bash
#SBATCH --job-name=periodic
#SBATCH -o %x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH -t 12:00:00
#SBATCH --qos=bala1s
# Usage: sbatch [--job-name=NAME] run_periodic.sh <case_dir>   (case_dir holds params.in)
set -euo pipefail
CASE=${1:?case directory}
EXE=$(readlink -f "$(dirname "$0")")/filmflow_periodic
[ -x "$EXE" ] || EXE=${THINFILM_ROOT:-/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml}/dns/periodic/filmflow_periodic
cd "$CASE"
date; hostname
module purge; module load gcc/14.2.0 hdf5
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=spread OMP_PLACES=cores
export LD_LIBRARY_PATH=$HPC_HDF5_LIB:$LD_LIBRARY_PATH
cp "$EXE" ./filmflow_periodic
./filmflow_periodic params.in
echo "exit $?"; date
