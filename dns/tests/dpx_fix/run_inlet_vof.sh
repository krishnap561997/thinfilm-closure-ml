#!/bin/bash
# From-scratch inlet-outlet VOF + tension.h runs (dns/tests/dpx_fix/filmflow0_vof.c), one per line of
# $THINFILM_DATA/BasC/DNS/inlet_vof/${CASES:-cases.txt} (array index = line). Each case dir holds params.in
# (copied from dns/production/cases/<case>, T_END edited). Build first: build_variants.sh inlet_vof.
#   cd $THINFILM_DATA/BasC/DNS/inlet_vof && sbatch --array=0-1 .../run_inlet_vof.sh
#SBATCH --job-name=ivof
#SBATCH -o logs/ivof_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH -t 4-00:00:00
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
set -euo pipefail
BASE="${SLURM_SUBMIT_DIR}"
CASE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${BASE}/${CASES:-cases.txt}")
cd "${BASE}/${CASE}"
module purge; module load gcc/14.2.0 imagemagick/7.0.8-20 hdf5
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OMP_PROC_BIND=spread OMP_PLACES=cores KMP_STACKSIZE=1g
export LD_LIBRARY_PATH=${HPC_HDF5_LIB}:${LD_LIBRARY_PATH:-}
cp "${BASE}/build/filmflow" .
date; hostname; echo "case ${CASE}"
./filmflow params.in > log.out 2> log.err
date
