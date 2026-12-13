#!/bin/bash
# Periodic ROM runs written by scripts/periodic/rom_periodic.py make. Array task i runs lines
# i*CHUNK+1 .. (i+1)*CHUNK of rom/periodic/${LIST:-runs.txt} one after another (each run takes minutes).
#   CHUNK=18 LIST=runs.txt sbatch --export=ALL --array=0-<ceil(n/CHUNK)-1> scripts/periodic/run_rom_periodic.sh
#SBATCH --job-name=rom_per
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=2gb
#SBATCH --time=06:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/rom_per_%A_%a.out
module load gcc/14.2.0 hdf5
export OMP_NUM_THREADS=1
BIN=${BIN:-/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml/rom/lavalle-cpp/thinfilm}
L=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/rom/periodic/${LIST:-runs.txt}
C=${CHUNK:-18}; a=$(( SLURM_ARRAY_TASK_ID * C + 1 )); b=$(( a + C - 1 ))
for D in $(sed -n "${a},${b}p" "$L"); do
  cd "$D" || continue
  SECONDS=0
  if [ -f closure.txt ]; then "$BIN" input.txt none closure.txt > run.log 2>&1; else "$BIN" input.txt none > run.log 2>&1; fi
  rc=$?; echo "exit $rc" >> run.log
  echo "$(basename "$(dirname "$D")")/$(basename "$D") exit $rc ${SECONDS}s"
done
