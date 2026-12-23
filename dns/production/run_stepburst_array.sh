#!/bin/bash
# Run burst restarts (setup_burst_runs.py) as a SLURM array: task i runs line i of LIST.
#
#   sbatch --array=0-$((N-1)) run_burst_array.sh $THINFILM_DATA/BasC/DNS/burst/lists/<name>.txt
#
# Each task runs ./filmflow_restart_profiles in its run directory (log in run_<jobid>_<task>.out
# there). The SLURM log of the array goes to burst/logs/.
#SBATCH --job-name=stepburst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH -t 02:00:00
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH -o /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/datasets/BasC/DNS/stepburst/logs/stepburst_%A_%a.out
set -u
LIST=$1
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
[[ -n "$RUN" && -x "$RUN/filmflow_restart_profiles" ]] || { echo "bad run dir '$RUN'"; exit 1; }
cd "$RUN"
echo "$(date) $(hostname) $RUN"

module purge
module load gcc/14.2.0 imagemagick/7.0.8-20 hdf5
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=spread OMP_PLACES=cores KMP_STACKSIZE=1g
export LD_LIBRARY_PATH=$HPC_HDF5_LIB:$LD_LIBRARY_PATH

./filmflow_restart_profiles > "run_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" 2>&1
rc=$?
echo "$(date) exit $rc, profiles: $(ls profiles 2>/dev/null | wc -l)"
exit $rc
