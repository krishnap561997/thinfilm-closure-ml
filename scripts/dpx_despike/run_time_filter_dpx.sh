#!/bin/bash
#SBATCH --job-name=tfilter
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --array=0-3
#SBATCH --account=bala1s
#SBATCH --qos=bala1s
#SBATCH --partition=hpg-dev

# Time-filter test of I_p on the 4 dense-profile restarts (time_filter_dpx.py).
#   sbatch --output=<out>/logs/tfilter_%A_%a.out run_time_filter_dpx.sh
# Summary: $THINFILM_ENV/bin/python time_filter_dpx.py summary <out>
set -euo pipefail
ROOT="${THINFILM_ROOT:-/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml}"
source "${ROOT}/env.sh"
DENSE="${THINFILM_DATA}/BasC/DNS/dense"
OUT_DIR="${OUT_DIR:-${THINFILM_DATA}/BasC/DNS/param_space/ClosureData/dpx_diagnostics/tfilter}"
RUNS=(Re010_Ca0_010_theta45/run_t1500_budget Re020_Ca0_010_theta45/run_t1500_budget
      Re040_Ca0_002_theta45/run_t1050_budget Re120_Ca0_010_theta45/run_t1500_budget)
RUN="${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}"
echo "job ${SLURM_JOB_ID:-interactive} task ${SLURM_ARRAY_TASK_ID:-0}: ${RUN}; commit $(git -C "${ROOT}" rev-parse --short HEAD)"
env -u PYTHONHOME "${THINFILM_ENV}/bin/python" -u "${ROOT}/scripts/dpx_despike/time_filter_dpx.py" run \
    "${DENSE}/${RUN}" --label "${RUN%%/*}" --out "${OUT_DIR}"
echo "Finished: $(date)"
