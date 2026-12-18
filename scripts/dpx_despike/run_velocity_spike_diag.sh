#!/bin/bash
#SBATCH --job-name=velspike
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --account=bala1s
#SBATCH --qos=bala1s
#SBATCH --partition=hpg-dev

# Velocity-field spike check for the ΔP_x reconstruction (velocity_spike_diag.py), same 8 data sets as
# run_dpx_diagnostics.sh.  sbatch --output=<out>/logs/velspike_%A_%a.out run_velocity_spike_diag.sh
# Summary: $THINFILM_ENV/bin/python velocity_spike_diag.py summary <out>
set -euo pipefail
ROOT="${THINFILM_ROOT:-/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml}"
source "${ROOT}/env.sh"
PS="${THINFILM_DATA}/BasC/DNS/param_space"
LC="${THINFILM_STORE}/codes/basilisk/physics-tests/bc-blowup-fix/length-check"
OUT_DIR="${OUT_DIR:-${PS}/ClosureData/dpx_diagnostics/velspike}"
SCRIPT="${ROOT}/scripts/dpx_despike/velocity_spike_diag.py"
mkdir -p "${OUT_DIR}/logs"
# label | snapshot dir | times | x_lin (0 = from the data)
RUNS=(
  "Re010_Ca0_010_theta45|${PS}/Re010_Ca0_010_theta45/output|100:1900:200|0"
  "Re080_Ca0_020_theta45|${PS}/Re080_Ca0_020_theta45/output|100:1900:200|0"
  "Re010_Ca0_100_theta45|${PS}/Re010_Ca0_100_theta45/output|100:1500:200|0"
  "Re040_Ca0_002_theta45|${PS}/Re040_Ca0_002_theta45/output|100:1100:100|0"
  "Re010_Ca0_005_theta45|${PS}/Re010_Ca0_005_theta45/output|100:700:100|0"
  "Re120_Ca0_010_theta45|${PS}/Re120_Ca0_010_theta45/output|100:1900:200|0"
  "mono_L14|${LC}/L800/output|550:650:10|130"
  "mono_L15|${LC}/L800_Level15/output|550:650:10|130"
)
IFS='|' read -r LABEL SNAP TIMES XLIN <<< "${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}"
echo "job ${SLURM_JOB_ID:-interactive} task ${SLURM_ARRAY_TASK_ID:-0}: ${LABEL}; commit $(git -C "${ROOT}" rev-parse --short HEAD)"
env -u PYTHONHOME "${THINFILM_ENV}/bin/python" -u "${SCRIPT}" run --snapdir "${SNAP}" --times "${TIMES}" \
    --label "${LABEL}" --out "${OUT_DIR}" --xlin "${XLIN}"
echo "Finished: $(date)"
