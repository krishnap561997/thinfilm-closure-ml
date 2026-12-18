#!/bin/bash
# Build the dpx-fix solver variants (docs/plans/dpx-dns-fix-plan.md) into
# $THINFILM_DATA/BasC/DNS/dense/build_<variant>/, each as filmflow_restart_profiles(.c) so that
# dns/production/setup_profile_run.sh ... BUILD_DIR works unchanged.
# periodic_vof: dns/tests/dpx_fix/filmflow_periodic_vof.c into $THINFILM_DATA/BasC/DNS/periodic_vof/build/
# as filmflow_periodic (dns/periodic/Makefile).
# inlet_vof: dns/tests/dpx_fix/filmflow0_vof.c into $THINFILM_DATA/BasC/DNS/inlet_vof/build/ as
# filmflow (dns/production/Makefile default target, from-scratch inlet-outlet).
#   build_variants.sh [reduced] [vof] [periodic_vof] [inlet_vof]      (default: reduced vof)
set -euo pipefail
ROOT="${THINFILM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
source "${ROOT}/env.sh"
export THINFILM_ROOT="${ROOT}"
HERE="${ROOT}/dns/tests/dpx_fix"
for v in "${@:-reduced vof}"; do
  for w in $v; do
    if [[ "${w}" == periodic_vof ]]; then
      B="${THINFILM_DATA}/BasC/DNS/periodic_vof/build"; mkdir -p "${B}"
      cp "${HERE}/filmflow_periodic_vof.c" "${B}/filmflow_periodic.c"
      cp "${ROOT}/dns/periodic/Makefile" "${B}/Makefile"
      rm -f "${B}/filmflow_periodic"; TGT=all; BIN=filmflow_periodic
    elif [[ "${w}" == inlet_vof ]]; then
      B="${THINFILM_DATA}/BasC/DNS/inlet_vof/build"; mkdir -p "${B}"
      cp "${HERE}/filmflow0_vof.c" "${B}/filmflow0.c"
      cp "${ROOT}/dns/production/Makefile" "${B}/Makefile"
      rm -f "${B}/filmflow"; TGT=default; BIN=filmflow
    else
      B="${THINFILM_DATA}/BasC/DNS/dense/build_${w}"; mkdir -p "${B}"
      cp "${HERE}/filmflow_restart_profiles_${w}.c" "${B}/filmflow_restart_profiles.c"
      cp "${ROOT}/dns/production/Makefile" "${B}/Makefile"
      rm -f "${B}/filmflow_restart_profiles"; TGT=profiles; BIN=filmflow_restart_profiles
    fi
    (cd "${B}" && make ${TGT} > build.log 2>&1) || { echo "build ${w} failed: ${B}/build.log" >&2; tail -n 20 "${B}/build.log" >&2; exit 1; }
    echo "built ${B}/${BIN} ($(git -C "${ROOT}" rev-parse --short HEAD))"
  done
done
