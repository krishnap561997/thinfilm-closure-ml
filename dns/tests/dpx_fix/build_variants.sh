#!/bin/bash
# Build the dpx-fix solver variants (docs/plans/dpx-dns-fix-plan.md) into
# $THINFILM_DATA/BasC/DNS/dense/build_<variant>/, each as filmflow_restart_profiles(.c) so that
# dns/production/setup_profile_run.sh ... BUILD_DIR works unchanged.
#   build_variants.sh [reduced] [vof]      (default: both)
set -euo pipefail
ROOT="${THINFILM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
source "${ROOT}/env.sh"
export THINFILM_ROOT="${ROOT}"
HERE="${ROOT}/dns/tests/dpx_fix"
for v in "${@:-reduced vof}"; do
  for w in $v; do
    B="${THINFILM_DATA}/BasC/DNS/dense/build_${w}"
    mkdir -p "${B}"
    cp "${HERE}/filmflow_restart_profiles_${w}.c" "${B}/filmflow_restart_profiles.c"
    cp "${ROOT}/dns/production/Makefile" "${B}/Makefile"
    rm -f "${B}/filmflow_restart_profiles"
    (cd "${B}" && make profiles > build.log 2>&1) || { echo "build ${w} failed: ${B}/build.log" >&2; tail -n 20 "${B}/build.log" >&2; exit 1; }
    echo "built ${B}/filmflow_restart_profiles ($(git -C "${ROOT}" rev-parse --short HEAD))"
  done
done
