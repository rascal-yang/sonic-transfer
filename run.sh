#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SONIC_WORKSPACE="${SONIC_WORKSPACE:-$(dirname "$here")}"
export PYTHONPATH="$here:$SONIC_WORKSPACE/HUMANO/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$SONIC_WORKSPACE/cap-sim/scripts/humano_python.sh" -B -m sonic_transfer "$@"
