#!/usr/bin/env bash
set -euo pipefail

DEPLOY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="/home/lsx/robotdog2.0/.venv_bpx_deploy/bin/python"
ROBOT_IP="${1:-10.21.20.1}"
DURATION="${2:-30}"
if [[ $# -ge 2 ]]; then shift 2; elif [[ $# -ge 1 ]]; then shift 1; fi

echo "[ReadOnly] Connecting to ${ROBOT_IP} for ${DURATION}s (no motor commands sent)..."
exec "${VENV_PY}" "${DEPLOY_ROOT}/scripts/deploy.py" \
  --policy-dir "${DEPLOY_ROOT}/policies/dreamwaq_rough" \
  --robot-ip "${ROBOT_IP}" \
  --duration "${DURATION}" \
  "$@"
