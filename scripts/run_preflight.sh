#!/usr/bin/env bash
set -euo pipefail

DEPLOY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="/home/lsx/robotdog2.0/.venv_bpx_deploy/bin/python"
ROBOT_IP="${1:-10.21.20.1}"
POLICY_DIR="${2:-${DEPLOY_ROOT}/policies/dreamwaq_rough}"

if [[ ! -x "${VENV_PY}" ]]; then
  echo "ERROR: Deployment virtualenv not found at ${VENV_PY}" >&2
  exit 1
fi

echo "=== 1. Checking Python dependencies (mirrorme_robot_sdk / bpx_sdk, numpy, onnxruntime, bpx_deploy) ==="
"${VENV_PY}" -c '
import numpy, onnxruntime, bpx_deploy
from bpx_deploy.sdk_client import import_robot_sdk
sdk, sdk_name = import_robot_sdk("mirrorme")
ver = getattr(sdk, "__version__", "unknown")
ip = sdk.DEFAULT_SERVER_IP
p1 = sdk.DEFAULT_CLIENT_ROBOT_STATE_UDP_PORT
p2 = sdk.DEFAULT_CLIENT_JOINT_STATE_UDP_PORT
has_rec = hasattr(sdk.JointLevelControl, "recoverJointControl")
print(f"  default={sdk_name} {ver} server={ip} ports=({p1}, {p2}) recoverJointControl={has_rec}")
try:
    bsdk, _ = import_robot_sdk("bpx")
    bver = getattr(bsdk, "__version__", "unknown")
    print(f"  legacy=bpx_sdk {bver}")
except ImportError:
    print("  legacy=bpx_sdk (not installed)")
print(f"  numpy={numpy.__version__} onnxruntime={onnxruntime.__version__} bpx_deploy={bpx_deploy.__version__}")
'

echo "=== 2. Running offline inference self-check (${POLICY_DIR}) ==="
"${VENV_PY}" "${DEPLOY_ROOT}/scripts/deploy.py" --policy-dir "${POLICY_DIR}" --offline

echo "=== 3. Benchmarking 100-step 50Hz inference latency ==="
"${VENV_PY}" -c '
import time, numpy as np
from pathlib import Path
from bpx_deploy.constants import DEFAULT_Q_POLICY
from bpx_deploy.policy_runtime import PolicyRuntime, build_observation_45, load_policy_metadata

pdir = Path("'"${POLICY_DIR}"'")
meta = load_policy_metadata(pdir / "metadata.json")
rt = PolicyRuntime(np, pdir, meta, backend="auto")
q0 = np.asarray(meta.default_joint_pos, dtype=np.float32)
obs = build_observation_45(np, q0, [0,0,0], [0,0,-1], [0,0,0], q0, [0]*12, [0]*12, meta.observation_clip, meta.action_clip)
rt.infer(obs)  # warmup
lat_ms = []
for _ in range(100):
    t0 = time.perf_counter()
    rt.infer(obs)
    lat_ms.append((time.perf_counter() - t0) * 1000.0)
print(f"  policy={meta.policy_type} backend={rt.backend_desc} mean={np.mean(lat_ms):.3f}ms p99={np.percentile(lat_ms, 99):.3f}ms max={np.max(lat_ms):.3f}ms (budget=20.0ms)")
'

echo "=== 4. Checking network reachability to BPX (${ROBOT_IP}) ==="
if ping -c 3 -W 1 "${ROBOT_IP}" >/tmp/bpx_ping.log 2>&1; then
  tail -n 2 /tmp/bpx_ping.log
  echo "[OK] Robot reachable. Next step: bash ${DEPLOY_ROOT}/scripts/run_readonly.sh ${ROBOT_IP}"
else
  echo "[INFO] ${ROBOT_IP} is currently unreachable (plug in RJ45 Ethernet cable and power on BPX before live tests)."
fi
rm -f /tmp/bpx_ping.log
