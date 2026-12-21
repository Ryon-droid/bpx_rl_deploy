"""Canonical BPX (TW-12) hardware constants, joint orderings, URDF limits, and IMU helpers.

Zero heavy dependencies (stdlib only) so this module imports safely anywhere.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Sequence, Tuple, TypeVar

T = TypeVar("T")

JOINT_COUNT: int = 12
ACTOR_OBS_DIM: int = 45
HISTORY_OBS_DIM: int = 42  # 45D actor obs excluding 3D velocity commands at [6:9]

DEFAULT_ROBOT_IP: str = "10.21.20.1"
DEFAULT_AP_IP: str = "10.21.40.1"
DEFAULT_ROBOT_STATE_PORT: int = 9873
DEFAULT_JOINT_STATE_PORT: int = 7895
DEFAULT_STATE_UPLOAD_RATE_HZ: int = 100

DEFAULT_KP: float = 30.0
DEFAULT_KD: float = 1.0
ACTION_SCALE: float = 0.25
ACTION_CLIP: float = 4.0
CMD_BOUNDS: Tuple[float, float, float] = (1.0, 0.5, 1.0)  # |vx|<=1.0, |vy|<=0.5, |wz|<=1.0

DEFAULT_POLICY_DIR: Path = Path(__file__).resolve().parents[2] / "policies" / "dreamwaq_rough"

# Per-leg ordering used by bpx_sdk (Manual p.6 & joint_level_control_example.py)
SDK_JOINT_NAMES: Tuple[str, ...] = (
    "fl_hip_roll_joint",
    "fl_hip_pitch_joint",
    "fl_knee_joint",
    "fr_hip_roll_joint",
    "fr_hip_pitch_joint",
    "fr_knee_joint",
    "hl_hip_roll_joint",
    "hl_hip_pitch_joint",
    "hl_knee_joint",
    "hr_hip_roll_joint",
    "hr_hip_pitch_joint",
    "hr_knee_joint",
)

# Joint-type-grouped ordering used by Isaac Lab / DreamWaQ / bpx_train
POLICY_JOINT_NAMES: Tuple[str, ...] = (
    "fl_hip_roll_joint",
    "fr_hip_roll_joint",
    "hl_hip_roll_joint",
    "hr_hip_roll_joint",
    "fl_hip_pitch_joint",
    "fr_hip_pitch_joint",
    "hl_hip_pitch_joint",
    "hr_hip_pitch_joint",
    "fl_knee_joint",
    "fr_knee_joint",
    "hl_knee_joint",
    "hr_knee_joint",
)

# policy_vec[i] = sdk_vec[POLICY_FROM_SDK[i]]
POLICY_FROM_SDK: Tuple[int, ...] = (0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11)
# sdk_vec[i] = policy_vec[SDK_FROM_POLICY[i]]
SDK_FROM_POLICY: Tuple[int, ...] = (0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11)

# Default standing pose in Policy order (rad)
DEFAULT_Q_POLICY: Tuple[float, ...] = (
    0.0, 0.0, 0.0, 0.0,
    0.8, 0.8, 0.8, 0.8,
    -1.5, -1.5, -1.5, -1.5,
)
DEFAULT_Q_SDK: Tuple[float, ...] = tuple(DEFAULT_Q_POLICY[i] for i in SDK_FROM_POLICY)

# Exact TW-12.urdf revolute limits (rad)
URDF_LOWER_POLICY: Tuple[float, ...] = (
    -0.8727, -0.8727, -0.8727, -0.8727,
    -0.7854, -0.7854, -0.7854, -0.7854,
    -2.7531, -2.7531, -2.7531, -2.7531,
)
URDF_UPPER_POLICY: Tuple[float, ...] = (
    0.8727, 0.8727, 0.8727, 0.8727,
    2.60661, 2.60661, 2.60661, 2.60661,
    -0.5539, -0.5539, -0.5539, -0.5539,
)
URDF_LOWER_SDK: Tuple[float, ...] = tuple(URDF_LOWER_POLICY[i] for i in SDK_FROM_POLICY)
URDF_UPPER_SDK: Tuple[float, ...] = tuple(URDF_UPPER_POLICY[i] for i in SDK_FROM_POLICY)


def sdk_to_policy(values: Sequence[T]) -> List[T]:
    """Reorder a 12-element vector from bpx_sdk per-leg order to Policy grouped order."""
    if len(values) != JOINT_COUNT:
        raise ValueError(f"Expected {JOINT_COUNT} values, got {len(values)}")
    return [values[i] for i in POLICY_FROM_SDK]


def policy_to_sdk(values: Sequence[T]) -> List[T]:
    """Reorder a 12-element vector from Policy grouped order to bpx_sdk per-leg order."""
    if len(values) != JOINT_COUNT:
        raise ValueError(f"Expected {JOINT_COUNT} values, got {len(values)}")
    return [values[i] for i in SDK_FROM_POLICY]


def as_finite_vec(np, value, size: int, name: str):
    """Validate and convert input sequence into finite float32 1D numpy array."""
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise ValueError(f"{name}: expected {size} finite values, got {value!r}")
    return arr


def gravity_from_rpy(rpy: Sequence[float]) -> Tuple[float, float, float]:
    """Project world gravity direction (0, 0, -1) into body frame from ZYX RPY (rad)."""
    if len(rpy) != 3:
        raise ValueError(f"Expected 3-element RPY, got {len(rpy)}")
    roll, pitch = float(rpy[0]), float(rpy[1])
    return (
        math.sin(pitch),
        -math.sin(roll) * math.cos(pitch),
        -math.cos(roll) * math.cos(pitch),
    )


def gravity_from_quat(quat_xyzw: Sequence[float]) -> Tuple[float, float, float]:
    """Project world gravity (0, 0, -1) into body frame from BPX IMU quaternion (x, y, z, w).

    Real BPX firmware (`getImuQuat` / `getImuQuatHighRate`) outputs `(x, y, z, w)` order
    (verified against live telemetry and IMU acceleration).
    """
    if len(quat_xyzw) != 4:
        raise ValueError(f"Expected 4-element quaternion (x, y, z, w), got {len(quat_xyzw)}")
    x, y, z, w = (float(v) for v in quat_xyzw)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-9:
        return (0.0, 0.0, -1.0)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return (
        -2.0 * (x * z - w * y),
        -2.0 * (y * z + w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    )


def policy_gravity(
    rpy: Sequence[float] | None,
    quat_xyzw: Sequence[float] | None,
    source: str = "rpy",
    mode: str = "gravity",
) -> Tuple[float, float, float]:
    """Select IMU gravity source (rpy or quat) and optionally negate for 'up' comparison."""
    if quat_xyzw is not None and (source == "quat" or rpy is None):
        g = gravity_from_quat(quat_xyzw)
    elif rpy is not None:
        g = gravity_from_rpy(rpy)
    else:
        raise ValueError("Neither RPY nor quaternion IMU reading is available")
    return (-g[0], -g[1], -g[2]) if mode == "up" else g


def check_sign_convention(q_sdk: Sequence[float]) -> Tuple[bool, str]:
    """Verify measured SDK joints match TW-12.urdf / baseline (positive pitch, negative knee)."""
    if len(q_sdk) != JOINT_COUNT:
        return False, f"Expected {JOINT_COUNT} joint values, got {len(q_sdk)}"
    knees = [float(q_sdk[i]) for i in (2, 5, 8, 11)]
    pitches = [float(q_sdk[i]) for i in (1, 4, 7, 10)]
    if any(k > 0.25 for k in knees):
        return (
            False,
            f"Sign convention mismatch: measured SDK knee angles {knees} > +0.25 rad "
            f"(expected negative knee in [-2.753, -0.554] rad).",
        )
    if all(p < -0.5 for p in pitches):
        return (
            False,
            f"Sign convention mismatch: all hip_pitch readings {pitches} < -0.5 rad.",
        )
    out_of_bounds: List[str] = []
    for q, lo, hi, name in zip(q_sdk, URDF_LOWER_SDK, URDF_UPPER_SDK, SDK_JOINT_NAMES):
        if float(q) < lo - 0.35 or float(q) > hi + 0.35:
            out_of_bounds.append(f"{name}={float(q):.3f} outside [{lo:.3f}, {hi:.3f}]")
    if out_of_bounds:
        return False, "Joint readings far outside URDF bounds: " + "; ".join(out_of_bounds)
    return True, "Sign convention matches TW-12.urdf / BPX baseline."
