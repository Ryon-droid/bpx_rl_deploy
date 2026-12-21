"""Unified policy loader & runtime supporting DreamWaQ (225D), Flat MLP (45D), and Blind TCN (45D + 42xN)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .constants import (
    ACTOR_OBS_DIM,
    DEFAULT_Q_POLICY,
    HISTORY_OBS_DIM,
    JOINT_COUNT,
    POLICY_JOINT_NAMES,
    as_finite_vec,
)

EXPECTED_OBS_ORDER = [
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
]

EXPECTED_OBS_SCALES = {
    "base_ang_vel": 0.25,
    "projected_gravity": 1.0,
    "velocity_commands": [2.0, 2.0, 0.25],
    "joint_pos_rel": 1.0,
    "joint_vel_rel": 0.05,
    "last_action": 1.0,
}


@dataclass
class PolicyMetadata:
    """Validated policy contract loaded from metadata.json."""

    policy_type: str  # "dreamwaq", "flat", or "blind_tcn"
    base_obs_dim: int
    history_length: int
    history_dim: int
    history_obs_dim: int
    action_dim: int
    action_scale: float
    action_clip: float
    observation_clip: float
    joint_stiffness: float
    joint_damping: float
    control_dt: float
    default_joint_pos: List[float]
    joint_names: List[str]
    observation_scales: Dict[str, Any]
    input_name: str
    output_name: str
    onnx_file: Optional[str]
    torchscript_file: Optional[str]
    raw: Dict[str, Any]


def load_policy_metadata(path: Path) -> PolicyMetadata:
    """Load and strictly validate metadata.json for dreamwaq, flat, or blind_tcn policies."""
    if not path.is_file():
        raise FileNotFoundError(f"metadata.json not found at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))

    base_obs_dim = int(data.get("base_obs_dim", 0))
    if base_obs_dim != ACTOR_OBS_DIM:
        raise ValueError(f"Unsupported base_obs_dim: {base_obs_dim} (expected {ACTOR_OBS_DIM})")
    if int(data.get("action_dim", 0)) != JOINT_COUNT:
        raise ValueError(f"Unsupported action_dim: {data.get('action_dim')} (expected {JOINT_COUNT})")
    if data.get("joint_names") != list(POLICY_JOINT_NAMES):
        raise ValueError(f"Unsupported policy joint ordering: {data.get('joint_names')}")
    if data.get("observation_order") != EXPECTED_OBS_ORDER:
        raise ValueError(f"Unsupported observation_order: {data.get('observation_order')}")
    if data.get("observation_scales") != EXPECTED_OBS_SCALES:
        raise ValueError(f"Unsupported observation_scales: {data.get('observation_scales')}")

    history_length = int(data.get("history_length", 1))
    history_dim = int(data.get("history_dim", base_obs_dim * history_length))
    history_obs_dim = int(data.get("history_obs_dim", base_obs_dim))

    explicit_type = data.get("policy_type")
    if explicit_type in ("dreamwaq", "flat", "blind_tcn"):
        policy_type = str(explicit_type)
    elif history_length == 5 and history_dim == 225 and data.get("input_name") == "history":
        policy_type = "dreamwaq"
    elif history_length == 1 and data.get("input_name") == "obs":
        policy_type = "flat"
    else:
        raise ValueError(
            f"Cannot determine supported policy_type from metadata.json "
            f"(policy_type={explicit_type!r}, history_length={history_length}, history_dim={history_dim})"
        )

    if policy_type == "dreamwaq":
        if history_length != 5 or history_dim != 225:
            raise ValueError(f"dreamwaq requires history_length=5, history_dim=225; got {history_length}, {history_dim}")
        if data.get("observation_clip") != 100.0:
            raise ValueError(f"Unsupported observation_clip: {data.get('observation_clip')!r}")
        if data.get("history_order") != "oldest_to_newest; newest_includes_current; reset_repeats_first_frame":
            raise ValueError(f"Unsupported history_order: {data.get('history_order')!r}")
    elif policy_type == "blind_tcn":
        if history_obs_dim != HISTORY_OBS_DIM or history_length < 1:
            raise ValueError(
                f"blind_tcn requires history_obs_dim={HISTORY_OBS_DIM} and history_length>=1; "
                f"got {history_obs_dim}, {history_length}"
            )

    default_pos = [float(x) for x in data.get("default_joint_pos", DEFAULT_Q_POLICY)]
    if len(default_pos) != JOINT_COUNT:
        raise ValueError(f"default_joint_pos must have {JOINT_COUNT} values")

    return PolicyMetadata(
        policy_type=policy_type,
        base_obs_dim=base_obs_dim,
        history_length=history_length,
        history_dim=history_dim,
        history_obs_dim=history_obs_dim,
        action_dim=JOINT_COUNT,
        action_scale=float(data["action_scale"]),
        action_clip=float(data["action_clip"]),
        observation_clip=float(data.get("observation_clip", 100.0)),
        joint_stiffness=float(data["joint_stiffness"]),
        joint_damping=float(data["joint_damping"]),
        control_dt=float(data["control_dt"]),
        default_joint_pos=default_pos,
        joint_names=list(data["joint_names"]),
        observation_scales=dict(data["observation_scales"]),
        input_name=str(data.get("input_name", "history" if policy_type == "dreamwaq" else "obs")),
        output_name=str(data.get("output_name", "actions")),
        onnx_file=data.get("onnx_file"),
        torchscript_file=data.get("torchscript_file"),
        raw=data,
    )


def build_observation_45(
    np,
    default_q,
    omega,
    gravity,
    command,
    q_policy,
    dq_policy,
    previous_action,
    obs_clip: float = 100.0,
    action_clip: float = 4.0,
):
    """Build exact 45D scaled proprioceptive observation (clip raw then scale)."""
    omega = as_finite_vec(np, omega, 3, "omega")
    gravity = as_finite_vec(np, gravity, 3, "gravity")
    command = as_finite_vec(np, command, 3, "command")
    q_policy = as_finite_vec(np, q_policy, 12, "q_policy")
    dq_policy = as_finite_vec(np, dq_policy, 12, "dq_policy")
    previous_action = as_finite_vec(np, previous_action, 12, "previous_action")
    return np.concatenate(
        (
            np.clip(omega, -obs_clip, obs_clip) * 0.25,
            np.clip(gravity, -obs_clip, obs_clip),
            np.clip(command, -obs_clip, obs_clip) * np.array([2.0, 2.0, 0.25], dtype=np.float32),
            np.clip(q_policy - default_q, -obs_clip, obs_clip),
            np.clip(dq_policy, -obs_clip, obs_clip) * 0.05,
            np.clip(previous_action, -action_clip, action_clip),
        )
    ).astype(np.float32)


class PolicyRuntime:
    """Manages history buffering and ONNX/TorchScript inference for any supported BPX policy."""

    def __init__(self, np, policy_dir: Path, meta: PolicyMetadata, backend: str = "auto"):
        self._np = np
        self.policy_dir = policy_dir
        self.meta = meta
        self._frames = None
        self.backend_desc, self._infer_raw = self._load_backend(backend)

    def _load_backend(self, backend: str) -> Tuple[str, Callable[..., Any]]:
        np = self._np
        use_onnx = backend == "onnx"
        use_torch = backend == "torch"

        if backend == "auto":
            if self.meta.onnx_file and (self.policy_dir / self.meta.onnx_file).is_file():
                try:
                    import onnxruntime  # noqa: F401
                    use_onnx = True
                except ImportError:
                    use_torch = True
            else:
                use_torch = True

        if use_onnx:
            if not self.meta.onnx_file:
                raise ValueError("metadata.json does not specify onnx_file")
            import onnxruntime as ort

            model_path = self.policy_dir / self.meta.onnx_file
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            out_name = self.meta.output_name
            in_names = [i.name for i in sess.get_inputs()]
            if self.meta.policy_type == "dreamwaq" and in_names != [self.meta.input_name]:
                raise ValueError(f"Unexpected ONNX inputs {in_names} for dreamwaq")

            def _run_onnx(feed: Dict[str, Any]):
                out = np.asarray(sess.run([out_name], feed)[0])
                if out.shape != (1, JOINT_COUNT):
                    raise ValueError(f"Unexpected ONNX output shape: {out.shape}")
                return np.clip(as_finite_vec(np, out[0], JOINT_COUNT, "policy output"), -self.meta.action_clip, self.meta.action_clip)

            return f"onnxruntime ({model_path.name})", _run_onnx

        if use_torch:
            if not self.meta.torchscript_file:
                raise ValueError("metadata.json does not specify torchscript_file")
            import torch

            model_path = self.policy_dir / self.meta.torchscript_file
            mod = torch.jit.load(str(model_path), map_location="cpu")
            mod.eval()

            def _run_torch(feed: Dict[str, Any]):
                with torch.inference_mode():
                    if self.meta.policy_type == "blind_tcn":
                        out = mod(torch.from_numpy(feed["obs"]), torch.from_numpy(feed["history"])).cpu().numpy()
                    else:
                        tensor = torch.from_numpy(feed[self.meta.input_name])
                        out = mod(tensor).cpu().numpy()
                if out.shape != (1, JOINT_COUNT):
                    raise ValueError(f"Unexpected TorchScript output shape: {out.shape}")
                return np.clip(as_finite_vec(np, out[0], JOINT_COUNT, "policy output"), -self.meta.action_clip, self.meta.action_clip)

            return f"torchscript ({model_path.name})", _run_torch

        raise RuntimeError(f"Unsupported backend: {backend}")

    def reset(self) -> None:
        self._frames = None

    def infer(self, obs_45):
        """Append 45D obs to internal history buffer (if used) and run one inference step."""
        np = self._np
        frame = as_finite_vec(np, obs_45, ACTOR_OBS_DIM, "observation")

        if self.meta.policy_type == "flat":
            return self._infer_raw({self.meta.input_name: frame.reshape(1, ACTOR_OBS_DIM)})

        if self.meta.policy_type == "dreamwaq":
            if self._frames is None:
                self._frames = np.tile(frame, (self.meta.history_length, 1))
            else:
                self._frames[:-1] = self._frames[1:]
                self._frames[-1] = frame
            hist = self._frames.reshape(1, self.meta.history_dim).copy()
            return self._infer_raw({self.meta.input_name: hist})

        # blind_tcn: 42D proprioceptive history (excludes 3D velocity commands at [6:9])
        h_t = np.concatenate((frame[0:6], frame[9:45])).astype(np.float32)
        if self._frames is None:
            self._frames = np.tile(h_t[:, None], (1, self.meta.history_length))
        else:
            self._frames[:, :-1] = self._frames[:, 1:]
            self._frames[:, -1] = h_t
        return self._infer_raw(
            {
                "obs": frame.reshape(1, ACTOR_OBS_DIM),
                "history": self._frames.reshape(1, HISTORY_OBS_DIM, self.meta.history_length).copy(),
            }
        )
