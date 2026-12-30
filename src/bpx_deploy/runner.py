"""Hardware-verified 50 Hz policy runner with 200 Hz command keepalive and safety watchdogs."""

from __future__ import annotations

import json
import math
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .constants import (
    CMD_BOUNDS,
    DEFAULT_JOINT_STATE_PORT,
    DEFAULT_KD,
    DEFAULT_KP,
    DEFAULT_POLICY_DIR,
    DEFAULT_ROBOT_IP,
    DEFAULT_ROBOT_STATE_PORT,
    JOINT_COUNT,
    URDF_LOWER_POLICY,
    URDF_LOWER_SDK,
    URDF_UPPER_POLICY,
    URDF_UPPER_SDK,
    as_finite_vec,
    check_sign_convention,
    gravity_from_quat,
    gravity_from_rpy,
    policy_gravity,
    policy_to_sdk,
    sdk_to_policy,
)
from .policy_runtime import PolicyRuntime, build_observation_45, load_policy_metadata
from .sdk_client import BpxSdkClient
from .teleop import KeyboardTeleop

CMD_SEND_HZ: float = 200.0
TRACK_ERR_FRAMES: int = 40


@dataclass
class DeployConfig:
    """Complete deployment runtime configuration."""

    policy_dir: Path = DEFAULT_POLICY_DIR
    backend: str = "auto"
    sdk_backend: str = "mirrorme"
    robot_ip: str = DEFAULT_ROBOT_IP
    robot_state_port: int = DEFAULT_ROBOT_STATE_PORT
    joint_state_port: int = DEFAULT_JOINT_STATE_PORT
    command: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    duration: float = 10.0
    gravity_source: str = "rpy"
    gravity_mode: str = "gravity"
    enable_control: bool = False
    confirm_calibration: bool = False
    max_target_error: float = 1.5
    ramp_s: float = 1.0
    stand_up_s: float = 2.5
    hold_s: float = 1.0
    sit_down_s: float = 2.0
    stand_pose: Optional[List[float]] = None
    official_stand: bool = False
    stand_kp: float = 50.0
    stand_kd: float = 1.5
    kp: float = DEFAULT_KP
    kd: float = DEFAULT_KD
    sit_down_first: bool = False
    keyboard: bool = False
    skip_model_check: bool = False
    skip_sign_check: bool = False
    debug: bool = False
    trace_policy: Optional[Path] = None
    offline: bool = False
    cmd_send_hz: float = CMD_SEND_HZ
    track_err_frames: int = TRACK_ERR_FRAMES
    extra: dict = field(default_factory=dict)


def run_deploy(cfg: DeployConfig) -> None:
    """Execute offline check, official-stand query, read-only check, or active closed-loop deployment."""
    import numpy as np

    if not math.isfinite(cfg.duration) or cfg.duration <= 0.0 or not (0.0 < cfg.max_target_error <= 2.0):
        raise ValueError("Invalid --duration or --max-target-error (must be in (0, 2.0])")

    command = as_finite_vec(np, cfg.command, 3, "command")
    if np.any(np.abs(command) > np.asarray(CMD_BOUNDS, dtype=np.float32)):
        raise ValueError(f"Command {command.tolist()} outside bounds {CMD_BOUNDS}")

    if cfg.enable_control and (not cfg.confirm_calibration or cfg.offline):
        raise ValueError("--enable-control requires --confirm-calibration and cannot be combined with --offline")
    if cfg.offline and cfg.official_stand:
        raise ValueError("--official-stand cannot be combined with --offline")

    meta = load_policy_metadata(cfg.policy_dir / "metadata.json")
    default_q = as_finite_vec(np, meta.default_joint_pos, JOINT_COUNT, "default_q")
    target_lower = np.asarray(URDF_LOWER_POLICY, dtype=np.float32)
    target_upper = np.asarray(URDF_UPPER_POLICY, dtype=np.float32)
    stand_q = (
        as_finite_vec(np, cfg.stand_pose, JOINT_COUNT, "stand_pose")
        if cfg.stand_pose is not None
        else default_q
    )
    if np.any(stand_q < target_lower) or np.any(stand_q > target_upper):
        raise ValueError(f"Stand pose {stand_q.round(3).tolist()} outside URDF joint limits")
    stand_q_sdk = np.asarray(policy_to_sdk(stand_q.tolist()), dtype=np.float32)

    if cfg.official_stand:
        q_raw = BpxSdkClient.run_official_stand(cfg.robot_ip, cfg.robot_state_port, sdk_backend=cfg.sdk_backend)
        q_pol = np.asarray(sdk_to_policy(q_raw), dtype=np.float32)
        print("official stand q_pol:", np.array2string(q_pol, precision=4))
        print("offset from default_joint_pos:", np.array2string(q_pol - default_q, precision=4))
        print("reuse with: --stand-pose " + " ".join(f"{v:.4f}" for v in q_pol))
        return

    runtime = PolicyRuntime(np, cfg.policy_dir, meta, backend=cfg.backend)
    print(f"[Deploy] Loaded {meta.policy_type} via {runtime.backend_desc}", flush=True)

    previous = np.zeros(JOINT_COUNT, dtype=np.float32)
    if cfg.offline:
        g_off = policy_gravity((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), cfg.gravity_source, cfg.gravity_mode)
        obs = build_observation_45(
            np,
            default_q,
            [0.0, 0.0, 0.0],
            g_off,
            command,
            default_q,
            [0.0] * JOINT_COUNT,
            previous,
            obs_clip=meta.observation_clip,
            action_clip=meta.action_clip,
        )
        action = runtime.infer(obs)
        target_pol = np.clip(default_q + meta.action_scale * action, target_lower, target_upper)
        print("offline action:", np.array2string(action, precision=4))
        print("policy target (URDF-limited):", np.array2string(target_pol, precision=4))
        return

    if cfg.enable_control and cfg.sit_down_first:
        BpxSdkClient.run_sit_down_first(cfg.robot_ip, cfg.robot_state_port, sdk_backend=cfg.sdk_backend)

    client = BpxSdkClient(
        robot_ip=cfg.robot_ip,
        robot_state_port=cfg.robot_state_port,
        joint_state_port=cfg.joint_state_port,
        enable_control=cfg.enable_control,
        skip_model_check=cfg.skip_model_check,
        sdk_backend=cfg.sdk_backend,
    )

    stopped = [False]
    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sig(_sig, _frame):
        stopped[0] = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    trace = None
    clean_stop = False
    init_q_sdk = None
    handoff_target_sdk = None

    try:
        if cfg.trace_policy is not None:
            cfg.trace_policy.parent.mkdir(parents=True, exist_ok=True)
            trace = cfg.trace_policy.open("x", encoding="utf-8")

        client.connect(timeout_s=10.0, stopped_flag=stopped)

        if cfg.enable_control:
            init_q_list = client.wait_initial_high_rate_pos(timeout_s=5.0, stopped_flag=stopped)
            init_q_sdk = as_finite_vec(np, init_q_list, JOINT_COUNT, "initial high-rate position")

            ok, sign_msg = check_sign_convention(init_q_sdk.tolist())
            print(f"[Deploy] {sign_msg}", flush=True)
            if not ok and not cfg.skip_sign_check:
                raise RuntimeError(sign_msg)

            init_target_sdk = np.clip(init_q_sdk, URDF_LOWER_SDK, URDF_UPPER_SDK)
            if not client.send_joint_command(
                [cfg.stand_kp] * JOINT_COUNT,
                init_target_sdk.tolist(),
                [cfg.stand_kd] * JOINT_COUNT,
            ):
                raise RuntimeError("Failed to initialize joint PD gains")
            handoff_target_sdk = init_target_sdk

            if cfg.stand_up_s > 0.0:
                print(f"[Deploy] Standing up smoothly over {cfg.stand_up_s:.1f}s...", flush=True)
                client.interpolate_pose(
                    init_target_sdk.tolist(),
                    stand_q_sdk.tolist(),
                    cfg.stand_up_s,
                    cfg.stand_kp,
                    cfg.stand_kd,
                    stopped,
                )
                if not stopped[0]:
                    handoff_target_sdk = stand_q_sdk
                if cfg.hold_s > 0.0:
                    print(
                        f"[Deploy] Holding stand pose for {cfg.hold_s:.1f}s at Kp={cfg.kp} Kd={cfg.kd}...",
                        flush=True,
                    )
                    client.interpolate_pose(
                        stand_q_sdk.tolist(),
                        stand_q_sdk.tolist(),
                        cfg.hold_s,
                        cfg.kp,
                        cfg.kd,
                        stopped,
                    )

        print(
            "Mode:",
            f"ACTIVE ({client.sdk_name} JointLevelControl)" if cfg.enable_control else f"READ ONLY ({client.sdk_name})",
            flush=True,
        )

        kp_run = [cfg.kp] * JOINT_COUNT
        kd_run = [cfg.kd] * JOINT_COUNT
        zero_vec = [0.0] * JOINT_COUNT
        last_stamp = None
        last_change = time.monotonic()
        next_tick = start = time.monotonic()
        last_report = 0.0
        last_q_sdk = init_q_sdk
        bad_frames = 0
        ramp_start = None
        anchor_pol = None
        last_cmd_sdk = None

        if cfg.enable_control and handoff_target_sdk is not None:
            anchor_pol = np.asarray(sdk_to_policy(handoff_target_sdk.tolist()), dtype=np.float32)
            print(f"[Deploy] Handoff target (policy order): {anchor_pol.round(3)}", flush=True)
            last_cmd_sdk = handoff_target_sdk.tolist()

        teleop_ctx = KeyboardTeleop(command.tolist()) if cfg.keyboard else None
        if teleop_ctx is not None:
            teleop_ctx.__enter__()

        try:
            while not stopped[0] and time.monotonic() - start < cfg.duration:
                if teleop_ctx is not None:
                    teleop_ctx.poll()
                    if teleop_ctx.quit_requested:
                        stopped[0] = True
                        break
                    command = as_finite_vec(np, teleop_ctx.cmd, 3, "teleop command")

                now = time.monotonic()
                if now < next_tick:
                    # 200 Hz keepalive refresh prevents BPX firmware watchdog dropping joint control
                    while True:
                        remain = next_tick - time.monotonic()
                        if remain <= 0.0:
                            break
                        if cfg.enable_control and last_cmd_sdk is not None:
                            client.send_joint_command(kp_run, last_cmd_sdk, kd_run, zero_vec, zero_vec)
                        time.sleep(min(1.0 / cfg.cmd_send_hz, remain))
                    continue

                if now - next_tick > 0.06:
                    raise RuntimeError("Control loop overrun > 60 ms (emergency stop)")
                next_tick += meta.control_dt

                if not client.is_connected():
                    raise RuntimeError(f"{client.sdk_name} connection lost")

                tel = client.read_telemetry()
                if tel.q_sdk is None or tel.dq_sdk is None or tel.omega is None or (tel.rpy is None and tel.quat_xyzw is None):
                    if now - last_change > 0.25:
                        raise RuntimeError("Timed out waiting for robot state telemetry")
                    continue

                if tel.stamp is not None and tel.stamp != last_stamp:
                    last_stamp = tel.stamp
                    last_change = now
                elif tel.stamp is None:
                    last_change = now

                if now - last_change > 0.30:
                    raise RuntimeError(
                        f"Feedback sequence/timestamp stopped advancing "
                        f"(seq={tel.stamp}, motion={client.get_motion_state()}, conn={client.is_connected()})"
                    )

                if cfg.debug and now - start < 2.0:
                    print(
                        f"[dbg] t={now - start:5.2f} seq={tel.stamp} motion={client.get_motion_state()} "
                        f"conn={client.is_connected()}",
                        flush=True,
                    )

                q_sdk = as_finite_vec(np, tel.q_sdk, JOINT_COUNT, "joint position")
                dq_sdk = as_finite_vec(np, tel.dq_sdk, JOINT_COUNT, "joint velocity")
                last_q_sdk = q_sdk
                omega = as_finite_vec(np, tel.omega, 3, "IMU omega")

                rpy = as_finite_vec(np, tel.rpy, 3, "IMU RPY") if tel.rpy is not None else None
                quat = as_finite_vec(np, tel.quat_xyzw, 4, "IMU Quat") if tel.quat_xyzw is not None else None

                if rpy is not None and (abs(float(rpy[0])) > 0.7 or abs(float(rpy[1])) > 0.7):
                    raise RuntimeError(f"Robot tilt exceeds limit: rpy={rpy.round(3)}")

                proj_g = np.asarray(
                    policy_gravity(
                        rpy.tolist() if rpy is not None else None,
                        quat.tolist() if quat is not None else None,
                        source=cfg.gravity_source,
                        mode=cfg.gravity_mode,
                    ),
                    dtype=np.float32,
                )
                if abs(float(proj_g[2])) < math.cos(0.7):
                    raise RuntimeError(f"Projected gravity tilt exceeds limit: g={proj_g.round(3)}")

                q_pol = np.asarray(sdk_to_policy(q_sdk.tolist()), dtype=np.float32)
                dq_pol = np.asarray(sdk_to_policy(dq_sdk.tolist()), dtype=np.float32)
                obs = build_observation_45(
                    np,
                    default_q,
                    omega,
                    proj_g,
                    command,
                    q_pol,
                    dq_pol,
                    previous,
                    obs_clip=meta.observation_clip,
                    action_clip=meta.action_clip,
                )
                action = runtime.infer(obs)
                target_pol = np.clip(default_q + meta.action_scale * action, target_lower, target_upper)

                if cfg.enable_control and cfg.ramp_s > 0.0 and anchor_pol is not None:
                    if ramp_start is None:
                        ramp_start = now
                    ramp = min(1.0, (now - ramp_start) / cfg.ramp_s)
                    if ramp < 1.0:
                        target_pol = np.clip(anchor_pol + ramp * (target_pol - anchor_pol), target_lower, target_upper)

                if cfg.enable_control:
                    err_vec = np.abs(target_pol - q_pol)
                    max_idx = int(np.argmax(err_vec))
                    max_err = float(err_vec[max_idx])
                    bad_frames = bad_frames + 1 if max_err > cfg.max_target_error else 0
                    if bad_frames > cfg.track_err_frames:
                        raise RuntimeError(
                            f"Policy target differs too much from measured position "
                            f"({max_err:.3f} > {cfg.max_target_error:.3f} rad at joint {max_idx}) "
                            f"for {cfg.track_err_frames} frames"
                        )
                    last_cmd_sdk = policy_to_sdk(target_pol.tolist())
                    if not client.send_joint_command(kp_run, last_cmd_sdk, kd_run, zero_vec, zero_vec):
                        raise RuntimeError(f"setJointCommand rejected by {client.sdk_name}")
                    previous = np.clip((target_pol - default_q) / meta.action_scale, -meta.action_clip, meta.action_clip)

                if trace is not None:
                    record = {
                        "t_s": now - start,
                        "feedback_stamp": tel.stamp,
                        "obs": obs.tolist(),
                        "action": action.tolist(),
                        "target_policy_rad": target_pol.tolist(),
                        "target_source": "policy",
                        "command_sent": cfg.enable_control,
                    }
                    trace.write(json.dumps(record, separators=(",", ":")) + "\n")

                if now - last_report >= 1.0:
                    g_info = f"g={proj_g.round(3)}"
                    if not cfg.enable_control and rpy is not None and quat is not None:
                        g_r = np.asarray(gravity_from_rpy(rpy.tolist()), dtype=np.float32)
                        g_q = np.asarray(gravity_from_quat(quat.tolist()), dtype=np.float32)
                        g_info += f" g_rpy={g_r.round(3)} g_quat={g_q.round(3)}"
                    rpy_str = str(rpy.round(3)) if rpy is not None else "None"
                    print(
                        f"t={now - start:5.1f}s cmd={command.round(2)} rpy={rpy_str} {g_info} "
                        f"q_pol={q_pol.round(3)} target={target_pol.round(3)}",
                        flush=True,
                    )
                    if cfg.debug:
                        print(
                            f"  knee_action={action[8:].round(3)} "
                            f"knee_target_before_limits={(default_q[8:] + meta.action_scale * action[8:]).round(3)}",
                            flush=True,
                        )
                    last_report = now

            clean_stop = True
        finally:
            if teleop_ctx is not None:
                teleop_ctx.__exit__(None, None, None)

        if client.activated and clean_stop and cfg.sit_down_s > 0.0 and init_q_sdk is not None and last_q_sdk is not None:
            print(f"[Deploy] Clean stop: softly returning to initial pose over {cfg.sit_down_s:.1f}s...", flush=True)
            stopped[0] = False
            client.interpolate_pose(
                last_q_sdk.tolist(),
                init_q_sdk.tolist(),
                cfg.sit_down_s,
                min(cfg.stand_kp, 40.0),
                cfg.stand_kd,
                stopped,
            )
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        try:
            client.disconnect(zero_if_activated=True)
        finally:
            if trace is not None:
                trace.close()
