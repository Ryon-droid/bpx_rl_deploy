"""Safe in-air logarithmic chirp excitation generator & real-robot PACE data collector."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .constants import (
    DEFAULT_KD,
    DEFAULT_KP,
    DEFAULT_Q_POLICY,
    DEFAULT_Q_SDK,
    JOINT_COUNT,
    URDF_LOWER_POLICY,
    URDF_UPPER_POLICY,
    check_sign_convention,
    policy_to_sdk,
    sdk_to_policy,
)
from .sdk_client import BpxSdkClient


@dataclass
class ChirpConfig:
    """Configuration for multi-joint logarithmic chirp excitation."""

    duration_s: float = 20.0
    f_start_hz: float = 0.2
    f_end_hz: float = 4.0
    sample_rate_hz: float = 200.0
    ramp_duration_s: float = 2.0
    amplitudes_by_type_rad: Tuple[float, float, float] = (0.25, 0.35, 0.45)
    leg_phase_offsets_rad: Tuple[float, float, float, float] = (
        0.0,
        math.pi * 0.5,
        math.pi,
        math.pi * 1.5,
    )
    safety_limit_margin_rad: float = 0.15
    center_pos_policy: Tuple[float, ...] = field(default_factory=lambda: DEFAULT_Q_POLICY)


def _tukey_envelope(t: float, duration_s: float, ramp_s: float) -> float:
    if ramp_s <= 0.0:
        return 1.0
    ramp = min(ramp_s, 0.45 * duration_s)
    if t < ramp:
        return 0.5 * (1.0 - math.cos(math.pi * t / ramp))
    if t > duration_s - ramp:
        return 0.5 * (1.0 - math.cos(math.pi * (duration_s - t) / ramp))
    return 1.0


def _tukey_envelope_deriv(t: float, duration_s: float, ramp_s: float) -> float:
    if ramp_s <= 0.0:
        return 0.0
    ramp = min(ramp_s, 0.45 * duration_s)
    if t < ramp:
        return 0.5 * (math.pi / ramp) * math.sin(math.pi * t / ramp)
    if t > duration_s - ramp:
        return -0.5 * (math.pi / ramp) * math.sin(math.pi * (duration_s - t) / ramp)
    return 0.0


def generate_chirp_trajectory(cfg: ChirpConfig | None = None) -> Dict[str, List]:
    """Generate a URDF-limit-safe logarithmic chirp trajectory in Policy and SDK joint orders."""
    cfg = cfg or ChirpConfig()
    if cfg.duration_s <= 0.0 or cfg.sample_rate_hz <= 0.0:
        raise ValueError("duration_s and sample_rate_hz must be positive")
    if cfg.f_start_hz <= 0.0 or cfg.f_end_hz <= cfg.f_start_hz:
        raise ValueError("Require 0 < f_start_hz < f_end_hz")

    dt = 1.0 / cfg.sample_rate_hz
    num_steps = int(round(cfg.duration_s * cfg.sample_rate_hz)) + 1
    k_log = math.log(cfg.f_end_hz / cfg.f_start_hz)
    coeff = 2.0 * math.pi * cfg.f_start_hz * cfg.duration_s / k_log
    type_freq_scale = (0.85, 1.0, 1.10)
    margin = cfg.safety_limit_margin_rad

    times: List[float] = []
    q_cmd_sim: List[List[float]] = []
    dq_cmd_sim: List[List[float]] = []
    q_cmd_sdk: List[List[float]] = []
    dq_cmd_sdk: List[List[float]] = []

    for step in range(num_steps):
        t = min(step * dt, cfg.duration_s)
        times.append(t)
        env = _tukey_envelope(t, cfg.duration_s, cfg.ramp_duration_s)
        denv = _tukey_envelope_deriv(t, cfg.duration_s, cfg.ramp_duration_s)
        exp_term = math.exp((t / cfg.duration_s) * k_log)
        base_phase = coeff * (exp_term - 1.0)
        base_omega = 2.0 * math.pi * cfg.f_start_hz * exp_term

        q_row = [0.0] * JOINT_COUNT
        dq_row = [0.0] * JOINT_COUNT
        for j in range(JOINT_COUNT):
            j_type = j // 4
            leg_idx = j % 4
            amp = cfg.amplitudes_by_type_rad[j_type]
            sign = -1.0 if (j_type == 0 and leg_idx in (1, 3)) else 1.0
            phase = type_freq_scale[j_type] * base_phase + cfg.leg_phase_offsets_rad[leg_idx]
            omega = type_freq_scale[j_type] * base_omega

            center = cfg.center_pos_policy[j]
            lo = URDF_LOWER_POLICY[j] + margin
            hi = URDF_UPPER_POLICY[j] - margin
            if lo > hi:
                mid = 0.5 * (URDF_LOWER_POLICY[j] + URDF_UPPER_POLICY[j])
                lo = hi = mid

            eff_amp = min(amp, max(0.0, min(center - lo, hi - center)))
            sin_p = math.sin(phase)
            cos_p = math.cos(phase)
            q_val = center + sign * eff_amp * env * sin_p
            dq_val = sign * eff_amp * (denv * sin_p + env * omega * cos_p)
            if q_val < lo:
                q_val, dq_val = lo, 0.0
            elif q_val > hi:
                q_val, dq_val = hi, 0.0
            q_row[j] = q_val
            dq_row[j] = dq_val

        q_cmd_sim.append(q_row)
        dq_cmd_sim.append(dq_row)
        q_cmd_sdk.append(policy_to_sdk(q_row))
        dq_cmd_sdk.append(policy_to_sdk(dq_row))

    return {
        "time": times,
        "q_cmd_sim": q_cmd_sim,
        "dq_cmd_sim": dq_cmd_sim,
        "q_cmd_sdk": q_cmd_sdk,
        "dq_cmd_sdk": dq_cmd_sdk,
    }


def save_chirp_dataset(output_path: Path, payload: Dict[str, Any]) -> None:
    """Save chirp dataset as .npz (+ .json metadata), and .pt if PyTorch is installed."""
    import numpy as np

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".npz":
        np.savez(output_path, **{k: np.asarray(v) for k, v in payload.items() if k != "meta"})
        meta_path = output_path.with_suffix(".json")
        meta_path.write_text(json.dumps(payload["meta"], indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[PACE] Saved {output_path} and {meta_path}", flush=True)
    elif output_path.suffix == ".json":
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        print(f"[PACE] Saved {output_path}", flush=True)

    try:
        import torch

        pt_path = output_path if output_path.suffix == ".pt" else output_path.with_suffix(".pt")
        pt_payload = {
            k: (torch.tensor(v, dtype=torch.float32) if k != "meta" else v)
            for k, v in payload.items()
        }
        torch.save(pt_payload, pt_path)
        print(f"[PACE] Saved PyTorch dataset to {pt_path}", flush=True)
    except ImportError:
        pass


def collect_chirp_data(
    chirp_cfg: ChirpConfig,
    robot_ip: str = "10.21.20.1",
    robot_state_port: int = 9873,
    joint_state_port: int = 7895,
    kp: float = DEFAULT_KP,
    kd: float = DEFAULT_KD,
    mock: bool = False,
    skip_sign_check: bool = False,
) -> Dict[str, Any]:
    """Run suspended in-air chirp excitation on real BPX (or mock model) and return recorded dataset."""
    traj = generate_chirp_trajectory(chirp_cfg)
    if mock:
        times = traj["time"]
        q_cmd_sim = traj["q_cmd_sim"]
        dq_cmd_sim = traj["dq_cmd_sim"]
        dt = times[1] - times[0] if len(times) > 1 else 0.005
        q_cur = list(DEFAULT_Q_POLICY)
        dq_cur = [0.0] * JOINT_COUNT
        q_meas, dq_meas, tau_meas = [], [], []
        for idx in range(len(q_cmd_sim)):
            q_des = q_cmd_sim[max(0, idx - 2)]
            tau_row = []
            for j in range(JOINT_COUNT):
                tau = kp * (q_des[j] - q_cur[j]) - kd * dq_cur[j] - 0.08 * dq_cur[j]
                tau_row.append(tau)
                ddq = tau / 0.035
                dq_cur[j] = 0.92 * dq_cur[j] + ddq * dt
                q_cur[j] += dq_cur[j] * dt
            q_meas.append(list(q_cur))
            dq_meas.append(list(dq_cur))
            tau_meas.append(tau_row)
        return {
            "time": times,
            "q_cmd_sim": q_cmd_sim,
            "dq_cmd_sim": dq_cmd_sim,
            "q_meas_sim": q_meas,
            "dq_meas_sim": dq_meas,
            "tau_meas_sim": tau_meas,
            "meta": {"mode": "mock", "kp": kp, "kd": kd, "sample_rate_hz": chirp_cfg.sample_rate_hz},
        }

    client = BpxSdkClient(
        robot_ip=robot_ip,
        robot_state_port=robot_state_port,
        joint_state_port=joint_state_port,
        enable_control=True,
    )
    stopped = [False]
    client.connect(timeout_s=10.0, stopped_flag=stopped)
    try:
        init_q_sdk = client.wait_initial_high_rate_pos(timeout_s=5.0, stopped_flag=stopped)
        ok, msg = check_sign_convention(init_q_sdk)
        print(f"[PACE] Sign check: {msg}", flush=True)
        if not ok and not skip_sign_check:
            raise RuntimeError(msg)

        temps = client.get_motor_temperatures()
        if temps is not None and max(temps) > 75.0:
            raise RuntimeError(f"Motor temperature too high ({max(temps):.1f} C)")

        kp_vec = [kp] * JOINT_COUNT
        kd_vec = [kd] * JOINT_COUNT
        zero_vec = [0.0] * JOINT_COUNT
        if not client.send_joint_command(kp_vec, init_q_sdk, kd_vec, zero_vec, zero_vec):
            raise RuntimeError("Failed to initialize PD gains")

        stand_sdk = list(DEFAULT_Q_SDK)
        print("[PACE] Ramping to standing pose over 3.0s...", flush=True)
        client.interpolate_pose(init_q_sdk, stand_sdk, 3.0, kp, kd, stopped)
        client.interpolate_pose(stand_sdk, stand_sdk, 1.0, kp, kd, stopped)

        dt = 1.0 / chirp_cfg.sample_rate_hz
        times_out, q_meas, dq_meas, tau_meas, seqs = [], [], [], [], []
        print(f"[PACE] Executing chirp ({len(traj['q_cmd_sdk'])} steps @ {chirp_cfg.sample_rate_hz} Hz)...", flush=True)
        t_start = time.monotonic()
        for idx, cmd_sdk in enumerate(traj["q_cmd_sdk"]):
            if not client.send_joint_command(kp_vec, cmd_sdk, kd_vec, zero_vec, zero_vec):
                raise RuntimeError(f"Failed sending chirp command at step {idx}")
            tel = client.read_telemetry()
            q_hr = tel.q_sdk or list(cmd_sdk)
            dq_hr = tel.dq_sdk or list(zero_vec)
            tau_hr = tel.tau_sdk or list(zero_vec)
            times_out.append(time.monotonic() - t_start)
            q_meas.append(sdk_to_policy(q_hr))
            dq_meas.append(sdk_to_policy(dq_hr))
            tau_meas.append(sdk_to_policy(tau_hr))
            seqs.append(int(tel.stamp or idx))
            sleep_t = t_start + (idx + 1) * dt - time.monotonic()
            if sleep_t > 0:
                time.sleep(sleep_t)

        print("[PACE] Chirp complete. Returning smoothly to initial pose...", flush=True)
        client.interpolate_pose(stand_sdk, init_q_sdk, 2.0, kp, kd, stopped)
        return {
            "time": times_out,
            "q_cmd_sim": traj["q_cmd_sim"],
            "dq_cmd_sim": traj["dq_cmd_sim"],
            "q_meas_sim": q_meas,
            "dq_meas_sim": dq_meas,
            "tau_meas_sim": tau_meas,
            "seq": seqs,
            "meta": {"mode": "real_bpx", "robot_ip": robot_ip, "kp": kp, "kd": kd, "sample_rate_hz": chirp_cfg.sample_rate_hz},
        }
    finally:
        client.disconnect(zero_if_activated=True)
