#!/usr/bin/env python3
"""Collect real-robot in-air chirp excitation data on MirrorMe BPX (TW-12) for PACE sysid in bpx_train."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bpx_deploy.constants import (
    DEFAULT_JOINT_STATE_PORT,
    DEFAULT_KD,
    DEFAULT_KP,
    DEFAULT_ROBOT_IP,
    DEFAULT_ROBOT_STATE_PORT,
)
from bpx_deploy.pace_collector import ChirpConfig, collect_chirp_data, save_chirp_dataset

DEPLOY_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP)
    p.add_argument("--robot-state-port", type=int, default=DEFAULT_ROBOT_STATE_PORT)
    p.add_argument("--joint-state-port", type=int, default=DEFAULT_JOINT_STATE_PORT)
    p.add_argument("--duration-s", type=float, default=20.0)
    p.add_argument("--f-start-hz", type=float, default=0.2)
    p.add_argument("--f-end-hz", type=float, default=4.0)
    p.add_argument("--sample-rate-hz", type=float, default=200.0)
    p.add_argument("--amplitudes", nargs=3, type=float, default=[0.25, 0.35, 0.45], metavar=("ROLL", "PITCH", "KNEE"))
    p.add_argument("--kp", type=float, default=DEFAULT_KP)
    p.add_argument("--kd", type=float, default=DEFAULT_KD)
    p.add_argument("--output", type=Path, default=DEPLOY_ROOT / "logs" / "pace" / "real_chirp.npz")
    p.add_argument("--mock", action="store_true", help="Generate mock chirp dataset without hardware")
    p.add_argument("--skip-sign-check", action="store_true")
    args = p.parse_args()

    cfg = ChirpConfig(
        duration_s=args.duration_s,
        f_start_hz=args.f_start_hz,
        f_end_hz=args.f_end_hz,
        sample_rate_hz=args.sample_rate_hz,
        amplitudes_by_type_rad=tuple(args.amplitudes),  # type: ignore[arg-type]
    )
    dataset = collect_chirp_data(
        cfg,
        robot_ip=args.robot_ip,
        robot_state_port=args.robot_state_port,
        joint_state_port=args.joint_state_port,
        kp=args.kp,
        kd=args.kd,
        mock=args.mock,
        skip_sign_check=args.skip_sign_check,
    )
    save_chirp_dataset(args.output, dataset)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
