#!/usr/bin/env python3
"""Unified CLI entrypoint for deploying BPX policies (DreamWaQ, Flat MLP, Blind TCN) via mirrorme_robot_sdk."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bpx_deploy.constants import (
    DEFAULT_JOINT_STATE_PORT,
    DEFAULT_KD,
    DEFAULT_KP,
    DEFAULT_POLICY_DIR,
    DEFAULT_ROBOT_IP,
    DEFAULT_ROBOT_STATE_PORT,
)
from bpx_deploy.runner import DeployConfig, run_deploy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY_DIR, help="Directory with metadata.json & model")
    p.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto", help="Inference backend")
    p.add_argument(
        "--sdk",
        choices=["mirrorme", "bpx"],
        default="mirrorme",
        help="SDK backend: mirrorme (2.3.0 default, firmware >= 1.2.x) or bpx (1.0.10 legacy fallback, firmware 1.0.14)",
    )
    p.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP, help="BPX robot IP (wired: 10.21.20.1, AP: 10.21.40.1)")
    p.add_argument("--robot-state-port", type=int, default=DEFAULT_ROBOT_STATE_PORT)
    p.add_argument("--joint-state-port", type=int, default=DEFAULT_JOINT_STATE_PORT)
    p.add_argument("--command", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--gravity-source", choices=["rpy", "quat"], default="rpy")
    p.add_argument("--gravity-mode", choices=["gravity", "up"], default="gravity")
    p.add_argument("--enable-control", action="store_true")
    p.add_argument("--confirm-calibration", action="store_true")
    p.add_argument("--max-target-error", type=float, default=1.5)
    p.add_argument("--ramp-s", type=float, default=1.0)
    p.add_argument("--stand-up-s", type=float, default=2.5)
    p.add_argument("--hold-s", type=float, default=1.0)
    p.add_argument("--sit-down-s", type=float, default=2.0)
    p.add_argument("--stand-pose", nargs=12, type=float, default=None, metavar="Q")
    p.add_argument("--official-stand", action="store_true")
    p.add_argument("--stand-kp", type=float, default=50.0)
    p.add_argument("--stand-kd", type=float, default=1.5)
    p.add_argument("--kp", type=float, default=DEFAULT_KP)
    p.add_argument("--kd", type=float, default=DEFAULT_KD)
    p.add_argument("--sit-down-first", action="store_true")
    p.add_argument("--keyboard", action="store_true")
    p.add_argument("--skip-model-check", action="store_true")
    p.add_argument("--skip-sign-check", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--trace-policy", type=Path, metavar="FILE.jsonl")
    p.add_argument("--offline", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DeployConfig(
        policy_dir=args.policy_dir,
        backend=args.backend,
        sdk_backend=args.sdk,
        robot_ip=args.robot_ip,
        robot_state_port=args.robot_state_port,
        joint_state_port=args.joint_state_port,
        command=tuple(args.command),  # type: ignore[arg-type]
        duration=args.duration,
        gravity_source=args.gravity_source,
        gravity_mode=args.gravity_mode,
        enable_control=args.enable_control,
        confirm_calibration=args.confirm_calibration,
        max_target_error=args.max_target_error,
        ramp_s=args.ramp_s,
        stand_up_s=args.stand_up_s,
        hold_s=args.hold_s,
        sit_down_s=args.sit_down_s,
        stand_pose=args.stand_pose,
        official_stand=args.official_stand,
        stand_kp=args.stand_kp,
        stand_kd=args.stand_kd,
        kp=args.kp,
        kd=args.kd,
        sit_down_first=args.sit_down_first,
        keyboard=args.keyboard,
        skip_model_check=args.skip_model_check,
        skip_sign_check=args.skip_sign_check,
        debug=args.debug,
        trace_policy=args.trace_policy,
        offline=args.offline,
    )
    run_deploy(cfg)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, ImportError, OSError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
