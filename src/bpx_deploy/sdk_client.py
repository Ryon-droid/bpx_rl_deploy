"""Verified mirrorme_robot_sdk (with legacy bpx_sdk fallback) wrapper for telemetry, joint control, and motion."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from .constants import (
    DEFAULT_JOINT_STATE_PORT,
    DEFAULT_ROBOT_IP,
    DEFAULT_ROBOT_STATE_PORT,
    DEFAULT_STATE_UPLOAD_RATE_HZ,
    JOINT_COUNT,
    URDF_LOWER_SDK,
    URDF_UPPER_SDK,
)


def import_robot_sdk(backend: str = "mirrorme") -> Tuple[Any, str]:
    """Import requested SDK backend.

    - ``"mirrorme"`` (default): uses ``mirrorme_robot_sdk`` (2.3.0, for firmware >= 1.2.x
      supporting identity query and ``recoverJointControl``), falling back to ``bpx_sdk``
      only if ``mirrorme_robot_sdk`` is not installed.
    - ``"bpx"``: explicitly imports legacy ``bpx_sdk`` (1.0.10, for older firmware 1.0.14).
    """
    if backend == "bpx":
        import bpx_sdk as sdk

        return sdk, "bpx_sdk"
    if backend == "mirrorme":
        try:
            import mirrorme_robot_sdk as sdk

            return sdk, "mirrorme_robot_sdk"
        except ImportError:
            import bpx_sdk as sdk

            return sdk, "bpx_sdk"
    raise ValueError(f"Unsupported sdk backend: {backend!r} (expected 'mirrorme' or 'bpx')")


@dataclass
class RawTelemetry:
    """Raw snapshot in SDK per-leg joint order."""

    stamp: Optional[int]
    q_sdk: Optional[List[float]]
    dq_sdk: Optional[List[float]]
    tau_sdk: Optional[List[float]]
    rpy: Optional[List[float]]
    quat_xyzw: Optional[List[float]]
    omega: Optional[List[float]]


class BpxSdkClient:
    """Thin, hardware-verified wrapper around mirrorme_robot_sdk / bpx_sdk RequestRobotState & JointLevelControl."""

    def __init__(
        self,
        robot_ip: str = DEFAULT_ROBOT_IP,
        robot_state_port: int = DEFAULT_ROBOT_STATE_PORT,
        joint_state_port: int = DEFAULT_JOINT_STATE_PORT,
        state_rate_hz: int = DEFAULT_STATE_UPLOAD_RATE_HZ,
        enable_control: bool = False,
        skip_model_check: bool = False,
        sdk_backend: str = "mirrorme",
    ):
        self.robot_ip = robot_ip
        self.robot_state_port = int(robot_state_port)
        self.joint_state_port = int(joint_state_port)
        self.state_rate_hz = int(state_rate_hz)
        self.enable_control = bool(enable_control)
        self.skip_model_check = bool(skip_model_check)
        self.sdk_backend = str(sdk_backend)

        self._sdk = None
        self._robot = None
        self.sdk_name: str = ""
        self.sdk_version: str = ""
        self.activated = False

    def connect(self, timeout_s: float = 10.0, stopped_flag: Optional[List[bool]] = None) -> None:
        sdk, sdk_name = import_robot_sdk(self.sdk_backend)

        self._sdk = sdk
        self.sdk_name = sdk_name
        self.sdk_version = str(getattr(sdk, "__version__", "unknown"))
        robot = sdk.JointLevelControl() if self.enable_control else sdk.RequestRobotState()
        robot.setRobotIp(self.robot_ip)
        robot.setRobotStateUploadPort(self.robot_state_port)
        if self.enable_control:
            robot.setJointStateUploadPort(self.joint_state_port)
        robot.setTcpLocalPort(0)
        robot.setRobotStateUploadRate(self.state_rate_hz)

        if not robot.connect():
            raise RuntimeError(f"{self.sdk_name} connect() failed for {self.robot_ip}")

        self._robot = robot
        deadline = time.monotonic() + timeout_s
        while not robot.isConnected():
            if (stopped_flag is not None and stopped_flag[0]) or time.monotonic() > deadline:
                self.disconnect()
                raise RuntimeError(f"Timed out waiting for {self.sdk_name} TCP connection")
            time.sleep(0.005)

        if not self.skip_model_check:
            model = robot.getRobotModel()
            if model is not None and model != sdk.RobotModel.BPX:
                self.disconnect()
                raise RuntimeError(f"Unexpected RobotModel={model!r} (expected BPX)")

        if self.enable_control:
            if hasattr(robot, "recoverJointControl") and not robot.recoverJointControl(6000):
                self.disconnect()
                raise RuntimeError(
                    "recoverJointControl() failed: could not establish Developing zero baseline "
                    "(unplug charger if connected, wait for Idle, and retry)"
                )
            if hasattr(robot, "getJointCount"):
                jc = int(robot.getJointCount())
                if jc not in (0, JOINT_COUNT):
                    self.disconnect()
                    raise RuntimeError(f"Unexpected joint count {jc} (expected {JOINT_COUNT} for BPX)")

        extras = []
        if hasattr(robot, "getRobotVersion"):
            fw = robot.getRobotVersion()
            if fw is not None and len(fw) >= 3:
                extras.append(f"fw={fw[0]}.{fw[1]}.{fw[2]}")
        if hasattr(robot, "getRobotSerialNumber"):
            sn = robot.getRobotSerialNumber()
            if sn:
                extras.append(f"sn={sn}")
        suffix = f" ({' '.join(extras)})" if extras else ""
        print(f"[Deploy] Connected via {self.sdk_name} {self.sdk_version}{suffix}", flush=True)

    def recover_joint_control(self, timeout_ms: int = 6000) -> bool:
        """Re-establish Developing zero baseline after UDP timeout or reconnect (SDK >= 2.2.1)."""
        if self._robot is None or not hasattr(self._robot, "recoverJointControl"):
            return True
        return bool(self._robot.recoverJointControl(timeout_ms))

    def is_connected(self) -> bool:
        return self._robot is not None and bool(self._robot.isConnected())

    def get_motion_state(self) -> Optional[int]:
        if self._robot is None:
            return None
        return self._robot.getCurrentMotionState()

    def get_motor_temperatures(self) -> Optional[List[float]]:
        if self._robot is None:
            return None
        return self._robot.getMotorTemperature()

    def wait_initial_high_rate_pos(
        self,
        timeout_s: float = 5.0,
        stopped_flag: Optional[List[bool]] = None,
    ) -> List[float]:
        assert self._robot is not None
        deadline = time.monotonic() + timeout_s
        while True:
            raw_q = self._robot.getJointPositionHighRate()
            if raw_q is not None:
                return [float(x) for x in raw_q]
            if (stopped_flag is not None and stopped_flag[0]) or time.monotonic() > deadline:
                raise RuntimeError("Timed out waiting for high-rate joint feedback")
            time.sleep(0.002)

    def read_telemetry(self) -> RawTelemetry:
        assert self._robot is not None
        if self.enable_control:
            return RawTelemetry(
                stamp=self._robot.getJointStateSeqHighRate(),
                q_sdk=self._robot.getJointPositionHighRate(),
                dq_sdk=self._robot.getJointVelocityHighRate(),
                tau_sdk=self._robot.getJointTorqueHighRate(),
                rpy=self._robot.getImuRpyHighRate(),
                quat_xyzw=self._robot.getImuQuatHighRate(),
                omega=self._robot.getImuOmegaHighRate(),
            )
        return RawTelemetry(
            stamp=self._robot.getJointStateTimestamp() or self._robot.getImuTimestamp(),
            q_sdk=self._robot.getJointPosition(),
            dq_sdk=self._robot.getJointVelocity(),
            tau_sdk=self._robot.getJointTorque(),
            rpy=self._robot.getImuRpy(),
            quat_xyzw=self._robot.getImuQuat(),
            omega=self._robot.getImuOmega(),
        )

    def send_joint_command(
        self,
        kp: Sequence[float],
        pos_sdk: Sequence[float],
        kd: Sequence[float],
        vel_sdk: Optional[Sequence[float]] = None,
        tff_sdk: Optional[Sequence[float]] = None,
    ) -> bool:
        assert self._robot is not None
        zero = [0.0] * JOINT_COUNT
        ok = bool(
            self._robot.setJointCommand(
                list(kp),
                list(pos_sdk),
                list(kd),
                list(vel_sdk) if vel_sdk is not None else zero,
                list(tff_sdk) if tff_sdk is not None else zero,
            )
        )
        if ok:
            self.activated = True
        return ok

    def send_zero_command(self) -> bool:
        if self._robot is None or not self.enable_control:
            return True
        return bool(self._robot.setZeroJointCommand())

    def interpolate_pose(
        self,
        start_sdk: Sequence[float],
        target_sdk: Sequence[float],
        duration_s: float,
        kp: float,
        kd: float,
        stopped_flag: List[bool],
        rate_hz: float = 100.0,
    ) -> None:
        """Smoothstep interpolation in SDK joint order with URDF safety clamping."""
        if duration_s <= 0.0:
            return
        dt = 1.0 / rate_hz
        steps = max(1, int(round(duration_s * rate_hz)))
        kp_vec = [float(kp)] * JOINT_COUNT
        kd_vec = [float(kd)] * JOINT_COUNT
        zero_vec = [0.0] * JOINT_COUNT
        t0 = time.monotonic()
        for step in range(steps):
            if stopped_flag[0]:
                break
            alpha = min(1.0, (step + 1) / float(steps))
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            cmd_sdk = [
                max(
                    URDF_LOWER_SDK[j],
                    min(URDF_UPPER_SDK[j], float(start_sdk[j]) + alpha * (float(target_sdk[j]) - float(start_sdk[j]))),
                )
                for j in range(JOINT_COUNT)
            ]
            if not self.send_joint_command(kp_vec, cmd_sdk, kd_vec, zero_vec, zero_vec):
                raise RuntimeError("Failed to send interpolation joint command")
            sleep_t = t0 + (step + 1) * dt - time.monotonic()
            if sleep_t > 0:
                time.sleep(sleep_t)

    def disconnect(self, zero_if_activated: bool = True) -> None:
        if self._robot is None:
            return
        try:
            if zero_if_activated and self.activated and self.is_connected():
                if not self.send_zero_command():
                    print("WARNING: setZeroJointCommand() was rejected", flush=True)
        finally:
            self._robot.disconnect()
            self._robot = None
            self.activated = False

    @staticmethod
    def run_official_stand(
        robot_ip: str = DEFAULT_ROBOT_IP,
        robot_state_port: int = DEFAULT_ROBOT_STATE_PORT,
        timeout_s: float = 20.0,
        sdk_backend: str = "mirrorme",
    ) -> List[float]:
        """Call MotionLevelControl.setStandUp(), wait for motion state 6, return SDK joints."""
        sdk, sdk_name = import_robot_sdk(sdk_backend)

        motion = sdk.MotionLevelControl()
        motion.setRobotIp(robot_ip)
        motion.setRobotStateUploadPort(robot_state_port)
        motion.setTcpLocalPort(0)
        motion.setRobotStateUploadRate(DEFAULT_STATE_UPLOAD_RATE_HZ)
        if not motion.connect():
            raise RuntimeError(f"{sdk_name} connect() failed for {robot_ip}")
        try:
            deadline = time.monotonic() + 10.0
            while not motion.isConnected():
                if time.monotonic() > deadline:
                    raise RuntimeError("Timed out waiting for motion control TCP connection")
                time.sleep(0.005)
            if not motion.setStandUp():
                raise RuntimeError(f"setStandUp() rejected by {sdk_name}")
            print("[OfficialStand] setStandUp() sent, waiting for standing motion state...", flush=True)
            deadline = time.monotonic() + timeout_s
            while motion.getCurrentMotionState() != 6:
                if time.monotonic() > deadline:
                    raise RuntimeError("Timed out waiting for standing state (motion_state != 6)")
                time.sleep(0.05)
            time.sleep(1.0)
            q_raw = motion.getJointPosition()
            if q_raw is None:
                raise RuntimeError("No joint state received during official stand")
            return [float(x) for x in q_raw]
        finally:
            motion.disconnect()

    @staticmethod
    def run_sit_down_first(
        robot_ip: str = DEFAULT_ROBOT_IP,
        robot_state_port: int = DEFAULT_ROBOT_STATE_PORT,
        timeout_s: float = 12.0,
        sdk_backend: str = "mirrorme",
    ) -> None:
        """Attempt MotionLevelControl.setSitDown() before joint-level takeover."""
        sdk, _sdk_name = import_robot_sdk(sdk_backend)

        motion = sdk.MotionLevelControl()
        motion.setRobotIp(robot_ip)
        motion.setRobotStateUploadPort(robot_state_port)
        motion.setTcpLocalPort(0)
        motion.setRobotStateUploadRate(DEFAULT_STATE_UPLOAD_RATE_HZ)
        if not motion.connect():
            print("[Deploy] WARNING: motion-level pre-phase connect failed; assuming developing mode", flush=True)
            return
        try:
            deadline = time.monotonic() + 5.0
            while not motion.isConnected() and time.monotonic() < deadline:
                time.sleep(0.02)
            if motion.isConnected():
                state = motion.getCurrentMotionState()
                print(f"[Deploy] Pre-phase motion state={state}", flush=True)
                if state != 0:
                    print("[Deploy] setSitDown() ->", motion.setSitDown(), flush=True)
                    deadline = time.monotonic() + timeout_s
                    while motion.getCurrentMotionState() != 0 and time.monotonic() < deadline:
                        time.sleep(0.2)
                print(f"[Deploy] Pre-phase done state={motion.getCurrentMotionState()}", flush=True)
            else:
                print("[Deploy] WARNING: motion-level pre-phase not reachable; assuming developing mode", flush=True)
        finally:
            motion.disconnect()
        time.sleep(0.5)
