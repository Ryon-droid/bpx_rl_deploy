"""Unit and mocked-SDK integration tests for bpx_deploy."""

from __future__ import annotations

import enum
import json
import math
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY_ROOT / "src"))

from bpx_deploy.constants import (  # noqa: E402
    DEFAULT_POLICY_DIR,
    DEFAULT_Q_POLICY,
    DEFAULT_Q_SDK,
    JOINT_COUNT,
    POLICY_JOINT_NAMES,
    SDK_JOINT_NAMES,
    URDF_LOWER_POLICY,
    URDF_UPPER_POLICY,
    check_sign_convention,
    gravity_from_quat,
    gravity_from_rpy,
    policy_to_sdk,
    sdk_to_policy,
)
from bpx_deploy.pace_collector import ChirpConfig, collect_chirp_data, generate_chirp_trajectory  # noqa: E402
from bpx_deploy.policy_runtime import PolicyRuntime, build_observation_45, load_policy_metadata  # noqa: E402
from bpx_deploy.runner import DeployConfig, run_deploy  # noqa: E402
from bpx_deploy.sdk_client import import_robot_sdk  # noqa: E402


class MockRobotModel(enum.IntEnum):
    BPX = 1


def _make_mock_sdk(
    init_q_sdk,
    tilt_on_step=None,
    track_mode="perfect",
    recover_ok=True,
    mod_name="mirrorme_robot_sdk",
    version="2.3.0",
    include_recover=True,
):
    events = {"zero_called": 0, "recover_called": 0, "commands": [], "disconnected": 0}

    class BaseReq:
        def __init__(self):
            self.seq = 0
            self.q = list(init_q_sdk)
            self.dq = [0.0] * 12

        def setRobotIp(self, ip): pass
        def setRobotStateUploadPort(self, p): pass
        def setJointStateUploadPort(self, p): pass
        def setTcpLocalPort(self, p): pass
        def setRobotStateUploadRate(self, r): assert 1 <= r <= 200
        def connect(self): return True
        def isConnected(self): return True
        def getRobotModel(self): return MockRobotModel.BPX
        def getCurrentMotionState(self): return 6
        def getMotorTemperature(self): return [25.0] * 12
        def getJointPosition(self): return list(self.q)
        def getJointVelocity(self): return list(self.dq)
        def getJointTorque(self): return [0.0] * 12
        def getImuRpy(self): return [0.0, 0.0, 0.0]
        def getImuQuat(self): return [0.0, 0.0, 0.0, 1.0]
        def getImuOmega(self): return [0.0, 0.0, 0.0]
        def getJointStateTimestamp(self):
            self.seq += 1
            return self.seq * 10
        def getImuTimestamp(self): return self.seq * 10
        def disconnect(self): events["disconnected"] += 1

    class MockJLC(BaseReq):
        def setJointCommand(self, kp, pos, kd, vel, tff):
            events["commands"].append((kp[0], list(pos)))
            if track_mode == "perfect":
                old = list(self.q)
                self.q = list(pos)
                self.dq = [(n - o) / 0.02 for n, o in zip(self.q, old)]
            elif track_mode == "frozen":
                pass
            return True

        def setZeroJointCommand(self):
            events["zero_called"] += 1
            return True

        def getJointPositionHighRate(self): return list(self.q)
        def getJointVelocityHighRate(self): return list(self.dq)
        def getJointTorqueHighRate(self): return [0.0] * 12
        def getImuRpyHighRate(self):
            if tilt_on_step is not None and self.seq >= tilt_on_step:
                return [0.9, 0.0, 0.0]
            return [0.0, 0.0, 0.0]
        def getImuQuatHighRate(self): return [0.0, 0.0, 0.0, 1.0]
        def getImuOmegaHighRate(self): return [0.0, 0.0, 0.0]
        def getJointStateSeqHighRate(self):
            self.seq += 1
            return self.seq

    if include_recover:
        def _get_joint_count(self):
            return 12

        def _recover_joint_control(self, timeout_ms=6000):
            events["recover_called"] += 1
            return recover_ok

        MockJLC.getJointCount = _get_joint_count
        MockJLC.recoverJointControl = _recover_joint_control

    mod = types.ModuleType(mod_name)
    mod.__version__ = version
    mod.RobotModel = MockRobotModel
    mod.RequestRobotState = BaseReq
    mod.JointLevelControl = MockJLC
    return mod, events


class TestConstantsAndIMU(unittest.TestCase):
    def test_joint_permutation_bijection(self):
        self.assertEqual(sdk_to_policy(SDK_JOINT_NAMES), list(POLICY_JOINT_NAMES))
        self.assertEqual(policy_to_sdk(POLICY_JOINT_NAMES), list(SDK_JOINT_NAMES))
        vals = list(range(JOINT_COUNT))
        self.assertEqual(policy_to_sdk(sdk_to_policy(vals)), vals)

    def test_gravity_xyzw_matches_live_bpx_sample(self):
        g_rpy = gravity_from_rpy((-0.0147, -0.0544, 0.0162))
        g_quat = gravity_from_quat((-0.0071, -0.0273, 0.0079, 0.9997))
        for a, b in zip(g_rpy, g_quat):
            self.assertAlmostEqual(a, b, delta=0.002)

        s = math.sqrt(0.5)
        gx, gy, gz = gravity_from_quat((s, 0.0, 0.0, s))
        self.assertAlmostEqual(gx, 0.0, places=6)
        self.assertAlmostEqual(gy, -1.0, places=6)
        self.assertAlmostEqual(gz, 0.0, places=6)

    def test_sign_convention_check(self):
        ok, _ = check_sign_convention(DEFAULT_Q_SDK)
        self.assertTrue(ok)
        bad = list(DEFAULT_Q_SDK)
        bad[2] = 1.5
        ok_bad, msg = check_sign_convention(bad)
        self.assertFalse(ok_bad)
        self.assertIn("Sign convention mismatch", msg)


class TestPolicyRuntime(unittest.TestCase):
    def test_dreamwaq_onnx_load_and_latency(self):
        meta = load_policy_metadata(DEFAULT_POLICY_DIR / "metadata.json")
        self.assertEqual(meta.policy_type, "dreamwaq")
        rt = PolicyRuntime(np, DEFAULT_POLICY_DIR, meta, backend="auto")
        q0 = np.asarray(DEFAULT_Q_POLICY, dtype=np.float32)
        obs = build_observation_45(np, q0, [0, 0, 0], [0, 0, -1], [0, 0, 0], q0, [0] * 12, [0] * 12)
        rt.infer(obs)  # warmup
        t0 = time.perf_counter()
        for _ in range(100):
            act = rt.infer(obs)
            self.assertEqual(act.shape, (12,))
            self.assertTrue(np.isfinite(act).all())
        avg_ms = (time.perf_counter() - t0) * 10.0
        self.assertLess(avg_ms, 20.0)

    def test_flat_and_blind_tcn_metadata_validation(self):
        base = json.loads((DEFAULT_POLICY_DIR / "metadata.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            flat_meta = dict(base)
            flat_meta.update({"policy_type": "flat", "history_length": 1, "history_dim": 45, "input_name": "obs"})
            p = Path(tmp) / "metadata.json"
            p.write_text(json.dumps(flat_meta), encoding="utf-8")
            self.assertEqual(load_policy_metadata(p).policy_type, "flat")

            tcn_meta = dict(base)
            tcn_meta.update({"policy_type": "blind_tcn", "history_length": 20, "history_obs_dim": 42, "history_dim": 840, "input_name": "obs"})
            p.write_text(json.dumps(tcn_meta), encoding="utf-8")
            self.assertEqual(load_policy_metadata(p).policy_type, "blind_tcn")


class TestRunnerIntegration(unittest.TestCase):
    def _cfg(self, **kwargs):
        return DeployConfig(policy_dir=DEFAULT_POLICY_DIR, **kwargs)

    def test_readonly_mode(self):
        mod, ev = _make_mock_sdk(DEFAULT_Q_SDK)
        with patch.dict(sys.modules, {"mirrorme_robot_sdk": mod}):
            run_deploy(self._cfg(duration=0.08, enable_control=False))
        self.assertEqual(len(ev["commands"]), 0)
        self.assertEqual(ev["recover_called"], 0)
        self.assertEqual(ev["disconnected"], 1)

    def test_active_stand_ramp_keepalive_and_soft_sit(self):
        lying = [0.0, 1.1, -2.2] * 4
        mod, ev = _make_mock_sdk(lying)
        with patch.dict(sys.modules, {"mirrorme_robot_sdk": mod}):
            run_deploy(
                self._cfg(
                    duration=0.12,
                    stand_up_s=0.1,
                    hold_s=0.05,
                    ramp_s=0.08,
                    sit_down_s=0.1,
                    enable_control=True,
                    confirm_calibration=True,
                )
            )
        self.assertEqual(ev["recover_called"], 1)
        self.assertEqual(ev["zero_called"], 1)
        self.assertEqual(ev["disconnected"], 1)
        # Verify soft sit-down returned close to initial lying pose
        last_cmd = ev["commands"][-1][1]
        self.assertLess(max(abs(a - b) for a, b in zip(last_cmd, lying)), 0.05)

    def test_legacy_bpx_backend_opt_in(self):
        lying = [0.0, 1.1, -2.2] * 4
        mod, ev = _make_mock_sdk(
            lying,
            mod_name="bpx_sdk",
            version="1.0.10",
            include_recover=False,
        )
        with patch.dict(sys.modules, {"bpx_sdk": mod}):
            run_deploy(
                self._cfg(
                    sdk_backend="bpx",
                    duration=0.12,
                    stand_up_s=0.1,
                    hold_s=0.05,
                    ramp_s=0.08,
                    sit_down_s=0.1,
                    enable_control=True,
                    confirm_calibration=True,
                )
            )
        self.assertEqual(ev["recover_called"], 0)
        self.assertEqual(ev["zero_called"], 1)
        self.assertEqual(ev["disconnected"], 1)

    def test_recover_joint_control_failure_aborts_cleanly(self):
        mod, ev = _make_mock_sdk(DEFAULT_Q_SDK, recover_ok=False)
        with patch.dict(sys.modules, {"mirrorme_robot_sdk": mod}):
            with self.assertRaisesRegex(RuntimeError, "recoverJointControl"):
                run_deploy(
                    self._cfg(
                        duration=0.1,
                        enable_control=True,
                        confirm_calibration=True,
                    )
                )
        self.assertEqual(ev["recover_called"], 1)
        self.assertEqual(len(ev["commands"]), 0)
        self.assertEqual(ev["disconnected"], 1)

    def test_real_sdks_imported(self):
        mm_mod, mm_name = import_robot_sdk()
        self.assertEqual(mm_name, "mirrorme_robot_sdk")
        self.assertEqual(getattr(mm_mod, "__version__", None), "2.3.0")
        self.assertTrue(hasattr(mm_mod.JointLevelControl, "recoverJointControl"))
        bpx_mod, bpx_name = import_robot_sdk("bpx")
        self.assertEqual(bpx_name, "bpx_sdk")
        self.assertEqual(getattr(bpx_mod, "__version__", None), "1.0.10")

    def test_sign_mismatch_rejected(self):
        bad = [0.0, 0.8, 1.5] * 4
        mod, ev = _make_mock_sdk(bad)
        with patch.dict(sys.modules, {"mirrorme_robot_sdk": mod}):
            with self.assertRaisesRegex(RuntimeError, "Sign convention mismatch"):
                run_deploy(self._cfg(duration=0.1, enable_control=True, confirm_calibration=True))
        self.assertEqual(len(ev["commands"]), 0)

    def test_tilt_estop_skips_sit_down(self):
        mod, ev = _make_mock_sdk(DEFAULT_Q_SDK, tilt_on_step=2)
        with patch.dict(sys.modules, {"mirrorme_robot_sdk": mod}):
            with self.assertRaisesRegex(RuntimeError, "tilt exceeds limit"):
                run_deploy(
                    self._cfg(
                        duration=0.5,
                        stand_up_s=0.0,
                        hold_s=0.0,
                        sit_down_s=0.5,
                        enable_control=True,
                        confirm_calibration=True,
                    )
                )
        self.assertEqual(ev["zero_called"], 1)
        self.assertEqual(ev["disconnected"], 1)
        # 1 init + 1 step + ~4 keepalives at 200 Hz (far fewer than the 50 cmds of 0.5s sit-down)
        self.assertLessEqual(len(ev["commands"]), 10)

    def test_tracking_error_guard_triggers_after_consecutive_frames(self):
        far_pose = [0.0, 2.0, -2.5] * 4
        mod, ev = _make_mock_sdk(far_pose, track_mode="frozen")
        with patch.dict(sys.modules, {"mirrorme_robot_sdk": mod}):
            with self.assertRaisesRegex(RuntimeError, "Policy target differs too much"):
                run_deploy(
                    self._cfg(
                        duration=1.0,
                        stand_up_s=0.0,
                        hold_s=0.0,
                        ramp_s=0.0,
                        sit_down_s=0.0,
                        max_target_error=0.2,
                        track_err_frames=3,
                        enable_control=True,
                        confirm_calibration=True,
                    )
                )
        self.assertEqual(ev["zero_called"], 1)


class TestPaceCollector(unittest.TestCase):
    def test_chirp_limits_and_mock_collection(self):
        cfg = ChirpConfig(duration_s=2.0, sample_rate_hz=100.0, safety_limit_margin_rad=0.15)
        traj = generate_chirp_trajectory(cfg)
        for row in traj["q_cmd_sim"]:
            for j, val in enumerate(row):
                self.assertGreaterEqual(val, URDF_LOWER_POLICY[j] + 0.15 - 1e-6)
                self.assertLessEqual(val, URDF_UPPER_POLICY[j] - 0.15 + 1e-6)
        ds = collect_chirp_data(cfg, mock=True)
        self.assertEqual(len(ds["q_meas_sim"]), 201)


if __name__ == "__main__":
    unittest.main()
