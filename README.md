# BPX Deploy（真机部署与 PACE 扫频采集端）

轻量级 **MirrorMe BPX (TW-12)** 实机部署与数据采集工程，**不依赖 Isaac Lab / GPU**，仅依赖 `mirrorme_robot_sdk`（默认，`2.3.0` 适配固件 `1.2.1+`）或 `bpx_sdk`（`--sdk bpx`，`1.0.10` 兼容旧固件 `1.0.14`）、`numpy`、`pyyaml` 和 `onnxruntime`（或 `torch`）。

通过统一的模型包目录（`*.onnx` / `*.pt` + `metadata.json`）与训练端 `../bpx_train/` 解耦对接，同时支持三种策略协议：
- `dreamwaq`（45D × 5 帧 = 225D，内置统计归一化）
- `flat`（45D 单帧 MLP）
- `blind_tcn`（45D 当前观测 + 42×N 历史观测流）

## 目录结构

```text
bpx_deploy/
├── configs/bpx_hardware.yaml         # BPX 硬件规格与端口配置
├── policies/dreamwaq_rough/          # 可直接部署的模型包 (.onnx / .pt / metadata.json)
├── logs/archive_20261217/            # 2026-12-17 实机日志与仿真对照记录
├── src/bpx_deploy/
│   ├── constants.py                  # 双关节序映射、URDF 限位、IMU xyzw 四元数投影重力
│   ├── sdk_client.py                 # mirrorme_robot_sdk / bpx_sdk 封装（只读 / 高频关节控制 / recoverJointControl）
│   ├── policy_runtime.py             # 统一策略加载与历史缓冲（dreamwaq / flat / blind_tcn）
│   ├── teleop.py                     # 非阻塞终端键盘控制
│   ├── runner.py                     # 50Hz 推理 + 200Hz 指令保活 + 40 帧偏差保护 + 软起软降
│   └── pace_collector.py             # 安全对数 Chirp 生成与 PACE 实机悬空采集
├── scripts/
│   ├── deploy.py                     # 统一部署入口 CLI
│   ├── collect_pace_chirp.py         # 实机 PACE Chirp 采集 CLI
│   └── run_{preflight,readonly,stand_test,walk_keyboard}.sh
└── tests/test_deploy.py
```

## 常用命令

```bash
cd /home/lsx/robotdog2.0/bpx_deploy

# 1. 上机前自检（依赖检查 + 离线推理 + 100步时延压测 + ping）
./scripts/run_preflight.sh

# 2. 只读联调（不下发电机指令）
./scripts/run_readonly.sh 10.21.20.1 30

# 3. 零速原地站立测试（需确保软急停/Passive 后已进入可接管态，备好保护绳）
./scripts/run_stand_test.sh 10.21.20.1 15

# 4. 键盘遥控行走测试（w/s/a/d/q/e, 空格归零, x 软趴下退出）
./scripts/run_walk_keyboard.sh 10.21.20.1 60

# 5. 切换加载 bpx_train 新导出的模型包(此为说明启动还是第四条)
/home/lsx/robotdog2.0/.venv_bpx_deploy/bin/python scripts/deploy.py \
  --policy-dir /path/to/exported_policy --robot-ip 10.21.20.1 \
  --enable-control --confirm-calibration --keyboard

# 6. 实机悬空采集 PACE 辨识数据（导出 .npz / .pt 给 bpx_train 拟合）
/home/lsx/robotdog2.0/.venv_bpx_deploy/bin/python scripts/collect_pace_chirp.py \
  --robot-ip 10.21.20.1 --output logs/pace/real_chirp.npz
```
