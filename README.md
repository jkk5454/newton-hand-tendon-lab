# Newton Hand Tendon Lab

用 NVIDIA Newton 仿真 Shadow Hand 和 Xynova Flex2 的腱驱控制、腕指耦合和抓取。两只手支持 SolverXPBD、SolverVBD、原生空间腱、鲍登补偿、默认手内自碰撞，以及独立的 Hydroelastic 抓取场景。渲染支持 OpenGL 和 OVLibraries 的 OVStage + OVRTX。

- [Shadow Hand](shadow_hand_tendon_newton/README.md)包含开合、圆柱抓取、接触检查与 USD 导出。
- [Xynova Flex2](flex2_tendon_newton/README.md)包含官方手势复现、腱驱迁移、球体抓取、触觉接触皮层与对照录制。
- [Newton Tactile 全掌触觉报告](dexhand-newton-tactile/NEWTON_TACTILE_REPORT.md)汇总 Flex2 的逐点读数、Genesis／TacMap／TacSL 对比、GPU 基准及复现实验。[触觉程序与抓球回放](dexhand-newton-tactile/README.md)
- [腕指耦合实验](wrist_tendon_lab/README.md)包含共享腱路、自碰撞接入、几何扫描和验证脚本。

## 安装与准备模型

验证平台为 Linux x86-64、Python 3.12 和 NVIDIA CUDA GPU。在仓库根目录执行以下命令。安装脚本创建 `.venv`，安装固定提交的开源 Newton，并从 NVIDIA 和 Xynova 的原始发布地址下载模型、校验 SHA-256 和生成 Flex2 的派生 URDF。

```bash
bash scripts/setup.sh
```

有兼容的 Newton 环境时，可以直接复用。此时脚本只准备模型资产。Flex2 的原始发布包合计约 355 MB。

```bash
export NEWTON_PYTHON=/path/to/newton/.venv/bin/python
bash scripts/setup.sh
```

Flex2 的四组[手势参考数据](flex2_tendon_newton/references/README.md)随仓库提供。复现原本的厂商仿真时，可通过 `ISAACSIM_ROOT`、`ISAACLAB_PYTHON` 和 `MUJOCO_PYTHON` 指定相应的运行环境。两个项目的 `provenance.json` 记录资产来源。

## 运行

从仓库根目录运行。`--wrist-sweep` 锁住收线端并周期摆腕，去掉它可执行主动收线。`--seconds 0` 持续运行直到窗口关闭。

```bash
bash shadow_hand_tendon_newton/run.sh --solver xpbd --wrist-routing pinhole \
  --wrist-sweep --viewer --seconds 0

bash flex2_tendon_newton/run.sh --solver vbd --drive native \
  --wrist-sweep --gravity -9.81 --renderer gl --viewer --seconds 0
```

使用已安装的 OVLibraries 时，加 `--renderer ovrtx`。可通过 `OVLIBRARIES_PATH` 指定含 `ovstage/` 和 `ovrtx/` 的目录。验证使用 OVStage `0.4.0.1794520352`、OVRTX `0.7.0.1794596436`。加 `--video 路径.mp4` 录制，运行记录写到各项目的 `outputs/`。
