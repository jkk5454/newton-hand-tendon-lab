# Newton Hand Tendon Lab (`feature/newton-tactile`)

本仓库用 NVIDIA Newton 模拟 Shadow Hand 和 Xynova Flex2 的腱驱控制、腕指耦合和抓取。触觉实验覆盖 Flex2 右手的 15 个模块、312 个触点，包含掌面 112 点、拇指 45 点、食指至无名指各 40 点、小指 35 点。

## Newton 1.9 等压面法 · Flex2 全手实验

[实验报告](dexhand-newton-tactile/newton-1.9/README.md) · [实验方案与复现命令](dexhand-newton-tactile/newton-1.9/EXPERIMENT.md) · [交互报告 HTML](dexhand-newton-tactile/newton-1.9/report.html) · [分模块结果](dexhand-newton-tactile/newton-1.9/results/validation.json)

Newton 1.9.0rc1 的 `SensorTactile` 沿触点内法线搜索指垫与物体压力相等的位置，输出法向形变和求解状态。重建连杆 CAD 法线和皮层边缘后，**15 个模块整组初始化成功，312 个触点全部通过逐点压入与释放测试**。两条固定姿态回放共 65,520 条读数，其中 231 条在皮层内未解出等压面，已单独标记为 `GEOMETRIC_MISS`。

掌面贴球第 1.00 秒，PT1 全部 112 个触点中，7 点解出正形变，3 点达到接通条件。下载仓库后用浏览器打开交互报告，可查看同一帧的四种触觉读数和逐点差异。

按实验方案准备独立的 Python 3.12 和 CUDA 环境后，从仓库根目录运行以下命令。

```bash
PY19=flex2_tendon_newton/.runtime/newton-1.9/bin/python
"$PY19" flex2_tendon_newton/verify_full_hand_tactile.py --output flex2_tendon_newton/outputs/tactile-1.9
"$PY19" flex2_tendon_newton/demo.py --scene grasp --tactile-1-9 --seconds 3.5 --tag full_hand_1_9_grasp
```

## Newton 1.8 几何触觉与跨引擎对照

- **两套 Warp 触觉读数**：
  - **无虚拟半径、仅计正面穿入（`SurfaceTaxels`）**：支持解析球面与封闭三角网格，输出触点世界坐标、表面间隙、朝向筛选后的压入深度、带滞回（0.20 / 0.10 mm）的接触开关，以及含法向弹簧阻尼与库仑限幅的局部三轴力估计。
  - **有限半径探针（`SphereDepthProbes`）**：按模块最近邻点距中位数的一半设定探针半径（1.31–2.02 mm），在 Warp 中检测球与 1.5 mm 闭合皮肤网格相交并输出深度与接触开关，与 Tactile Genesis 的几何定义对齐。
- **跨仿真器配对回放与 GPU 基准**：在同一组 Flex2 动力学抓球轨迹（指部抓球、掌面贴球各 105 帧 / 3.5 s）上对比 Newton、Sharpa TacMap（CPD）、Isaac Lab TacSL（SDF 力场）与 Genesis 1.4.1（发行版及 Tactile Genesis 论文源码快照），统计接触 IoU、深度/力场差异以及 1–16,384 手并行的延迟、吞吐和显存增量，并附带对 Tactile Genesis 原文 3×/20× 倍率来源的逐项核对。
- **离线 3D 交互回放、OVRTX 渲染与实验报告**：仓库内已附带预生成的结果数据、图表、H.264 视频、离线 [HTML 完整报告](dexhand-newton-tactile/NEWTON_TACTILE_REPORT.html) 以及免环境即可在浏览器或 VS Code 打开的 3D 交互回放。

### 关键实验结果速览

- **有限半径探针对齐验证**：指部与掌面两段轨迹共 65,520 个触点-帧中，Newton 有限半径探针与 Genesis 1.4.1 的接触开关 **100% 一致（IoU = 1.000）**，掌面峰值覆盖 64 点 / 649.2 mm²，指部峰值覆盖 39 点 / 419.6 mm²，最大逐点深度差 ≤ 0.000034 mm。
- **GPU 吞吐与延迟（RTX PRO 4500 Blackwell，每手 312 触点）**：

| 传感器路径 | 单手同步延迟 (ms) | 1024 手吞吐 (手次/s) | 4096 手吞吐 (手次/s) | 4096 手显存增量 (MiB) |
|---|---:|---:|---:|---:|
| Newton 解析球（深度、开关、三轴力） | 0.038 | 32,547,052 | 31,116,752 | 96 |
| Sharpa TacMap 三角球（CPD 深度） | 1.095 | 712,498 | 2,843,771 | 34 |
| Isaac Lab TacSL 解析球（深度、三轴力） | 7.529 | 135,739 | 534,574 | 114 |
| Newton 三角球对照（深度、开关、三轴力） | 1.109 | 91,407 | 98,079 | 96 |

- **大批量扩展（4,096–16,384 手，同步延迟 ms/批）**：
  - **有限半径检测 + 读出（掌面回放，Genesis `max_contacts=64`）**：4,096 / 8,192 / 16,384 手下 Newton 为 `0.279 / 0.526 / 0.986 ms`，Genesis 为 `4.807 / 5.140 / 6.927 ms`（16,384 手下 Newton 约快 7×，5,111,808 个读数开关零分歧、最大深度差 0.000034 mm）。
  - **指部多方法复测（4,096 / 8,192 / 16,384 手）**：Newton 解析球 `0.171 / 0.300 / 0.557 ms`，Newton 三角球 `41.834 / 82.706 / 164.681 ms`，TacMap 三角球 `1.467 / 2.380 / 4.302 ms`，TacSL 解析球 `7.733 / 7.750 / 8.301 ms`。

> 详细分析、论文 3×/20× 倍率拆解与数据索引见 [Newton Tactile 完整报告（Markdown）](dexhand-newton-tactile/NEWTON_TACTILE_REPORT.md) · [离线报告（HTML）](dexhand-newton-tactile/NEWTON_TACTILE_REPORT.html) · [触觉沙盒技术文档](dexhand-newton-tactile/README.md)。

---

## 目录结构

```text
.
├── dexhand-newton-tactile/          # [feature/newton-tactile 新增] Flex2 全掌触觉仿真与对比套件
│   ├── newton-1.9/                  # SensorTactile 实验报告、方案、独立依赖与验证数据
│   ├── tactile.py                   # 无虚拟半径、仅计正面穿入的 SurfaceTaxels（Warp 核、球面/网格查询、局部三轴力）
│   ├── sphere_probes.py             # 有限半径探针 SphereDepthProbes（对齐 Tactile Genesis 定义）
│   ├── run.py                       # 统一 CLI 入口：explore / scan / grasp 录制与校验
│   ├── explore.py                   # 桌面端滑块交互压头沙盒
│   ├── test_tactile.py              # 符号、滞回、库仑限幅、坐标变换与角速度单元测试
│   ├── compare_methods.py           # Newton / TacMap / TacSL 同轨迹配对对比
│   ├── compare_genesis.py           # Genesis 1.4.1 原生传感器同轨迹对比与计时（支持配置 max_contacts）
│   ├── summarize_genesis.py         # Genesis 对照指标汇总与出图
│   ├── compare_sphere_probes.py     # 有限半径探针 Newton vs Genesis 配对与计时
│   ├── plot_sphere_probes.py        # 皮肤覆盖面积计算与有限半径对比图绘制
│   ├── benchmark_methods.py         # 1–4096 手 GPU 延迟、吞吐与显存基准
│   ├── plot_benchmark.py            # 性能曲线、读数对比与同帧力场图绘制
│   ├── export_replay.py             # 导出离线 3D HTML / VS Code 交互回放、GIF 与 MP4
│   ├── render_ovrtx.py              # OVRTX 渲染 + 同步触觉图视频合成
│   ├── NEWTON_TACTILE_REPORT.md     # 全掌触觉仿真、16k 扩展实验与跨引擎对比完整报告
│   ├── NEWTON_TACTILE_REPORT.html   # 上述完整报告的离线 HTML 浏览版
│   ├── README.md                    # 触觉模块详细设计、数据格式与复现命令
│   └── outputs/                     # 预生成的交互回放、OVRTX 视频、图表与对比数据
├── flex2_tendon_newton/             # Xynova Flex2 腱驱控制、手势复现与 Hydroelastic 抓取
├── shadow_hand_tendon_newton/       # Shadow Hand 开合、圆柱抓取与 USD 导出
├── wrist_tendon_lab/                # 腕指共享腱路、自碰撞接入与几何扫描
├── scripts/                         # 环境初始化（setup.sh）与解释器配置
└── requirements.txt                 # 固定版本的 Newton / Warp / 科学计算依赖
```

### 各子项目文档

- [Newton Tactile 全掌触觉报告（Markdown）](dexhand-newton-tactile/NEWTON_TACTILE_REPORT.md) · [离线 HTML 报告](dexhand-newton-tactile/NEWTON_TACTILE_REPORT.html) · [触觉程序与复现详情](dexhand-newton-tactile/README.md)
- [Xynova Flex2 腱驱仿真](flex2_tendon_newton/README.md)
- [Shadow Hand 腱驱仿真](shadow_hand_tendon_newton/README.md)
- [腕指耦合实验](wrist_tendon_lab/README.md)

---

## 安装与准备模型

以下安装脚本使用根目录固定的 Newton 1.8 环境。等压面实验使用 [Newton 1.9 独立安装步骤](dexhand-newton-tactile/newton-1.9/EXPERIMENT.md)。

验证平台为 Linux x86-64、Python 3.12 和 NVIDIA CUDA GPU。在仓库根目录执行安装脚本，创建 `.venv`、安装固定依赖，并自动下载校验 Shadow Hand 与 Flex2 资产（Flex2 原始发布包约 355 MB，含 312 点触觉布局与派生无 mimic URDF）：

```bash
bash scripts/setup.sh
```

若已有兼容的 Newton / Warp Python 3.12 环境，可直接指定 `NEWTON_PYTHON` 复用，仅执行资产准备：

```bash
export NEWTON_PYTHON=/path/to/your/.venv/bin/python
bash scripts/setup.sh
```

若仅需为触觉模块单独准备 Flex2 资产：

```bash
"${NEWTON_PYTHON:-.venv/bin/python}" flex2_tendon_newton/prepare_assets.py
```

---

## Newton 1.8 触觉沙盒使用指南

以下命令默认在 `dexhand-newton-tactile/` 目录下执行，先设定 Python 解释器变量：

```bash
cd dexhand-newton-tactile
PY="${NEWTON_PYTHON:-../.venv/bin/python}"
```

### 1. 单元测试与压头扫描验证

```bash
# 运行符号、滞回、库仑限幅、世界系变换与相对角速度回归测试
"$PY" -m unittest test_tactile

# 球形压头测试各模块中心（15 点，默认 CPU）
"$PY" run.py scan

# 球形压头逐点扫描全部 312 个触点（按压 1.5 mm -> 滑移 2 mm -> 释放）
"$PY" run.py scan --all-taxels

# 封闭箱形网格压头逐模块扫描（CUDA）
"$PY" run.py scan --probe box --device cuda:0 --out outputs/mesh
```

### 2. 桌面交互压头试触

需要图形显示环境；四个滑块分别控制选点、压入深度及沿 U/V 切向滑动（去掉 `--module PT1` 可切换整只手 312 点）：

```bash
DISPLAY=:0 MPLBACKEND=TkAgg "$PY" run.py explore --module PT1 --probe box
```

### 3. 动力学抓球与触觉录制（需 CUDA GPU）

默认使用 23-DoF Bowden 腱驱 + VBD 求解器、40 mm 半径固定球、30 Hz（105 帧 / 3.5 s），输出同名的 `.npz`、`.json` 汇总与 `.png` 概览图：

```bash
# 指部抓球（默认球位）
"$PY" run.py grasp --out outputs/grasp_fingers

# 掌面贴球（自定义世界坐标球心，单位：米）
"$PY" run.py grasp --center 0.0463 0.017 0.290 --out outputs/grasp_palm

# 同时记录刚体位姿/速度（供跨仿真器回放）及有限半径探针读数（probe_depth_m / probe_contact）
"$PY" run.py grasp --record-motion --finite-probes --center 0.0463 0.017 0.290 --out outputs/grasp_palm_full
```

`run.py` 常用参数：
- `--frames N`：录制帧数（30 Hz，默认 `105`）。
- `--center X Y Z`：固定球心世界坐标（米）。
- `--record-motion`：额外保存 `body_pose_xyzw`、`body_twist_com`，供跨方法回放与基准测试使用。
- `--finite-probes`：在同一运行中额外记录有限半径探针的 `probe_depth_m` 和 `probe_contact`。
- `--hand-root PATH`：指定自定义的 Flex2 资产工程目录（默认 `../flex2_tendon_newton`）。

### 4. 查看与重新导出可视化（离线 3D 回放 / OVRTX 视频）

仓库中已直接提供预生成结果，可直接打开查看：
- 离线完整实验报告（含图表与 16,384 手扩展结果）：[`NEWTON_TACTILE_REPORT.html`](dexhand-newton-tactile/NEWTON_TACTILE_REPORT.html)
- 浏览器 3D 交互回放（支持切换指部/掌面、查看深度/力场、拖动球体试触）：[`outputs/flex2-grasp.html`](dexhand-newton-tactile/outputs/flex2-grasp.html)
- VS Code HTML Preview 专用入口：[`outputs/flex2-grasp.vscode.html`](dexhand-newton-tactile/outputs/flex2-grasp.vscode.html)
- 动画与渲染视频：[`outputs/flex2-grasp.mp4`](dexhand-newton-tactile/outputs/flex2-grasp.mp4) · [`outputs/ovrtx/flex2-tactile.mp4`](dexhand-newton-tactile/outputs/ovrtx/flex2-tactile.mp4) · [`outputs/comparison/flex2-methods.mp4`](dexhand-newton-tactile/outputs/comparison/flex2-methods.mp4)

重新生成交互回放或 OVRTX 视频：

```bash
# 导出默认双场景交互回放（HTML / VS Code 版 / GIF / MP4）
"$PY" export_replay.py

# 导出自定义录制
"$PY" export_replay.py --recording outputs/grasp.npz --title 指部抓球 --out outputs/custom.html

# 使用 OVRTX 重渲染抓球视频（需已安装 OVLibraries，可选配置 OVLIBRARIES_PATH）
"$PY" render_ovrtx.py
"$PY" render_ovrtx.py --comparison
```

### 5. 跨仿真器对比与 GPU 基准复现

```bash
# 1) 重新录制带刚体运动的两段配对轨迹
"$PY" run.py grasp --record-motion --out outputs/comparison/fingers
"$PY" run.py grasp --record-motion --center 0.0463 0.017 0.29 --out outputs/comparison/palm

# 2) Newton / TacMap / TacSL 配对对比与 GPU 吞吐/显存基准
#    （需环境中可导入 sharpa-sim 的 TacMap 适配器与 Isaac Lab 的 VisuoTactileSensor）
"$PY" compare_methods.py
"$PY" benchmark_methods.py
"$PY" plot_benchmark.py

# 3) Genesis 1.4.1 原生传感器与有限半径探针对照（需含 genesis-world==1.4.1 的 Python 环境）
GENESIS_PY=/path/to/genesis-env/bin/python
"$GENESIS_PY" compare_genesis.py --batch 1
"$GENESIS_PY" compare_genesis.py --batch 256
"$GENESIS_PY" summarize_genesis.py
"$GENESIS_PY" compare_sphere_probes.py --batch 1
"$GENESIS_PY" compare_sphere_probes.py --batch 256
"$PY" plot_sphere_probes.py
```

### 6. 在自定义 Newton 仿真循环中接入 `SurfaceTaxels`

```python
from pathlib import Path
from tactile import Layout, SurfaceTaxels

# 1. 从 Flex2 触点布局构建传感器（支持解析球 sphere_radius 或封闭三角网格 mesh=trimesh_obj）
layout = Layout.from_flex2(Path("../flex2_tendon_newton/assets/demo/tactile"), body_ids)
sensor = SurfaceTaxels(layout, model.device, sphere_radius=0.04)

# 2. 每个回合开始重置滞回状态
sensor.reset()

# 3. 每步物理更新后读取（设备端原位复用缓冲，可直接供 RL 策略消费）
sensor.read(state, model.body_com, state.body_q, state.body_qd, object_id)
depth = sensor.depth    # Warp array, shape (312,), meters
active = sensor.active  # Warp array, shape (312,), bool / uint8
force = sensor.force    # Warp array, shape (312, 3), local N (Fx, Fy, Fz)
```

---

## 原有腱驱仿真运行（Shadow Hand / Flex2）

从仓库根目录运行。`--wrist-sweep` 锁住收线端并周期摆腕，去掉它可执行主动收线；`--seconds 0` 持续运行直到窗口关闭：

```bash
bash shadow_hand_tendon_newton/run.sh --solver xpbd --wrist-routing pinhole \
  --wrist-sweep --viewer --seconds 0

bash flex2_tendon_newton/run.sh --solver vbd --drive native \
  --wrist-sweep --gravity -9.81 --renderer gl --viewer --seconds 0
```

使用已安装的 OVLibraries 时可加 `--renderer ovrtx`，并通过 `OVLIBRARIES_PATH` 指定含 `ovstage/` 和 `ovrtx/` 的目录；加 `--video 路径.mp4` 录制视频，输出保存在各子项目的 `outputs/` 目录。Flex2 的四组[手势参考数据](flex2_tendon_newton/references/README.md)随仓库提供，各子项目的 `provenance.json` 记录了资产来源。
