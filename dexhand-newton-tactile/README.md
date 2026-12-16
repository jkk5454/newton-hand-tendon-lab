# DexHand Newton 全掌触觉沙盒

## Newton 1.9 等压面法

[实验报告](newton-1.9/README.md) · [实验方案与复现命令](newton-1.9/EXPERIMENT.md) · [离线交互报告](newton-1.9/report.html) · [验证数据](newton-1.9/results/validation.json)

新实验在连杆 CAD 重建的 15 个闭合皮层上运行原生 `SensorTactile`。全部 312 个触点通过了逐点压入和释放。复用下方两条抓球轨迹时，测量保留厂商点位和编号，法线取自对应连杆的外侧面。在线抓球通过 [Flex2 的 `--tactile-1-9` 入口](../flex2_tendon_newton/demo.py) 运行。运行前请按实验方案准备独立的 1.9 环境。

## Newton 1.8 触觉沙盒

> 完整对比报告（含 4,096–16,384 手大批量扩展实验与 Tactile Genesis 原文 3×/20× 倍率拆解）：[Markdown 版](NEWTON_TACTILE_REPORT.md) · [离线 HTML 版](NEWTON_TACTILE_REPORT.html)

在 Newton 1.8.0 的 Flex2 腱驱右手上，把厂商给定的 312 个触点随连杆运动，在每个触点读取物体表面距离、压入量、接触开关和三轴力估计。掌面 PT1 有 112 个触点，拇指 45 个，食指、中指和无名指各 40 个，小指 35 个，共 15 个模块。覆盖范围是厂商布置的掌侧皮肤与指节区域。触点索引保留 YAML 模块顺序和各模块的原始行顺序。

项目借鉴 Tactile Genesis 的方法，在同一布局上产生不同类型的观测。Genesis 官方沙盒将压头放在平面或穹顶传感器上，这里将传感器安装在独立运动的手部连杆上，并用同一读数代码完成受控按压和动力学抓球。论文匿名快照将任务、学习框架与传感器引擎放在不同子目录中。本项目复用本机 Newton 手模型和求解器，传感器用 Warp 实现。[Tactile Genesis 项目](https://neuroagents-lab.github.io/tactile-genesis/) · [匿名快照 README](https://anonymous.4open.science/r/icra-tactile-genesis/README.md) · [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world) · [官方 tactile sandbox](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/sensors/tactile_sandbox.py)

## 同一只 Flex2 上的 Newton、TacMap 和 TacSL 对照

两种球位各运行一次 Newton 腱驱闭合，固定球半径 40 mm。每段 3.5 秒，以 30 Hz 保存手和球的刚体位姿、质心速度、角速度以及 Newton 读数。三种方法逐帧共享这一次物理运行，同用厂商 15 个模块、312 个触点的局部坐标、法线和编号。点位经独立变换后相差小于 0.00005 mm。既有录像缺少刚体瞬时速度，所以本次重新采集了两段轨迹；相对既有录像，指部和掌面场景各点各帧深度的最大绝对变化分别为 0.054 和 0.024 mm。图中的手和球采用本次记录的刚体位姿。[对照视频（H.264 MP4）](outputs/comparison/flex2-methods.mp4) · [时间曲线](outputs/comparison/time-series.png) · [逐场景指标](outputs/comparison/metrics.csv) · [逐模块指标](outputs/comparison/modules.csv)

| 方法 | 本次计算的读数 |
|---|---|
| Newton Tactile | 读取当前 Warp 传感器输出。球面 SDF 给出沿最短距离的压入深度，触点外法线必须朝向球体。局部力包含法向弹簧与阻尼、切向相对速度和库仑限幅。 |
| TacMap | 运行 `sharpa-sim` 的 `TacmapSensor` 适配器，用双向射线验证闭合网格内部的穿入，并测量沿触点内法线的退出距离。使用同半径、81,920 个三角形的球，无偏移、无模糊，使用米制原始输出。沿用 15 mm 搜索上限，超出范围记为未命中。保留 Flex2 的离散点，不插值为 Sharpa 指尖图像。 |
| TacSL | 直接调用本地 Isaac Lab 的 `VisuoTactileSensor._compute_tactile_forces_from_sdf`。回放适配器以解析球面 SDF、梯度、记录的刚体运动和每点局部坐标轴提供输入，输出几何深度、局部法向力与两轴剪切力。计算只覆盖力场分支，没有运行 PhysX 动力学或合成 GelSight 光学图像。 |

三种接触开关统一以 0.20 mm 接通、0.10 mm 释放。Newton 和 TacSL 共用法向刚度 180 N/m、切向速度系数 0.8 N·s/m、摩擦系数 0.7。Newton 另有法向阻尼 0.12 N·s/m。每点局部 Z 沿皮肤外法线，压缩分量为 −Fz，剪切分量为局部 XY 合量。TacMap 原生输出为长度，力指标留空。方法与实现来源见 [Tactile Genesis](https://neuroagents-lab.github.io/tactile-genesis/)、[TacMap 原论文](https://arxiv.org/html/2602.21625v1)、[本地 TacMap 适配器](https://github.com/jkk5454/sharpa-sim/blob/b6aaf07e0719030677da8f95815220346b792879/sharpa_import_pipeline/scripts/tacmap/sensor.py)（仓库修订 `b6aaf07`）及 [Isaac Lab TacSL](https://github.com/isaac-sim/IsaacLab/blob/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4/source/isaaclab_contrib/isaaclab_contrib/sensors/tacsl_sensor/visuotactile_sensor.py)（仓库修订 `e3f7d9f`）。

| 场景 | 方法 | 全手峰值深度（mm） | 单帧最多触发点 | 与 Newton 的接触 IoU | 峰值压缩 / 剪切（N） |
|---|---|---:|---:|---:|---:|
| 指部抓球 | Newton | 0.892 | 8 | 1.000 | 0.157 / 0.025 |
| | TacMap | 10.998 | 15 | 0.721 | — |
| | TacSL | 1.529 | 13 | 0.624 | 0.020 / 0.271 |
| 掌面贴球 | Newton | 0.651 | 4 | 1.000 | 0.117 / 0.002 |
| | TacMap | 14.365 | 14 | 0.351 | — |
| | TacSL | 1.550 | 22 | 0.229 | 0.117 / 0.275 |

表中峰值取整段所有触点的最大值，各列可能出现在不同帧或不同点。IoU 按整段的“帧号、触点号”对取交集与并集；深度 MAE 只在任一种方法有正压入的样本上统计。两种力场在逐点逐帧正压入并集上的三轴向量 RMSE 分别为 0.135 N 和 0.117 N。以上差值描述读数定义与模型差异，准确度排序需要实物标定和外部真值。

掌面贴球时，单看 PT1 的 112 个点，三种方法在全部 105 帧都触发同样的 4 个点，峰值依次为 0.651、0.650、0.651 mm。整手最大差别出现在 0.90 s 的拇指 TT1，全局索引 112。**同一点同一帧**，Newton 的朝向筛选输出 0，TacSL 测得径向压入 1.249 mm，TacMap 的近切向射线在球体内部行进 14.365 mm。对两个场景单独施加 Newton 的朝向筛选后，TacSL 与 Newton 的深度最大绝对差均低于 0.00004 mm。本次三角球 CPD 与精确球面射线的最大绝对差分别为 0.039 和 0.024 mm。[掌面正压帧](outputs/comparison/palm-peak.png) · [拇指斜向帧](outputs/comparison/palm-oblique.png) · [详细数值](outputs/comparison/metrics.json)

从本目录复现可运行以下命令。原始共用输入保存在两个场景目录的 `grasp.npz` 中，同目录的 `paired.npz` 保存三种深度、接触掩码和两种力场，可按相同帧号与触点号索引。

```bash
PY="${NEWTON_PYTHON:-../.venv/bin/python}"
"$PY" run.py grasp --record-motion --out outputs/comparison/fingers
"$PY" run.py grasp --record-motion --center 0.0463 0.017 0.29 --out outputs/comparison/palm
"$PY" compare_methods.py
"$PY" render_ovrtx.py --comparison
```

## 吞吐、显存与力场对照

Tactile Genesis 的 *Comparison with Previous Simulators* 分别比较力场和深度查询，并报告吞吐和显存。原文 TacSL 组使用 10×10 和 100×100 阵列，TacMap 组使用五个各有一千多个触点的传感器。下面的数值全部来自本机 Flex2 实验，保留了厂商的 15 模块、312 点布局。[参考实验](https://neuroagents-lab.github.io/tactile-genesis/)

[吞吐、同步延迟与显存曲线](outputs/comparison/benchmark/performance.png) · [两种球位的深度与接触对照](outputs/comparison/benchmark/readouts.png) · [相同拇指触点的力场](outputs/comparison/benchmark/force-field.png)。三张图均有同名矢量 PDF。

| 实际运行的路径 | 单手同步延迟（ms） | 1024 手吞吐（手次/s） | 4096 手吞吐（手次/s） | 4096 手稳态显存增量（MiB） |
|---|---:|---:|---:|---:|
| Newton，解析球，深度、开关与三轴力 | 0.038 | 32,547,052 | 31,116,752 | 96 |
| Sharpa TacMap，三角球，CPD 深度 | 1.095 | 712,498 | 2,843,771 | 34 |
| Isaac Lab TacSL，解析球，深度与三轴力 | 7.529 | 135,739 | 534,574 | 114 |
| Newton 对照，同一三角球，深度、开关与三轴力 | 1.109 | 91,407 | 98,079 | 96 |

在这块 GPU 上，批量从 1024 增至 4096 时，解析球 Newton 的吞吐已接近饱和。它用一个 Warp 核函数完成整手采样。TacMap 按模块执行限距射线查询。4096 手时，它在相同 81,920 三角面的球上达到网格 Newton 吞吐的 29.0 倍。网格 Newton 逐点计算最近面、有符号距离和力。TacSL 在各模块上计算球面 SDF、梯度和局部力，单手实测约 7.53 ms。这个排序同时反映了查询类型、输出通道和实现的差别。

掌面 PT1 的正向接触在三种方法间很接近，斜向接触会同时改变深度和力的解释。指部抓球 0.833 s 时，拇指点 #136 的 Newton 与 TacSL 压入均为 0.892 mm，TacMap 沿触点方向量得 5.620 mm。前两者在相同局部坐标系的力分别为 (0.024, −0.006, −0.157) N 和 (−0.160, −0.009, −0.013) N。Newton 将弹簧载荷写入触点法向，TacSL 沿物面法向计算载荷再投影到触点坐标系，故斜向接触中的局部 XY 分量也包含该载荷的投影。因此，仅凭 TacSL 的局部 XY 模长难以判断该点是否发生滑移。[同帧力场](outputs/comparison/benchmark/force-field.pdf)

基准使用单张 RTX PRO 4500 Blackwell Server Edition、Newton 1.8.0、Warp 1.17.0 和 PyTorch 2.11.0+cu130。每个方法和并行数单独启动一个进程，输入为 GPU 上的刚体位姿、速度与质心。并行数依次为 1、16、64、256、1024、4096。第一个环境取指部抓球的零起始帧 24，其余以 37 为步长循环取自 105 个真实采样帧，因此所有方法在相同批次看到逐手相同的姿态。计时期间反复读取该批状态；手各有自己的输出，固定球的几何可共享。TacMap 预先验证输入位姿，关闭每次调用时的重复验证和图像编码。TacSL 使用本地 Isaac Lab 的力场分支，由回放适配器提供解析 SDF，计时包含坐标变换和力计算。

一手次表示把一只手的 312 点全部更新一次。吞吐取 9 组预热后连续更新的中位数，每组末同步 GPU。延迟另计 15 次逐批同步的中位数。TacMap 和 TacSL 的接触开关由两段完整回放离线计算。性能计时仅覆盖各方法在表中列出的读数。仿真步进、相机成像、渲染和策略推理均在计时范围之外。显存用驱动报告的进程驻留 MiB，减去传感器初始化前、共用输入就绪时的基线。它包含保留的分配池，表示稳态增量。零增量表示已有分配足以容纳该工作量。4096 手的共同基线为 328 MiB。完整采样保存了总驻留量、基线、每组耗时及输出校验。每个批量抽查最多 12 只手的全部触点，与同帧配对深度和力比对。[性能 CSV](outputs/comparison/benchmark/performance.csv) · [原始计时与核对结果](outputs/comparison/benchmark/measurements.json)

```bash
PY="${NEWTON_PYTHON:-../.venv/bin/python}"
"$PY" benchmark_methods.py
"$PY" plot_benchmark.py
```

## Genesis 1.4.1 发行版与 Newton 的同机原生传感器对照

在 RTX PRO 4500 Blackwell Server Edition 上回放相同的 Flex2 运动。Genesis 直接运行 `ContactDepthProbe` 和 `KinematicTaxel` 的默认 SDF 路径，Newton 运行本项目的 `SurfaceTaxels`。两者读取同一只手的 312 点、15 模块和半径 40 mm 的球。Genesis 的运动学触觉源文件与论文快照逐字节一致。它按论文的布局规则取各模块最近邻点距中位数的一半作为探针半径，本手各模块为 1.31–2.02 mm。力场使用论文的 clean 配置，刚度 500、法向指数 1.2、法向阻尼 1、剪切和扭转系数各 2。Newton 使用本项目现有配置。[论文力场代码](https://anonymous.4open.science/r/icra-tactile-genesis/Genesis/genesis/engine/sensors/kinematic_tactile.py) · [力场参数](https://anonymous.4open.science/r/icra-tactile-genesis/tactile_genesis/conf/sensor/tactile_params.yaml) · [探针半径及硬件验证说明](https://neuroagents-lab.github.io/tactile-genesis/)

为隔离传感器，两种方法共用 Newton 的连杆位姿与速度。Genesis 中用相同的皮肤点重建 15 个闭合皮肤碰撞网格（面索引相同，输入顶点最大分量差小于 8 nm），保留连杆坐标，逐帧赋给对应模块。仅允许皮肤与球相撞，由 Genesis 自身生成候选接触，再更新深度和力／力矩。回放核对模块原点的位置、姿态、线速度和角速度，输出力统一换算到各触点的局部 XYZ。两个引擎均使用解析球面距离。本实验只回放指定运动，没有在 Genesis 中重新求解腱驱动力学。

| 并行手数 | Newton 同步延迟 | Genesis 同步延迟 | Newton 连续吞吐（手次/s） | Genesis 连续吞吐（手次/s） |
|---|---:|---:|---:|---:|
| 1 | 0.0380 ms | 1.474 ms | 31,538 | 689 |
| 256 | 0.0407 ms | 1.493 ms | 7,950,567 | 173,013 |

同步延迟取 25 次单批更新的中位数。吞吐取 9 组连续更新的中位数，每组末同步 GPU。计时从输入和碰撞候选就绪开始，到设备端读数可用为止。Genesis 计入传感器管理器、深度、三轴力和三轴力矩，Newton 计入位置、间隙、深度、接触开关和三轴力。两者均排除姿态写入、外部碰撞检测、物理步进、CPU 回读与显示。[单手计时](outputs/comparison/genesis/timing-1.json) · [256 手计时](outputs/comparison/genesis/timing-256.json)

| 全部 105 帧 | 深度峰值 Newton / Genesis | 单帧最多接触点 Newton / Genesis | 原始接触 IoU | 双方共同接触时的力方向差中位数 |
|---|---:|---:|---:|---:|
| 指部抓球 | 0.892 / 2.886 mm | 8 / 39 | 0.207 | 84.4° |
| 掌面贴球 | 0.651 / 2.915 mm | 4 / 64 | 0.076 | 6.0° |

用相同的 0.20 / 0.10 mm 双阈值对连续帧计算接触，IoU 按全部“帧、点”对统计。力角度只取双方都触发且各自力幅超过 5 mN 的样本（676 和 420 个）。诊断时，从 Genesis 深度中扣除本点探针半径、截到零，并施加 Newton 的朝向筛选，两段回放的接触 IoU 均升至 1.000，逐点深度最大绝对差分别为 0.000023 和 0.000034 mm。此处理检验几何读数定义，表中的峰值和方向差均取自原始读数。几何、力和接触差值衡量方法间差异。Flex2 实物精度仍需同步实测载荷与触觉阵列读数评估。[对照图](outputs/comparison/genesis/comparison.png) · [逐场景指标](outputs/comparison/genesis/signal_metrics.csv)

复现使用可同时导入 `genesis-world==1.4.1`、项目依赖和 GPU PyTorch 的 Python 环境。本次通过临时的独立依赖目录加载 Genesis。按顺序运行 `compare_genesis.py --batch 1`、`compare_genesis.py --batch 256` 和 `summarize_genesis.py`。256 手运行还会写出两段完整回放的逐点深度和三轴力。

## Tactile Genesis 论文源码与发行版复测

实验使用的论文源码快照与专用环境已清理。精确复测时，将归档解包到本仓库同级的 `tactile-genesis` 目录。作者提供的 ZIP 中有 1,204 个文件，已逐文件比对。源码快照包含 Genesis、Eden、rsl_rl、任务、触觉配置和部分实验数据。作者以 Genesis World 1.4.1 的 `a68b97b9` 为基础，加入接触音频和按环境复位随机漂移的修复。逐点运动学触觉、探针、共享触觉查询和传感器管理器与上次 PyPI 1.4.1 的对应文件 SHA-256 相同。[作者的版本说明](https://anonymous.4open.science/r/icra-tactile-genesis/Genesis/VENDORED.md) · [下载地址、归档校验及源码哈希](outputs/comparison/genesis-paper/snapshot.json)

本次从作者的 `uv.lock` 安装四个本地包，并在该工程的独立环境中加入 Newton 1.8.0 和 Warp 1.17.0。PyTorch 为 2.14.0+cu130，上次为 2.11.0+cu130。作者原有的 `grasp_lift/allegro` 检查使用两个 GPU 环境、22 维动作，执行复位和 3 个动作步，确认奖励和各路观测（包括触觉）均为有限数值。它验证原任务能运行。Flex2 的速度和读数对照另用相同的两段 105 帧记录进行。[任务检查脚本](https://anonymous.4open.science/r/icra-tactile-genesis/tactile_genesis/scripts/check_experiment_runtime.py) · [运行日志](outputs/comparison/genesis-paper/upstream-grasp.log)

在同一 PyTorch 下，单独对两份 `SimpleSensor.reset` 做了按环境索引的对照。四个环境的预置漂移为 `[1, 2, 3, 4]`，复位环境 1、3 后，论文源码得到 `[1, 0, 3, 0]`，上次发行版得到 `[1, 2, 3, 4]`。该差异会影响启用随机游走的跨回合测量。Flex2 的对照使用 clean 力场配置。[漂移复位对照](outputs/comparison/genesis-paper/drift-reset.json)

两段回放共有 65,520 个触点－帧，论文源码与上次发行版的原始深度和局部三轴力最大绝对差均为 0，接触开关一致。用论文锁定的环境再次单独加载 PyPI 1.4.1，逐点结果仍相同。论文源码 / 同环境发行版的同步延迟，单手为 1.532 / 1.534 ms，256 手为 1.520 / 1.522 ms。同期 Newton 的同步延迟约为 0.038 / 0.040 ms（1 / 256 手）。此处比较预热后的传感器更新。[三组版本实测](outputs/comparison/genesis-paper/version-comparison.json) · [论文环境下的 Flex2 对照图](outputs/comparison/genesis-paper/comparison.png)

在本项目目录中可直接复现。程序断言已导入的 `genesis` 来自指定的源码目录，读取快照中的 `tactile_params.yaml`，并随原始计时保存源文件和输入记录的哈希。

```bash
PAPER="${TACTILE_GENESIS_DIR:-../../tactile-genesis}"
GENESIS_PY="$PAPER/tactile_genesis/.venv/bin/python"
OUT=outputs/comparison/genesis-paper
"$GENESIS_PY" compare_genesis.py --reference "$PAPER" --batch 1 --out "$OUT"
"$GENESIS_PY" compare_genesis.py --reference "$PAPER" --batch 256 --out "$OUT"
"$GENESIS_PY" summarize_genesis.py --dir "$OUT"
```

新建环境时，从论文快照的 `tactile_genesis/` 子目录运行 `uv sync --frozen --python 3.12`，再运行 `uv pip install --python .venv/bin/python newton==1.8.0 warp-lang==1.17.0`。作者的检查也从该子目录运行，命令为 `.venv/bin/python scripts/check_experiment_runtime.py --task grasp_lift --robot allegro --sensors actual-hand/force`。

## 对齐探针半径后的 Newton 与 Genesis

两边共用 Flex2 的 15 个模块、312 个采样位置、40 mm 半径球以及每一帧的刚体位姿。Newton 的 `--finite-probes` 在每个模块上取最近邻间距中位数的一半作为探针半径（本手为 1.31–2.02 mm）。它先在 Warp 中独立检测球与 1.5 mm 厚闭合皮肤网格的相交，再对该模块各点取 `max(0, 探针半径 − 点到球面的有符号距离)`。开关在深度超过 0.20 mm 时接通，降至 0.10 mm 或以下时释放。Genesis 用论文源码的 `ContactDepthProbe` 和 `ContactProbe`，两个引擎均逐帧更新各自的开关。

| 场景与读出 | 单帧最多触点 | 最大离散覆盖估算（mm²） | 峰值探针深度（mm） |
|---|---:|---:|---:|
| 掌面贴球 · Newton 原配置 | 4 | 24.7 | 0.65138 |
| 掌面贴球 · Newton 有限半径 | 64 | 649.2 | 2.91524 |
| 掌面贴球 · Genesis | 64 | 649.2 | 2.91524 |
| 指部抓球 · Newton 原配置 | 8 | 72.3 | 0.89236 |
| 指部抓球 · Newton 有限半径 | 39 | 419.6 | 2.88597 |
| 指部抓球 · Genesis | 39 | 419.6 | 2.88597 |

面积估算将外侧皮肤网格每个三角形的三维面积均分到三个顶点，逐帧累加已接通触点的面积权重。它描述有限探针感知的空间覆盖，实际受压面积需独立标定。掌面峰值 64 点首次出现在 1.00 s，分布为 PT1 19、TT1 17、FT1 12、MT1 12、LT1 4。全手峰值深度出现在 0.90 s。两段各 105 帧，Newton 有限半径和 Genesis 共 65,520 个接触开关逐点一致，任一点任一帧深度的最大绝对差为 0.000034 mm。[接触图与计时图](outputs/comparison/aligned-probes/palm-comparison.png) · [覆盖面积与权重](outputs/comparison/aligned-probes/coverage.json) · [掌面逐帧数据](outputs/comparison/aligned-probes/palm.npz) · [指部逐帧数据](outputs/comparison/aligned-probes/fingers.npz)

| 单批同步延迟（ms） | Newton 模块检测与读出 | Genesis 碰撞检测与读出 | Newton 已知接触模块后读出 | Genesis 已知碰撞对后读出 |
|---|---:|---:|---:|---:|
| 1 手 | 0.187 | 1.859 | 0.027 | 1.586 |
| 256 手 | 0.195 | 3.248 | 0.027 | 1.578 |

计时使用 RTX PRO 4500 Blackwell，同一掌面场景和已在 GPU 上的位姿，预热后每次更新均同步 GPU，表中取 25 次独立单批测量的中位数。单手固定在 1.00 s，256 手分布在录制的 105 个姿态。Newton 使用针对球体的网格相交测试，Genesis 使用刚体引擎原生碰撞检测与传感器管理器。计时范围为接触开关和深度，动力学积分、力场、渲染和传回 CPU 均在范围之外。[单手原始计时](outputs/comparison/aligned-probes/timing-1.json) · [256 手原始计时](outputs/comparison/aligned-probes/timing-256.json)

另外用 Newton 动力学重新运行了 105 帧掌面抓球。新轨迹的实时探针峰值为 64 点、2.920857 mm，Genesis 在这条新轨迹上测得 64 点、2.920853 mm。32,760 个触点－帧的接触开关逐一相同，Newton 实时读数与其位姿回放的深度逐位相同。[新轨迹逐点核对](outputs/comparison/aligned-probes/live-palm-paired.json)

在本目录运行下列命令可复现配对回放。实时运行 `run.py grasp --finite-probes` 会在同一份 NPZ 中另外保存 `probe_depth_m` 和 `probe_contact`，原配置的输出仍用 `depth_m` 和 `contact`。

```bash
PY="${NEWTON_PYTHON:-../.venv/bin/python}"
GENESIS_PY="${TACTILE_GENESIS_DIR:-../../tactile-genesis}/tactile_genesis/.venv/bin/python"
"$GENESIS_PY" compare_sphere_probes.py --batch 1
"$GENESIS_PY" compare_sphere_probes.py --batch 256
"$PY" plot_sphere_probes.py
"$PY" run.py grasp --finite-probes --record-motion --center 0.0463 0.017 0.29 --out outputs/comparison/aligned-probes/live-palm
"$GENESIS_PY" compare_sphere_probes.py --batch 1 --verify-live-palm outputs/comparison/aligned-probes/live-palm
```

## OVRTX 抓球视频

视频前 3.5 秒为指部抓球，后 3.5 秒为掌面贴球。左侧的手、球和皮肤触点由 Newton ViewerRTX 使用 OVRTX 渲染。右侧用同一帧的记录绘制触觉图，橙点表示触发接触开关，最大压入量以毫米显示。球遮住掌面时仍可从右图看到相应触点。[观看 OVRTX 视频](outputs/ovrtx/flex2-tactile.mp4) · [指部峰值帧](outputs/ovrtx/fingers-peak.png) · [掌面峰值帧](outputs/ovrtx/palm-peak.png)

在本项目目录运行 `"${NEWTON_PYTHON:-../.venv/bin/python}" render_ovrtx.py` 可用原始 NPZ 重渲染。程序按实测关节角更新手姿，读取球心和各触点的世界坐标，并通过 imageio-ffmpeg 提供的 FFmpeg 编码为 H.264 MP4。渲染器、GPU、输入文件和峰值帧记录在[渲染参数](outputs/ovrtx/render.json)中。

## 在 VS Code 中交互预览

在资源管理器中选中 [flex2-grasp.vscode.html](outputs/flex2-grasp.vscode.html)，运行 HTML Preview 扩展的 `HTML: Open Preview` 命令。两组球位、时间轴、三维旋转和手动移球均由同目录的 [flex2-grasp.vscode.js](outputs/flex2-grasp.vscode.js) 驱动。

HTML Preview 0.2.5 的 Strict 策略会拦截 HTML 内联脚本。导出器为编辑器入口生成独立的工作区脚本，并使用该扩展支持的本地资源 URI。请在包含这两个文件的工作区中预览。若将工程移到其他路径，重新运行 `"${NEWTON_PYTHON:-../.venv/bin/python}" export_replay.py` 可更新资源 URI。系统浏览器仍可使用下方的单文件版。

## 在浏览器中看 Flex2 抓球

打开后可以看到手、圆球和触点。正常浏览器使用三维交互回放，WebGL 不可用时自动切换到固定视角的二维交互。限制脚本的预览器可以显示内嵌动画，两组记录都可离线观看。[打开交互回放](outputs/flex2-grasp.html) · [直接查看动画](outputs/flex2-grasp.gif) · [观看 3.5 秒抓球视频](outputs/flex2-grasp.mp4)

拖动三维视图可从不同方向观察手与球。右侧触觉图把随手运动的触点排回张手参考位姿，便于跟踪同一点。下方的曲线表示每帧越过接触开关阈值的点数。

- 选择「指部抓球」并点击「首次接触」，可跳到第 13 帧（0.43 秒）。点击播放或拖动时间轴，可看到拇指、食指和中指的触觉变化。
- 选择「掌面贴球」，可看到起始姿态就与固定球接触的掌面触点。两组回放均可切换接触开关、压入深度、法向载荷和剪切力，点击触觉图中的点可固定读数。
- 展开「移动球试触」，会暂停在当前手势。沿世界坐标 X、Y、Z 移动球心，网页逐点计算球面距离、朝向和接触开关的滞回状态。手保持该帧姿态，此模式显示几何压入量和接触开关。收起后可继续原始动力学回放。

三维手使用 Flex2 官方 URDF 的显示网格，以记录的关节角做前向运动学。两组记录逐帧对齐校验的最大偏差分别约为 0.0043 mm 和 0.0068 mm。回放中的触点位置和读数均直接读取 NPZ。

从本项目目录可重新生成网页。自定义记录需要配套的同名 JSON，可重复使用 `--recording` 和 `--title` 对照多个球位。

```bash
PY="${NEWTON_PYTHON:-../.venv/bin/python}"
"$PY" export_replay.py
"$PY" export_replay.py --recording outputs/grasp.npz --title 指部抓球 --out outputs/finger.html
```

## 运行

从 `dexhand-newton-tactile/` 目录运行。验证环境为 Python 3.12、Newton 1.8.0 和 Warp 1.17.0（可通过环境变量 `NEWTON_PYTHON` 指定任意兼容的 `.venv/bin/python`，默认使用仓库根目录的 `../.venv/bin/python`），手模型来自本仓库的 Flex2 实现（已验提交 3c9b99f）。新检出手模型时，先用下面的资产脚本下载并校验两份发布包，生成移除 mimic 的右手 URDF。[Flex2 资产](https://github.com/xynova-tech/Flex2/releases/tag/sim-assets-v1.0.0) · [触点布局来源](https://github.com/xynova-tech/Flex2/releases/tag/Demo-V1.1.0)

```bash
cd dexhand-newton-tactile
PY="${NEWTON_PYTHON:-../.venv/bin/python}"

# 新检出时准备资产
"$PY" ../flex2_tendon_newton/prepare_assets.py

# 本机桌面交互，去掉 --module 可选择整只手的触点
DISPLAY=:0 MPLBACKEND=TkAgg "$PY" run.py explore --module PT1 --probe box

# 球形压头逐个测试 312 个触点，默认在 CPU 运行
"$PY" run.py scan --all-taxels

# 网格压头逐个测试 15 个模块中心
"$PY" run.py scan --probe box --device cuda:0 --out outputs/mesh

# 原始抓球和掌面球位，均运行完整 105 帧
"$PY" run.py grasp
"$PY" run.py grasp --center 0.0463 0.017 0.290 --out outputs/palm

# 符号、滞回、库仑限幅、世界系变换和相对角速度回归检查
"$PY" -m unittest test_tactile
```

`explore` 里的四个滑块分别用于选点、压入、沿 U 方向滑动和沿 V 方向滑动。橙色线框显示压头，触点颜色显示压入量；面板列出选中点的三轴力和全掌当前激活数。每次调节按一个 1/60 s 的采样步计算相对速度。球半径 6 mm，箱形压头尺寸 8 × 8 × 12 mm。手在这个实验里保持张开，压头按给定轨迹运动。

`scan` 默认每个模块取最靠近其几何中心的一个实际触点，`--all-taxels` 改为逐点测试。每次试验独立重置滞回状态，沿选中法向压入 1.5 mm，横移 2 mm 后释放。程序逐点检查初始与释放时的空载、达到指定深度、接触触发及滑动剪切方向。压头可能同时经过相邻触点，1.5 mm 是选中点在滑动前的压入量。

`grasp` 每帧从 Newton 当前状态读取连杆和球的位置、姿态与速度。原场景使用 23 自由度、Bowden 腱驱、VBD、固定半径 40 mm 球、零重力、30 Hz 和每帧 128 个物理子步。手的原有控制器根据 hydroelastic 接触合力调节闭合。新增触点是被动观测，开启记录不会再次向物体或手施力。可用 `--center X Y Z` 设置固定球心（世界坐标，米），用 `--frames` 改变记录长度，或用 `--hand-root` 指定另一份已准备好资产的 Flex2 工程。

## 读数与数据

每个触点在所属连杆上保存位置与单位外法向。每次读数由 Warp 为每个点并行完成世界坐标变换和最近表面查询。球体使用解析有符号距离。封闭三角网格使用物体局部坐标的最近三角形及角度加权伪法向判断内外，随物体的刚体变换更新。面向压头且进入其表面的点产生压入量。接触开关在 0.20 mm 触发，在 0.10 mm 释放。

法向力估计由压入量的线性弹簧和法向相对速度的阻尼给出，限制为单向受压。切向力根据触点与物面之间的相对切向速度估计，模长上限为摩擦系数乘以法向力幅值。两物体的角速度和手部质心偏移都参与速度计算。局部轴取外法向 N、由连杆局部轴投影得到的 U 和 N × U 得到的 V；受压时局部 Fz 为负。默认参数及单位见 [tactile.py](tactile.py) 中的 Readout。

每次记录生成同名的 NPZ、JSON 和 PNG。主要数组如下，T 为采样帧数，N 为 312，M 为 15。

| 字段 | 形状 | 物理含义 |
|---|---|---|
| `t_s`、`object_center_m` | T、T × 3 | 仿真时间和物体世界坐标 |
| `world_m`、`gap_m` | T × N × 3、T × N | 触点世界坐标和到物体的有符号距离，外部为正 |
| `depth_m`、`contact` | T × N | 面向物体的压入量和带滞回的布尔读数 |
| `force_local_N` | T × N × 3 | 触点局部坐标下的两轴剪切力与法向力估计 |
| `module_id`、`module_names`、`link_names` | N、M、M | 将每个点索引到模块和所属连杆 |
| `local_m`、`local_normal`、`rest_world_m` | N × 3 | 局部安装位置、局部外法向及张手基准世界坐标 |
| `q_rad`、`hydro_module_world_N`、`hydro_patches` | T × 23、T × M × 3、T | 抓球实测关节角、最近一个物理子步的模块世界系合力、接触面片数 |
| `target`、`object_quat_xyzw` | T、T × 4 | 扫描所选触点及压头姿态 |

要接入其他 Newton 循环，创建一次 `SurfaceTaxels(layout, model.device, sphere_radius=r)` 或传入 `mesh=trimesh_object`。网格使用米，并需要封闭、面向外、一致绕序及无自交。每次物理采样后调用 `sensor.read(state, model.body_com, object_poses, object_twists, object_id)`。物体速度在世界系表达，线速度参考点为其几何坐标原点。居中球体可直接传入 `state.body_q` 和 `state.body_qd`。对于偏置网格，传入该网格在世界系的位姿及换算到网格原点的速度。下一次读数会复用 GPU 缓冲，学习系统可直接读 `sensor.depth`、`sensor.active`、`sensor.force`，每个独立回合开始时调用 `reset()`。示例记录器通过 `snapshot()` 将观测复制到 CPU。

## 本机验证与适用范围

| 实验 | 验证结果 |
|---|---|
| 球形压头逐点扫描 | 312/312 个触点分别通过按压、滑动和释放检查，共 10,608 帧。[逐点记录](outputs/scan.json) |
| 封闭箱形网格逐区扫描 | 15/15 个模块通过同样检查，共 510 帧。[网格结果](outputs/mesh/scan.json) |
| 原始球位腱驱闭合 | 3.5 秒内拇指、食指、中指共有 9 个触点触发，单帧最多 8 个，掌面 0 个。[原始抓球](outputs/grasp.png) |
| 贴近掌面的固定球 | 相同闭合设置下，PT1 有 4 个触点触发，最大压入约 0.65 mm。球在初始姿态就与掌面接触。[掌面抓球](outputs/palm/grasp.png) |

动力学验证覆盖一只右手和一个跟踪物体。深度是几何相交量，力是逐点运动学估计，使用实验设定的刚度、阻尼与摩擦。物理接触面片可以落在两个触点之间，也可能发生在触点外法向背面。逐点读数与 hydroelastic 模块合力采用不同模型，故分别保存。与实物 Tacta 比较绝对载荷、压力分布或剪切方向时，还需要每点有效面积、实测标定及厂商切向坐标系对齐。GelSight 胶层标记位移、六轴力矩、多物体聚合和含动力学与策略的大规模训练吞吐属于后续扩展范围。
