# Newton Tactile 全掌触觉仿真与对比实验

**截至 2026-11-26。** 本项目在 Newton 1.8.0 的 Flex2 腱驱右手上实现了两套触觉读数。默认点探针输出深度、接触开关和局部三轴力估计。有限半径探针按 Tactile Genesis 的定义输出深度和接触开关。两套读数可在一次 Newton 抓球中同时记录。[默认探针](tactile.py) · [有限半径探针](sphere_probes.py) · [抓球入口](run.py)

**掌面贴球时的 4 点和 64 点来自同一组 312 个采样位置。** 改用与 Genesis 相同的探针半径和模块接触条件后，Newton 同样测得 64 点、649.2 mm² 的离散覆盖和 2.91524 mm 的峰值深度。指部抓球也复现了 Genesis 的 39 点。两段轨迹共 65,520 个触点－帧，接触开关逐一相同。这个结果验证了两套几何读数在这两段球体轨迹上的一致性。Flex2 实物上的力、压力和胶层形变精度仍需实测。[掌面结果](outputs/comparison/aligned-probes/palm.json) · [指部结果](outputs/comparison/aligned-probes/fingers.json)

![掌面贴球时，同一帧上原 Newton、有限半径 Newton 和 Genesis 的触点分布，以及整段覆盖面积与两种批大小的延迟](outputs/comparison/aligned-probes/palm-comparison.png)

## 1. 手、场景与读数

Flex2 使用厂商提供的掌侧布局，掌面 112 点、拇指 45 点、食指／中指／无名指各 40 点、小指 35 点，共 15 个模块。触点固定在所属连杆局部坐标系中，每帧随手运动。肌腱驱动采用 Bowden 模型和 VBD 求解器，23 个关节自由度，零重力，30 Hz，每帧 128 个物理子步。15 块闭合皮肤由点和法向构网后向内挤出 1.5 mm。Hydroelastic 接触产生作用于手和球的合力、力矩，控制器依模块接触合力调节闭合。本文的触觉探针被动读取同一物理状态。[手与接触动力学](../flex2_tendon_newton/README.md) · [皮肤网格构造](../flex2_tendon_newton/tacta_geometry.py)

| 配对回放 | 固定球心，世界坐标 (m) | 输入 |
|---|---|---|
| 指部抓球 | (0.0450, 0.0250, 0.3150) | 40 mm 半径，105 帧，3.5 s |
| 掌面贴球 | (0.0463, 0.0170, 0.2900) | 相同球和闭合设置，初始采样帧已有掌面接触 |

每个球位各采集一次带速度的 Newton 轨迹。各方法复用相同帧号、刚体位姿、速度、触点编号和法向。TacSL、TacMap 的适配器独立计算世界点位，与 Newton 记录的最大偏差小于 0.00005 mm。Genesis 根据这些姿态独立检测球与皮肤的接触。这样的回放可以判断给定同一运动时传感器会读到什么；跨引擎腱驱动力学的差异需要另做实验。[指部输入](outputs/comparison/fingers/grasp.npz) · [掌面输入](outputs/comparison/palm/grasp.npz) · [配准核对](outputs/comparison/metrics.json)

| 方法或设置 | 深度和接触如何得到 | 本机实际比较的输出 |
|---|---|---|
| Newton 默认点探针 | 点到球面的有符号最短距离为 `g`，外正内负。触点外法向与物体外法向相对时取 `max(0, −g)`。闭合网格目标使用最近三角面查询 | 世界坐标、间隙、深度、带滞回的开关、局部三轴力 |
| Newton 有限半径探针 | 各模块取点间最近邻距离中位数的一半作为半径 `r`，本手为 1.31–2.02 mm。Warp 独立检测球与模块皮肤网格相交。相交模块内取 `max(0, r − g)`，逐点计算时覆盖各个朝向 | 球体目标的深度、带滞回的开关 |
| Genesis 1.4.1 | 原生碰撞检测确定候选连杆，`ContactDepthProbe` 查询有限半径探针的深度。配对实验采用相同模块、半径和解析球面 | 对齐实验用 `ContactProbe` 输出开关。力场实验用 `KinematicTaxel` 计算力和力矩，保存三轴力 |
| Sharpa TacMap | 本地 `sharpa-sim` 的 CPD 适配器以双向射线判断网格内穿入，沿触点内法向量到退出表面的距离。球有 81,920 个三角面，搜索上限 15 mm，超限记未命中 | 原始米制方向深度。保留 Flex2 离散点，关闭模糊与图像量化 |
| Isaac Lab TacSL | 调用本地 `VisuoTactileSensor` 的 SDF 力场分支，由回放提供解析球面距离、梯度和刚体速度 | 几何深度、局部法向力和两轴剪切力；实验范围限于力场分支 |

默认 Newton 的法向力采用单向弹簧与阻尼，刚度 180 N/m、阻尼 0.12 N·s/m。切向力按相对速度估计，系数 0.8 N·s/m，库仑上限为法向载荷的 0.7 倍。TacSL 共用刚度、切向系数和摩擦系数；其法向载荷沿物面法向计算，再投影到触点局部坐标。Genesis 使用论文的 clean 参数，法向刚度参数 500、指数 1.2、阻尼 1，剪切与扭转系数均为 2。所有接触表都使用 0.20 mm 接通、0.10 mm 释放的双阈值。默认点探针在等于接通阈值时触发，有限半径原生开关在超过阈值时触发。[Newton 力模型](tactile.py) · [TacMap 源码](https://github.com/jkk5454/sharpa-sim/blob/b6aaf07e0719030677da8f95815220346b792879/sharpa_import_pipeline/scripts/tacmap/sensor.py) · [TacSL 源码](https://github.com/isaac-sim/IsaacLab/blob/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4/source/isaaclab_contrib/isaaclab_contrib/sensors/tacsl_sensor/visuotactile_sensor.py) · [Genesis 参数与版本](outputs/comparison/genesis-paper/timing-1.json)

## 2. 相同轨迹上的接触区域与深度

“单帧最多”取每帧同时接通点数的最大值，“整段不同点”把整段触发过的点去重。面积按外侧皮肤三角网格计算，每个三角形将自身三维面积均分给三个顶点，每帧累加已触发点的面积权重，再取整段最大值。它描述已激活触点所代表的皮肤覆盖。面积、点数和深度的峰值各自取最大，可出现在不同点或不同帧。[面积算法](plot_sphere_probes.py) · [312 个面积权重](outputs/comparison/aligned-probes/coverage.json)

| 球位 | 方法 | 单帧最多（点） | 整段不同点 | 最大覆盖（mm²） | 峰值深度（mm） |
|---|---|---:|---:|---:|---:|
| 指部 | Newton 默认 | 8 | 9 | 72.3 | 0.89236 |
| 指部 | TacMap | 15 | 17 | 144.9 | 10.99797 |
| 指部 | TacSL | 13 | 14 | 109.9 | 1.52853 |
| 指部 | Newton 有限半径 | **39** | 39 | **419.6** | **2.88597** |
| 指部 | Genesis 有限半径 | **39** | 39 | **419.6** | **2.88597** |
| 掌面 | Newton 默认 | 4 | 4 | 24.7 | 0.65138 |
| 掌面 | TacMap | 14 | 15 | 166.9 | 14.36525 |
| 掌面 | TacSL | 22 | 22 | 219.0 | 1.54997 |
| 掌面 | Newton 有限半径 | **64** | 64 | **649.2** | **2.91524** |
| 掌面 | Genesis 有限半径 | **64** | 64 | **649.2** | **2.91524** |

掌面轨迹在 **0.90 s** 达到有限半径探针的最大深度，在 **1.00 s** 首次达到 64 点。64 点分布为掌部 PT1 19、拇指 TT1 17、食指 FT1 12、中指 MT1 12、小指 LT1 4。指部轨迹在 **0.90 s** 首次达到 39 点，分布为 TT1 20、FT3 6、MT2 6、RT1 7。两种场景中，最大逐点深度差分别为掌面 0.000034 mm、指部 0.000023 mm。另一次从头运行的 Newton 掌面抓球仍为 64 点，峰值为 2.920857 mm；Genesis 回放这条新轨迹为 2.920853 mm，32,760 个开关再次逐一一致。[掌面对齐数据](outputs/comparison/aligned-probes/palm.npz) · [指部对齐数据](outputs/comparison/aligned-probes/fingers.npz) · [独立抓球复核](outputs/comparison/aligned-probes/live-palm-paired.json)

**同一个点是否在同一帧触发**用 IoU 衡量。将所有已接通的“帧号、触点号”组成集合，两方法交集大小除以并集大小。下表中“有限半径”可代入 Newton 或 Genesis，两者的掩码完全一致。TacMap、TacSL 的面积和下表中的交叉 IoU 均用已保存的逐点掩码重新计算。[指部三方法掩码](outputs/comparison/fingers/paired.npz) · [掌面三方法掩码](outputs/comparison/palm/paired.npz)

| 两种读数 | 指部 IoU | 掌面 IoU |
|---|---:|---:|
| Newton 默认 × TacMap | 0.721 | 0.351 |
| Newton 默认 × TacSL | 0.624 | 0.229 |
| Newton 默认 × 有限半径 | 0.207 | 0.076 |
| TacMap × TacSL | 0.715 | 0.584 |
| TacMap × 有限半径 | 0.287 | 0.218 |
| TacSL × 有限半径 | 0.332 | 0.333 |
| Newton 有限半径 × Genesis 有限半径 | **1.000** | **1.000** |

**差异最大的部位是斜向接触。** 单看贴球掌部 PT1，Newton 默认、TacMap、TacSL 在 105 帧中始终触发同样的 4 点，峰值约 0.651、0.650、0.651 mm。看 0.90 s 的拇指点 #112，Newton 的朝向条件给出 0，TacSL 的径向深度是 1.249 mm，TacMap 射线沿近切向穿过球体，退出距离达 14.365 mm。给 TacSL 加上 Newton 的朝向条件，两段轨迹与默认 Newton 的最大深度差都小于 0.00004 mm。将 TacMap 网格射线换成精确球面射线，两段最大差分别只有 0.039 和 0.024 mm。另一个反向核对是扣去 Genesis 探针半径并施加 Newton 朝向条件，两段与默认 Newton 的开关 IoU 都达到 1.000。[斜向接触图](outputs/comparison/palm-oblique.png) · [几何核对](outputs/comparison/metrics.json) · [Genesis 反向核对](outputs/comparison/genesis-paper/signal_metrics.csv)

## 3. 力场与拟真度

下表比较 **默认 Newton** 与其他读数。深度平均绝对差（MAE）和三轴力向量均方根差（RMSE）均在两者任一深度大于零的触点－帧上统计。三轴力先统一到同一触点局部坐标，再取向量差的模。TacMap 只提供方向深度。Newton 有限半径模式新增的字段只有深度和开关；同一文件的 `force_local_N` 始终来自默认点探针。[三方法指标](outputs/comparison/metrics.csv) · [Genesis 力场指标](outputs/comparison/genesis-paper/signal_metrics.csv)

| 与默认 Newton 比较 | 指部深度 MAE（mm） | 掌面深度 MAE（mm） | 指部力 RMSE（N） | 掌面力 RMSE（N） |
|---|---:|---:|---:|---:|
| TacMap | 3.675 | 5.380 | — | — |
| TacSL | 0.280 | 0.429 | 0.135 | 0.117 |
| Genesis 原生深度与力场 | 1.121 | 1.152 | 0.200 | 0.187 |

| 逐点力场 | 指部峰值压缩 / 剪切（N） | 掌面峰值压缩 / 剪切（N） |
|---|---:|---:|
| Newton 默认 | 0.157 / 0.025 | 0.117 / 0.002 |
| TacSL | 0.020 / 0.271 | 0.117 / 0.275 |
| Genesis KinematicTaxel | 0.059 / 0.445 | 0.282 / 0.447 |

若看三轴合力的模，指部场景的峰值为默认 Newton 0.159 N、Genesis 0.448 N，掌面为 0.117 N、0.454 N。将力向量 RMSE 的统计范围进一步收紧到双方开关同时接通的触点－帧，指部为 0.277 N，掌面为 0.168 N。[两种统计范围的原始指标](outputs/comparison/genesis-paper/signal_metrics.csv)

压缩列取局部 `−Fz` 的最大值，剪切列取局部 XY 合量的最大值。指部 0.833 s 的拇指点 #136 上，Newton 与 TacSL 的深度同为 0.892 mm，局部力却分别为 (0.024, −0.006, −0.157) N 和 (−0.160, −0.009, −0.013) N。TacSL 将物面载荷投影到触点系，斜向接触时 XY 分量会包含法向载荷的投影。Genesis 与默认 Newton 在双方均接通且力幅都超过 5 mN 时，力方向差中位数为指部 84.4°（676 个样本）、掌面 6.0°（420 个样本）。要判断哪种力更接近真实 Flex2，需要实物逐点载荷、有效面积和切向轴标定。[同点力矢量图](outputs/comparison/benchmark/force-field.png) · [Genesis 指部力](outputs/comparison/genesis-paper/fingers.npz) · [Genesis 掌面力](outputs/comparison/genesis-paper/palm.npz)

## 4. GPU 延迟、吞吐与显存

全部本机计时使用 **NVIDIA RTX PRO 4500 Blackwell Server Edition**。一“手次”表示更新一只手的全部 312 点。同步延迟是一次批更新加 GPU 同步的耗时。吞吐取连续提交多次更新、组末同步后的中位耗时换算。本机计时均排除物理积分、渲染、策略推理和向 CPU 导出数组。本节的论文对照使用作者报告的环境步/秒。

### 相同深度与开关输出，计入碰撞检测要多久

掌面场景。单手固定在 1.00 s 的峰值覆盖帧，256 手循环覆盖该段轨迹的不同姿态。每项取 25 次单批同步测量的中位数。Newton 计算球与各皮肤模块的相交，Genesis 使用原生刚体碰撞检测和传感器管理器。两边更新相同的深度与开关。[单手原始计时](outputs/comparison/aligned-probes/timing-1.json) · [256 手原始计时](outputs/comparison/aligned-probes/timing-256.json)

| 每批手数 | Newton 检测＋读出（ms） | Genesis 检测＋读出（ms） | Genesis / Newton | Newton 已知候选后读出（ms） | Genesis 已知候选后读出（ms） |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.187** | 1.859 | 9.9× | 0.027 | 1.586 |
| 256 | **0.195** | 3.248 | 16.7× | 0.027 | 1.578 |

同一掌面回放扩展到 16,384 手时，按环境轮换 105 帧姿态。为比较大批量下的增长趋势，下面三档统一把 Genesis 每环境的刚体接触容量设为 64，这段轨迹实测最多用到 51。接触容量计的是碰撞记录，每只手的触觉布局始终为 15 个模块、312 点。各格为 25 次同步测量的中位数，单位为 ms/批。[本机扩展实验 CSV](outputs/comparison/genesis-scaling/performance.csv) · [最大批量逐项记录](outputs/comparison/genesis-scaling/cap-64/timing-16384.json)

| 每批手数 | Newton 检测＋读出 | Genesis 检测＋读出 | Newton 已知候选后读出 | Genesis 已知候选后读出 |
|---:|---:|---:|---:|---:|
| 4,096 | 0.279 | 4.807 | 0.042 | 1.600 |
| 8,192 | 0.526 | 5.140 | 0.058 | 1.687 |
| 16,384 | **0.986** | **6.927** | 0.089 | 2.344 |

从 4,096 到 16,384 手，检测加读出的批延迟分别增至 Newton 的 3.53 倍和 Genesis 的 1.44 倍。Genesis 在这段区间随批量增长得更慢，最大批量下 Newton 的批延迟仍约为 Genesis 的 1/7。该批逐点核对了 5,111,808 个读数，开关分歧为零，最大深度差为 0.000034 mm。这里比较的是 Newton 专门实现的球与皮肤相交检测和 Genesis 原生刚体碰撞检测，双方都输出深度与开关。[本机扩展实验记录](outputs/comparison/genesis-scaling/cap-64/timing-16384.json)

### 默认点探针、TacMap、TacSL 随并行数如何变化

指部场景，PyTorch 2.11.0+cu130，各方法在独立进程中更新相同批次。表中为 **ms/批**，取 15 次同步测量的中位数。Newton 两条路径都输出深度、开关和三轴力。TacMap 计 CPD 深度，TacSL 计 SDF 与局部力，两者的接触开关在信号分析阶段离线生成。[各批量性能 CSV](outputs/comparison/benchmark/performance.csv) · [计时与抽查明细](outputs/comparison/benchmark/measurements.json)

| 每批手数 | Newton 解析球 | Newton 三角球 | TacMap 同一三角球 | TacSL 解析球 |
|---:|---:|---:|---:|---:|
| 1 | 0.038 | 1.109 | 1.095 | 7.529 |
| 16 | 0.038 | 1.751 | 1.622 | 7.800 |
| 64 | 0.037 | 1.971 | 1.434 | 7.469 |
| 256 | 0.040 | 3.424 | 1.688 | 7.519 |
| 1024 | 0.050 | 11.231 | 1.450 | 7.558 |
| 4096 | 0.169 | 41.800 | 1.459 | 7.675 |

| 路径 | 1024 手吞吐（手次/s） | 4096 手吞吐（手次/s） | 4096 手增量显存（MiB） |
|---|---:|---:|---:|
| Newton 解析球 | 32,547,052 | 31,116,752 | 96 |
| Newton 三角球 | 91,407 | 98,079 | 96 |
| TacMap 三角球 | 712,498 | 2,843,771 | 34 |
| TacSL 解析球 | 135,739 | 534,574 | 114 |

解析球允许 Newton 以一个 Warp 核完成所有点的计算。换为同一个 81,920 面的三角球后，Newton 逐点找最近面、判断内外并算力。此时 4096 手的 TacMap 方向深度吞吐约为网格 Newton 的 **29.0 倍**。因此比较一般网格目标时，应使用三角球一列。吞吐按 9 组连续更新统计；显存为驱动报告的稳态进程驻留量减去共用输入就绪后的基线，4096 手的共同基线为 328 MiB。[吞吐、延迟与显存图](outputs/comparison/benchmark/performance.png)

同一指部回放的独立大批量复测如下，单位为 ms/批。4,096 到 16,384 手之间，Newton 三角球的摊销吞吐从 9.80 万变为 9.95 万手次/s，已经接近平台，批量增加四倍时延迟也近乎增加四倍。TacMap 的同步延迟从 1.467 增至 4.302 ms，TacSL 从 7.733 增至 8.301 ms。4096 手的单次更新中，GPU 分析器分别记录到 Newton 解析球 1 个核、Newton 三角球 1 个核、TacMap 31 个核、TacSL 581 个核。两种 Newton 路径启动数相同，网格查询使核执行时间从约 0.13 增至 41.62 ms。该配置下，增加的成本主要在逐点网格计算。[本机扩展实验 CSV](outputs/comparison/scaling-16384/performance.csv) · [4096 手 GPU 记录](outputs/comparison/scaling-16384/dispatch-profile-4096.json)

| 每批手数 | Newton 解析球 | Newton 三角球 | TacMap 同一三角球 | TacSL 解析球 |
|---:|---:|---:|---:|---:|
| 4,096 | 0.171 | 41.834 | 1.467 | 7.733 |
| 8,192 | 0.300 | 82.706 | 2.380 | 7.750 |
| 16,384 | 0.557 | 164.681 | 4.302 | 8.301 |

### 原生 Genesis 力场与 Newton 默认读出各需多久

指部场景，两边均从姿态与碰撞候选已就绪时计时。Newton 更新位置、间隙、深度、开关和三轴力，Genesis 管理器更新深度、三轴力与三轴力矩。下表给出三次环境对照，各格为 **Newton / Genesis** 的同步延迟中位数。这组结果与上面的有限半径深度／开关计时对应不同输出和起点。[三组版本与吞吐明细](outputs/comparison/genesis-paper/version-comparison.json)

| Genesis 版本与运行环境 | 单手（ms） | 256 手（ms） |
|---|---:|---:|
| PyPI 1.4.1，原测试环境，PyTorch 2.11 | 0.0380 / 1.474 | 0.0407 / 1.493 |
| 论文源码，锁定环境，PyTorch 2.14 | 0.0383 / 1.532 | 0.0402 / 1.520 |
| PyPI 1.4.1，同一锁定环境，PyTorch 2.14 | 0.0381 / 1.534 | 0.0408 / 1.522 |

原测试环境下连续更新，单手吞吐为 Newton 31,538、Genesis 689 手次/s；256 手分别为 7,950,567、173,013 手次/s。该组中两边计算的通道数量不同，倍率描述这里的具体实现。[单手记录](outputs/comparison/genesis/timing-1.json) · [256 手记录](outputs/comparison/genesis/timing-256.json)

### Tactile Genesis 原文中的 3 倍和 20 倍如何解释

项目页将作者测得的 Genesis 吞吐与 TacSL、TacMap 各自论文报告的吞吐放在一起。下表按**每秒完成的环境步数**列出同一批量下的数值。项目页的静态原图和交互图使用了不同的 Genesis 数值，因此各自列出，倍率均用同一来源的分子、分母计算。交互图的 TacSL 数据来自 RTX 5090。[项目页与图注](https://neuroagents-lab.github.io/tactile-genesis/) · [静态原图 b、d](https://neuroagents-lab.github.io/tactile-genesis/static/images/comparison-full.png) · [交互图数据](https://neuroagents-lab.github.io/tactile-genesis/static/data/comparison.json) · [交互图配置](https://neuroagents-lab.github.io/tactile-genesis/static/js/charts.js)

| 对照与配置 | 环境数 | 对照吞吐 | Genesis 静态图吞吐 | 静态图倍率 | Genesis 交互数据吞吐 | 交互数据倍率 |
|---|---:|---:|---:|---:|---:|---:|
| TacSL，10×10 触点力场 | 4,096 | 452,372 | 1,381,328 | **3.05×** | 6,202,969 | 13.71× |
| TacSL，100×100 触点力场 | 4,096 | 103,493 | 135,148 | **1.31×** | 317,041 | **3.06×** |
| TacMap，5 个传感器，每个超过 1,000 点 | 512 | 1,600 | 30,919 | **19.32×** | 142,260 | 88.91× |
| TacMap，同上 | 1,024 | 2,000 | 53,658 | **26.83×** | 233,341 | 116.67× |

**Genesis 相对 TacSL 的吞吐优势随触点密度和批量变化。** 在静态图的 100×100 力场上，环境数从 1,024 增至 4,096，Genesis 从 114,957 增至 135,148 环境步/s（+18%），TacSL 从 65,213 增至 103,493（+59%）。这段区间 Genesis 的绝对吞吐更高，TacSL 的吞吐增长更快。Genesis 按环境和传感器从碰撞记录筛选候选几何，再并行计算触点深度和力场，这可以减少稀疏接触时的重复查询。TacSL 也在 GPU 上并行生成力场。跨论文取数没有控制硬件、场景和基础物理步成本，无法据此分配各项优化对倍率的贡献。[静态原图 b](https://neuroagents-lab.github.io/tactile-genesis/static/images/comparison-full.png) · [Genesis 触觉源码](https://anonymous.4open.science/r/icra-tactile-genesis/Genesis/genesis/engine/sensors/kinematic_tactile.py) · [TacSL 表 II 与计时说明](https://arxiv.org/html/2408.06506v2#S6.SS1)

**TacMap 的对照计入 Isaac Lab 整体步进。** TacMap 随物理步同步传感器和物体位姿，再用 GPU 射线生成方向穿入深度图。在 1,024 个环境下，Genesis 作者从 TacMap 图 6 读取的总吞吐约为关闭触觉 9,800、开启五个传感器 2,000 环境步/s。Genesis 静态图开启传感器的 53,658 环境步/s 即使与前者比较，仍相差约 5.5 倍。因此 26.83 倍描述的是两套运行配置的整体差距，无法直接换算为一次深度查询的加速比。项目页还概括为每环境显存约为 TacMap 的 1/7。若关心 1,024 环境实际用量，静态图标注的两组显存为 6,992 和 37,800 MB，在该点相差 5.41 倍。[TacMap 图 6 与计时定义](https://arxiv.org/html/2602.21625v1#S5.SS3) · [作者转录的基线数据](https://anonymous.4open.science/r/icra-tactile-genesis/tactile_genesis/data/sensor_benchmarks/tacmap_benchmark.csv) · [静态原图 d](https://neuroagents-lab.github.io/tactile-genesis/static/images/comparison-full.png)

**与本机 Flex2 对照的关系。** 指部实验给定同一轨迹和每手 312 个触点，只计更新触觉读数。在这个范围内，4,096 手时 TacMap 对三角球求方向深度用 1.459 ms，Newton 对同一网格求最近面、判断内外并计算三轴力用 41.800 ms。要判断同一种触觉输出在两个引擎上的成本，掌面的有限半径对照提供了更直接的证据，那里同时对齐了接触条件、探针半径、深度与开关。[指部逐方法计时](outputs/comparison/benchmark/performance.csv) · [掌面探针对齐结果](outputs/comparison/aligned-probes/palm.json)

## 5. 版本、验证范围与方法选择

**论文版与发行版。** 论文快照以 Genesis World 1.4.1 的 `a68b97b9` 为基础。运动学触觉、探针、共享查询及传感器管理器的源码哈希一致。在两段 Flex2 clean 回放上，论文版、原 PyPI 环境、同锁定环境的 PyPI 版，逐点深度差、力分量差和开关不一致数均为零。版本差异在单独的随机漂移复位检查中可见，四环境初值为 `[1,2,3,4]`，复位索引 1、3 后，论文版得到 `[1,0,3,0]`，发行版为 `[1,2,3,4]`。论文版的 Allegro 抓取任务也完成过复位和 3 个动作步的运行检查。当前已清理论文仓库和专用环境，实验数组、运行日志、源码及归档哈希均保存在本项目。[版本核对](outputs/comparison/genesis-paper/version-comparison.json) · [漂移复位](outputs/comparison/genesis-paper/drift-reset.json) · [Allegro 检查日志](outputs/comparison/genesis-paper/upstream-grasp.log) · [快照下载与校验](outputs/comparison/genesis-paper/snapshot.json)

**受控扫描与早期录像。** 默认探针通过球形压头（半径 6 mm）逐点按压、滑动和释放检查，312/312 点、10,608 帧。箱形网格（8 × 8 × 12 mm）在 15 个模块各选一个中心点，15/15 通过、510 帧。目标点压入 1.5 mm，横移 2 mm，60 Hz 采样。早期 OVRTX 录像中，指部／掌面峰值为 0.89302／0.64867 mm；后续为取得刚体瞬时速度重新录制，形成本文的配对输入 0.89236／0.65138 mm。同一球位各方法的横向比较始终使用同一份记录。[球扫描](outputs/scan.json) · [箱扫描](outputs/mesh/scan.json) · [早期录像参数](outputs/ovrtx/render.json) · [配对录像参数](outputs/comparison/render.json)

**上游手模型验证。** 上游 Flex2 工程还单独比较过驱动和求解器。八个腱驱关节相对官方仿真手势的角度 RMSE，VBD＋鲍登补偿为 0.653°，XPBD＋补偿为 1.841°，VBD 关闭补偿为 3.513°，移除腱与耦合传力为 29.487°。官方抓球会逐步重写关节和球位姿，相同闭合命令下 Newton 与官方抓握关节 RMSE 为 17.176°。这些量衡量手部运动；本文采用相同姿态回放来隔离触觉方法差异。[上游设置与验证](../flex2_tendon_newton/README.md)

**胶层标记的实物误差与策略吞吐。** Tactile Genesis 项目页报告，胶层标记对实物 GelSight 的相对 RMSE，膨胀／剪切分别为 Genesis 0.329／0.174、FOTS 0.514／0.210、HydroShear 0.403／0.217。作者另报 1024 环境下其五阵列、100 点策略吞吐为 HydroShear 单阵列、63 点的 1.6 倍。本机 Flex2 使用 312 点，尚缺少 Newton 的实物标记位移误差。[作者的比较与实物指标](https://neuroagents-lab.github.io/tactile-genesis/)

| 需要回答的问题 | 本机证据支持的选择或判断 |
|---|---|
| 球接触了手上哪些区域，能否得到 Genesis 定义的深度？ | Newton 有限半径探针在两种球位复现了 Genesis 的深度和开关。包含接触检测时，单手实测 0.187 ms。更换物体几何后需要重新验证模块接触与距离查询。 |
| 是否要同时取得低开销几何读数和逐点力估计？ | Newton 默认解析球可同时输出深度、开关与力。其方向筛选会减少斜向触点，力幅取决于项目设定的刚度、阻尼与摩擦。 |
| 是否关注复杂网格沿传感器方向的穿入？ | TacMap 直接给出方向深度，同网格大批量查询效率高。近切向时，射线距离可远大于径向压入。 |
| 是否要研究力方向、扭转或软胶成像？ | 本机 TacSL 对照可检查力的投影，Genesis 原生力场可表达力矩。本项目的 Newton 已验证到点力估计和几何深度；真实剪切、扭转及胶层标记位移仍缺少 Flex2 实物对照。 |

## 6. 数据、可视化与复现

| 要查看的内容 | 入口 |
|---|---|
| 带速度的同帧原始输入与三种读数 | [指部原始](outputs/comparison/fingers/grasp.npz) · [掌面原始](outputs/comparison/palm/grasp.npz) · [指部配对](outputs/comparison/fingers/paired.npz) · [掌面配对](outputs/comparison/palm/paired.npz) · [逐模块 CSV](outputs/comparison/modules.csv) |
| Newton 与 Genesis 的有限半径读数和实时复核 | [面积权重](outputs/comparison/aligned-probes/coverage.json) · [掌面逐帧](outputs/comparison/aligned-probes/palm.npz) · [指部逐帧](outputs/comparison/aligned-probes/fingers.npz) · [新抓球原始记录](outputs/comparison/aligned-probes/live-palm/grasp.npz) |
| 无需运行仿真即可查看的图与视频 | [三方法 OVRTX 对比 MP4](outputs/comparison/flex2-methods.mp4) · [默认 Newton 抓球 MP4](outputs/ovrtx/flex2-tactile.mp4) · [浏览器交互回放](outputs/flex2-grasp.html) · [两场景时间曲线](outputs/comparison/time-series.png) · [有限半径覆盖图](outputs/comparison/aligned-probes/palm-comparison.png) |

第 4 节的大批量结果已列入本文。扩展实验的逐次计时和 GPU 分析记录保存在本机工作区的 `outputs/comparison/genesis-scaling/` 和 `outputs/comparison/scaling-16384/`，这两个目录由 Git 忽略。

原始 NPZ 的 `t_s` 给出秒，`depth_m`、`contact`、`force_local_N` 是默认 Newton 的米制深度、开关及局部三轴力。`--finite-probes` 另写 `probe_depth_m` 和 `probe_contact`。`--record-motion` 保存 `body_pose_xyzw` 和 `body_twist_com` 供跨方法回放。`hydro_module_world_N` 则是最近物理子步的模块世界系合力。逐点数组前两维为帧和触点；模块编号和点顺序可用 `module_id`、`module_names` 和 `local_m` 核对。[记录器与字段](run.py)

在本机项目目录执行以下命令可重新采一段同时含两种 Newton 读数的掌面抓球。示例使用独立输出目录，便于与留存的原始配对数据比对。

```bash
cd /home/horde/Project/newton-hand-tendon-lab/dexhand-newton-tactile
PY=../../IsaacLab/.venv/bin/python
"$PY" -m unittest test_tactile
"$PY" run.py grasp --finite-probes --record-motion --frames 105 \
  --center 0.0463 0.017 0.290 --out outputs/recheck-palm
```

用已有记录可运行 `plot_sphere_probes.py`、`plot_benchmark.py` 重绘对照图。`compare_methods.py` 读取已保存的两段含速度轨迹计算 TacMap／TacSL 对照，`benchmark_methods.py` 测量六种并行规模。Genesis 发行版复测入口为 `compare_genesis.py`，依赖可导入 Genesis 1.4.1、Newton 和 GPU PyTorch 的环境。论文版的 `compare_sphere_probes.py` 会核对源码路径；重新运行它时，需按留存哈希恢复同级 `tactile-genesis` 快照与锁定环境。读取本报告的数据或重绘已有图，只需本项目相应的本地依赖。[三方法回放](compare_methods.py) · [GPU 基准](benchmark_methods.py) · [Genesis 发行版与论文版力场回放](compare_genesis.py) · [有限半径双引擎回放](compare_sphere_probes.py) · [环境与运行说明](README.md)
