# Shadow Hand 和 Flex2 的原生腕指耦合

两个手模在同一版 Newton 上用 `ModelBuilder.add_tendon` 创建四指的八条屈伸腱。路径顺序为**前臂固定收线端 → 腕部 PINHOLE → 掌部 PINHOLE → 指根 PINHOLE → 手指导向点 → 末节锚点**。腕部和掌部穿线孔带偏轴局部坐标。腕转动时，求解器由当前刚体位姿更新绳段方向、长度和转折角。指根孔沿近节关节轴布置，使经过该轴的相邻绳段免于被近节旋转引起的长弦变化消耗收线量。伸肌在两个被动指关节处继续经过独立的动态圆形 ROLLER，以保持大角度屈曲时的伸展力臂。

刚体反力由 SolverXPBD / SolverVBD 的原生 tendon 约束产生。两个手模都保留腕部、拇指和近侧关节的原有位置驱动。四指的近间节和远间节共八个关节没有位置刚度。Flex2 的新分支以空间腱控制这八个关节，旧 Bowden 分支的柔性差动腱和广义力补偿仍可通过 `--drive bowden` 使用。原生分支的 Flex2 收线量由两节目标弯曲角之和乘半径计算，并受行程限幅约束。此映射用于命令收线端，实际关节角由动力学求解。

穿线孔用当前转折角 `θ` 和 `μ` 限定相邻段的张力比。默认 `μ=0.12`，总串联柔顺度 `0.006 m/N`，中立预张力设定约 `0.25 N`。几何力臂通过 `-∂L/∂q` 检查。有摩擦时各段张力可以不同，实际腕部力矩取决于各段沿各自方向产生的反力。这里的孔位、摩擦、柔顺度和收线量属于实验建模参数。万向节用偏轴孔位随两轴腕姿运动来表达；这个接口中的 PINHOLE 是零半径约束点，不能给出真实球面的移动切点。手指端采用 Newton 支持的圆形 ROLLER。详见 [Newton 路由腱文档](https://newton-physics.github.io/newton/stable/tendons.html)。

## 运行

**Shadow Hand。** 四秒一轮腕摆并显示真实求解路径，`--seconds 0` 持续循环。去掉 `--wrist-sweep` 后，使用原有开合指令和新的前臂收线端。

```bash
cd shadow_hand_tendon_newton
bash run_ovrtx.sh --solver xpbd --transmission native --wrist-routing pinhole \
  --wrist-sweep --viewer --seconds 0
```

**Xynova Flex2。** 去掉 `--wrist-sweep` 后，使用现有官方手势命令驱动原生空间腱。

```bash
cd flex2_tendon_newton
bash run.sh --solver xpbd --drive native --wrist-sweep --viewer --seconds 0
```

两条命令都可以切换 `--solver vbd`。橙线是 Newton 的实际腱路径，包含当前激活的指关节绕行弧段。腕摆命令锁定收线端并保持直接驱动的手指关节在张开目标。默认腕摆步长为 `1/480 s`。手内自碰撞默认开启。运行记录中的 `self_collision_pair_count` 是候选形状对数，`self_contacts` 记录每帧接触点数及发生接触的刚体对。加 `--no-self-collision` 可关闭手内接触。

## 复核

几何检验固定收线端和手指姿态，分别扫描两个腕角，计算前臂收线端到掌部孔的长度、腕部转折角和几何力臂。动力学检验在 XPBD 和 VBD 中施加同一组腕关节目标，比较有腱和无腱时的被动指节运动。腕角跟踪差异与无腱时的被动运动单独记录。Shadow Hand 的无腱开关为 `--disable-tendons`，Flex2 为 `--drive none`。两种求解器也运行了 Shadow Hand 的 7 秒开合和 Flex2 官方手势命令的前 8 秒。轨迹只记录固定前臂台架、自由空间中的仿真结果。

几何扫描的最大包角变化为 Shadow Hand `12.88°`、Flex2 `40.19°`，最大几何力臂变化分别为 `8.70 mm/rad` 和 `11.92 mm/rad`。锁线腕摆中，最大被动关节行程按 XPBD / VBD 顺序为 Shadow Hand `19.4° / 27.2°`、Flex2 `42.3° / 40.9°`。Shadow Hand 的 VBD 无腱对照也出现了 `51.8°` 的被动行程。Flex2 的 XPBD 有腱与无腱腕角跟踪最多相差 `5.65°`。数值报告同时保留这两项对照和随腕摆变化的张力。

数值报告（`outputs/validation.json`） · 长度、包角、力臂及被动指节曲线（`outputs/wrist_coupling.png`） · Shadow Hand OVRTX 视频（`outputs/shadow_wrist_sweep.mp4`） · Flex2 OVRTX 视频（`outputs/flex2_wrist_sweep.mp4`）

在工作区运行 `bash wrist_tendon_lab/verify.sh` 可重跑这些数值对照并生成曲线。以上腕指耦合基线和视频使用关闭自碰撞的配置。

## Flex2 腱驱原理演示

从仓库根目录依次运行以下命令。捕获脚本复用当前 Flex2 的 `Simulation`，将 Newton 刚体位姿和原生腱路径交给 OVStage 和 OVRTX。画面上的数值、曲线与关键点来自同一帧仿真采样。合成默认使用 Noto Sans CJK，也可指定 `--font` 与 `--bold-font`。视频输出到 `wrist_tendon_lab/outputs/tendon_principle/`。

```bash
for scene in actuation sweep contact; do
  .venv/bin/python wrist_tendon_lab/capture_principle.py "$scene" || exit
done
.venv/bin/python wrist_tendon_lab/compose_principle.py
```

主动收线片段复用 Flex2 手势按钮的关节目标和平滑切换。锁线摆腕片段固定腱的收线端，只改变两轴腕姿。接触片段使用当前固定球与 Tacta 皮层的 Hydroelastic 接触。演示默认采用 VBD、零重力和手内自碰撞。只录前两段时，为合成脚本加 `--without-contact`。

金线标记食指屈肌腱，其余腱线以青色显示。导向孔合力由孔前、孔后两段的张力矢量相加得到。几何力臂 `−∂L/∂q` 来自一次一轴的腕角扫描，收线端和其余关节在扫描时保持固定。`flex2_tendon_principle_telemetry.json` 保存采样的位移、几何、张力、指节角和接触指标。

## 通用单指机构演示

`single_finger_demo.py` 建立一个固定前臂、单轴手腕和三节可动指骨的独立模型。腕轴使用位置驱动，MCP、PIP、DIP 由两条原生拮抗腱驱动。前臂虚拟收线端沿轴向移动，腕孔和掌孔使用 `PINHOLE`，两者跟随腕掌刚体。每条腱沿指节偏置导向并锚定于末节。

```bash
.venv/bin/python wrist_tendon_lab/single_finger_demo.py
```

脚本用 SolverXPBD 录制各 4 秒的主动收线与锁线摆腕，输出 `wrist_tendon_lab/outputs/single_finger_demo.json`。记录了装配状态下的导向点、两侧张力、绕行转折角、瞬时几何力臂及三指节角。导向孔合力按孔两侧的张力方向推算。模型为零重力台架实验，聚焦传动和腕指耦合。

## Shadow Hand 与 Flex2 的参数放大试验

从仓库根目录运行。`tendon_experiments.py` 复用两只手的实际模型。零重力台架关闭手内碰撞以隔离变量，单独的 SDF 试验在固定姿态移动探针。各组参数用于放大可观测差异，供方案比较。重放 Shadow 抓握时，`--history` 指向先前录制的 `cylinder_wrist_5mm/vbd_bowden_on_hydro.json`，下方给出本工作区的路径。

```bash
for hand in shadow flex2; do
  for section in native bowden released loaded hydro; do
    .venv/bin/python wrist_tendon_lab/tendon_experiments.py "$hand" "$section" || exit
  done
done
.venv/bin/python wrist_tendon_lab/report_tendon_study.py

for hand in shadow flex2; do
  .venv/bin/python wrist_tendon_lab/render_tendon_study.py "$hand" || exit
  .venv/bin/python wrist_tendon_lab/render_tendon_study.py "$hand" --loaded-only || exit
  .venv/bin/python wrist_tendon_lab/compose_tendon_study.py "$hand" || exit
  .venv/bin/python wrist_tendon_lab/render_probe_study.py "$hand" || exit
done

.venv/bin/python wrist_tendon_lab/grasp_contact_study.py flex2 simulate
.venv/bin/python wrist_tendon_lab/grasp_contact_study.py shadow replay-shadow \
  --history /home/horde/Project/shadow_hand_tendon_newton/outputs/cylinder_wrist_5mm/vbd_bowden_on_hydro.json
for hand in shadow flex2; do
  .venv/bin/python wrist_tendon_lab/grasp_contact_study.py "$hand" render || exit
done
```

结果位于 `outputs/parameter_study/`。`comparison.json` 为参数对照报告，两段 `*_ovrtx.mp4` 以同一顺序展示六项试验。抓握数据及渲染帧位于 `raw/{shadow,flex2}/grasp_contact.json` 和同目录的 `grasp/`。探针数据及渲染帧位于同一手模目录的 `probe_sweep.json` 和 `probe/`。

本机另有离线交互汇报 `outputs/parameter_study/index.html`。接触面页默认展示手对固定物体的闭合与松开。OVRTX 画面叠加同一姿态的 Newton Hydroelastic 三角片，游标同步分指面积和曲线标记。切换「固定手姿的探针试验」可比较两档 SDF。

抓握页的 Flex2 球心固定在世界坐标 `(45, 28, 322)` mm，四指屈曲目标取官方抓握参考的 `1.22` 倍。Shadow 复用此前将圆柱向手腕移动 5 mm 后验证过的 VBD/Bowden 动力学轨迹，含指尖刚体支撑，并在原轨迹姿态上重算 Hydroelastic 面片和静态合力。两条合力曲线都只统计 Hydroelastic 分量。

- **松弛**。保持 24 mm 收线指令，在每条空间腱的第一段增加 0、7、14 mm 自由长度，以食指屈肌腱孔后张力首次超过 0.015 N 定义起拉。原生求解器记录非负张力。
- **欠驱动**。对照自由弯曲和 10° PIP 等效机械止挡，并在止挡条件下给 DIP 加同一反向弹簧，比较 0.06 N 和 3 N 的绳段张力上限。核对 `τ = RᵀT`、独立路长差分和逐关节的力矩上界。Shadow 使用 XPBD，Flex2 使用 VBD 与细步长。该试验展示止挡后的自适应传动，接触面积由独立探针试验测量。
- **Bowden**。固定手指角度，按导向处输绳方向分别验证正反滑动的张力比，并检查黏着区间和入口循环功。单独对比回差后的入口行程与含 Dahl 摩擦的电机驱动力。参见[双向腱绳传动与锁指复核](BOWDEN.md)。
- **接口**。`experiment_control.py` 按关节名称选择位置目标坐标槽和力矩 DOF 槽。原生腱采用毫米行程输入。记录两只手的索引和由自由关节、铰链组成的异构索引测试。
- **接触面**。Shadow 使用原指尖封闭面，Flex2 使用 Tacta 皮层。对同一压入位置比较 SDF 分辨率、原生负分离度三角片面积及接触缩减。角窗按同尺度投影完整三角补片；记录数量指接触管线输出行数。XPBD/VBD 的手模管线用显式接触力求值器累加 Hydroelastic 载荷。
- **腕指耦合**。余绳 30 mm 放松对照与 0、0.8、3 N 锁线预紧使用同一双轴腕角命令。寄生力矩由实际绳段张力及其对腕轴下游子树截面的力矩重建。输出同时记录关节跟踪误差和零收线行程下的食指中节摆幅。

比较基线为此前的关节位置驱动与 mimic 配置。Flex2 的既有 Isaac Sim、Isaac Lab 录制及其使用的控制函数见 [Flex2 复现说明](../flex2_tendon_newton/README.md)。本次比较关注所建模型的传动现象和观测量。PhysX SDK 提供空间腱，Newton 中空间路由与自定义 Bowden 模式的参数和求解路径见代码。 [PhysX Tendon Dynamics](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_downloads/8dfa0dc4fd04a98c3c836b4564801277/SDK_Tendon_Dynamics.pdf) · [Newton 路由腱](https://newton-physics.github.io/newton/stable/tendons.html)
