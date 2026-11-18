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
