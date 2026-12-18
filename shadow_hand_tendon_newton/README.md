# Shadow Hand：Newton 腱驱动、Hydroelastic 接触与鲍登补偿

使用 Isaac Sim / Isaac Lab 的官方 Shadow Hand MultiPhysics USD 资产，在独立的官方 Newton 仓库上运行 `SolverXPBD` 或 `SolverVBD`。本目录不修改 Isaac Lab、原始 USD 或 `newton_f` 的 H2 分支。资产来源、原始文件哈希和运行版本见 `provenance.json`。

## 直接运行

在有图形桌面的终端中执行：

```bash
cd shadow_hand_tendon_newton
bash run.sh --solver xpbd --viewer --seconds 0
# 换成 VBD，模型和控制轨迹相同
bash run.sh --solver vbd --viewer --seconds 0
```

`--seconds 0` 一直运行到关窗；不添加 `--video` 就不录视频。界面侧栏取消 `Periodic close / open`，即可实时拖动 `Closure`：0 张开，1 握拳；手动命令按最大 0.8/s 平滑变化。暂停时先恢复运行才能看到控制变化。橙色线显示求解器实际使用的腱切线和导轮包角。

默认每 7 秒模拟时间重复一次：张开 0.5 秒、平滑握拳 2 秒、保持 1 秒、松开 2 秒、张开保持 1.5 秒。实际播放速度取决于 GPU 和求解参数，不保证达到实时速率。

默认使用 仓库根目录的 `.venv/bin/python`，即官方开源 Newton 的独立环境；可通过 `NEWTON_PYTHON` 指定其他已有兼容环境，不使用 `newton_f` 的 Python。

## OVLibraries / OVRTX 实时渲染

已接入系统安装的 **OVRTX 0.7 + OVStage 0.4**，通过官方 Newton `ViewerRTX` 显示同一套物理状态。实时渲染路径为 `SolverXPBD / SolverVBD → OVStage → OVRTX → 窗口 / 视频`，不需要启动 Isaac Sim / Kit。

```bash
cd shadow_hand_tendon_newton
# 持续 RTX 可视化，不录视频
bash run_ovrtx.sh --solver xpbd --viewer --seconds 0
# 同样的 RTX 渲染，使用 VBD 物理
bash run_ovrtx.sh --solver vbd --viewer --seconds 0
# 真正移除腱的 RTX 对照
bash run_ovrtx.sh --solver xpbd --viewer --seconds 0 --disable-tendons
```

RTX 窗口也保留 `Periodic close / open` 与 `Closure` 控件。3D 图像由 OVRTX 生成；窗口中的 OpenGL 仅用于显示已渲染的图像和界面。无桌面时省略 `--viewer` 并指定视频文件：

```bash
bash run_ovrtx.sh --solver xpbd --seconds 7 \
  --video outputs/shadow_hand_xpbd_ovrtx.mp4
bash run_ovrtx.sh --solver vbd --seconds 7 \
  --video outputs/shadow_hand_vbd_ovrtx.mp4
bash run_ovrtx.sh --solver xpbd --seconds 7 --disable-tendons \
  --video outputs/shadow_hand_xpbd_no_tendons_ovrtx.mp4
```

`run_ovrtx.sh` 等同于 `run.sh --renderer ovrtx`；原 `run.sh` 默认仍为 OpenGL。RTX 和 GL 使用同样的子步、求解器、控制目标及真实腱路由。RTX 使用同步帧提交，录制的图像对应当前物理状态。`--rtx-warmup 4` 只预热渲染，不推进物理；`--width 1120 --height 800` 控制分辨率，`--rtx-environment studio` 控制灯光预设（可选 `default`、`studio`、`none`）。首轮着色器编译可能需要几分钟；缓存位于 `.runtime/xdg_cache`（已有 `XDG_CACHE_HOME` 时尊重该设置）。

系统库从 `/usr/local/lib/python3.12/dist-packages` 单独载入，物理保留 Newton 环境中的 Warp 1.19；可用 `OVLIBRARIES_PATH` 指定包含 `ovrtx/` 和 `ovstage/` 的安装目录。`rtx_backend.py` 对系统 OVStage 0.4 的类型化 Token 做兼容转换，未修改 Newton 仓库。RTX 运行记录使用 `_ovrtx.json` 后缀，包含实际载入的库路径和版本；视频运行会额外保存张开、握拳和回张 PNG。

已实测上述三份 RTX 视频，各 210 帧 / 7 秒 / 1120×800，关节轨迹与对应 OpenGL 运行逐帧一致；当前桌面的 RTX 窗口和控制面板也已启动验证。运行 `../.venv/bin/python validate_ovrtx.py` 可复查视频、腱驱动与去腱结果，详细结果见 `outputs/ovrtx_validation.json`。当前系统 SDK 会打印默认日志路径不可写及 carb 清理提示；上述运行均正常退出，渲染与帧读取成功。

## 建模和控制

- 保留 24 个原始关节自由度。前臂固定在台架上，两个腕部关节仍为动态关节，以零位置为目标。
- 保留 16 个原始直接关节的位置驱动：腕部 2 个、四指根部和展收共 9 个、拇指 5 个。
- 四指的 `FF/MF/RF/LF J2、J1` 共 8 个中节和末节关节的位置刚度严格为 **0**，只保留微小速度阻尼，关闭原有 MuJoCo 传动导入，也没有 mimic 等式来强制指节比例。
- 用 `ModelBuilder.add_tendon` 为每根手指建立屈肌腱、伸肌腱各一条，共 **8 条无质量原生腱**。屈肌经过 PINHOLE，伸肌经过关节处的动态 ROLLER，避免大角度时直线腱力臂反向。导轮摩擦系数为 0。
- 原生 API 尚无标准的收线控制输入，因此用随近节运动的虚拟运动学端点模拟收线：握拳时屈肌收线、伸肌放线；松开时反向。没有逐帧重置腱材料状态，没有给这 8 个被动关节写入有效的位置驱动力，也没有用 FK 覆盖仿真状态。
- 这是**混合驱动**：四指中末节由腱传力，根部和拇指由直接关节位置驱动。不是整只手所有关节均为腱驱动。

路由、8 mm 偏置、24 mm 虚拟收线行程和材料顺应性为实验参数，不是实际 Shadow Hand 机构的标定数据。虚拟收线端代表外部理想执行机构，不包含电机、卷筒动力学及其完整反作用。默认零重力，并按 Shadow Hand USD 简化碰撞体和资产过滤规则启用手内刚体接触。加 `--no-self-collision` 可关闭手内接触。`--contact hydro` 另外启用手与测试物体之间的接触。

## 原生空间腱与腕指耦合

使用 `--transmission native --wrist-routing pinhole` 启用前臂固定收线端和腕部偏轴穿线孔。加 `--wrist-sweep` 可在自由空间锁定收线端，只让两轴腕关节摆动。运行方法、参数和与 Flex2 的对照见 [腕指耦合说明](../wrist_tendon_lab/README.md)。

## Hydroelastic 面接触 + 鲍登补偿 + OVRTX

```bash
cd shadow_hand_tendon_newton
# VBD、Hydroelastic、鲍登补偿开启，持续 RTX 显示；不录视频
bash run_contact_bowden.sh --viewer --seconds 0 --show-contact-surface
# 关闭补偿，比较传动损失
bash run_contact_bowden.sh --viewer --seconds 0 --bowden-compensation off
# 更换刚体求解器
bash run_contact_bowden.sh --solver xpbd --viewer --seconds 0
# 录制一次完整开合
bash run_contact_bowden.sh --seconds 7 \
  --video outputs/hydro_bowden/grasp_ovrtx.mp4 --show-contact-surface
```

`run_contact_bowden.sh` 设置 `--solver vbd --contact hydro --transmission bowden --bowden-compensation on --contact-response backed --renderer ovrtx`。命令末尾的参数可以覆盖默认设置。界面仍支持自动循环 / 手动 Closure；接触参数与补偿参数修改后需重启。`--show-contact-surface` 显示青色接触面片，位于接触内部时可能被不透明的指尖或物体遮挡。蓝色圆柱是固定测试夹具。

默认 `--contact-geometry surface`：接触体直接取自原始 USD 的五个 distal 指尖显示网格，保留局部变换，将毫米缩放烘焙为米，再构建 SDF。默认显示原始手外观；加 `--show-contact-shapes` 将实际接触网格显示为蓝色，并隐藏与它重合的原指尖显示网格，避免重叠闪烁。该开关只影响显示，碰撞体完全相同：

```bash
# 修正后的原始外观，持续运行
bash run_contact_bowden.sh --viewer --seconds 0
# 蓝色标出五个实际接触体，检查贴合
bash run_contact_bowden.sh --viewer --seconds 0 --show-contact-shapes
# 仅用于复查旧版外凸胶囊及不完整的接触响应
bash run_contact_bowden.sh --viewer --seconds 0 --contact-geometry legacy-capsules --sdf-resolution 32 --contact-response hydro-only --max-penetration-mm 0
```

旧版把相同的半径 7 mm、半长 7 mm 胶囊都放在局部 `(0, -6, 13)` mm。四指掌侧边界比原网格外凸约 **5.66 mm**，拇指约 **4.17 mm**，且末端长度不匹配。新模型不使用凸包、外扩或平滑；四指网格直接封闭，拇指仅为侧壁微小开口补 4 个三角面，所有原始表面顶点保持不变。原始 USD 资产文件不修改。接触区域现在包含这五个 distal 体的侧面和背面，不是另贴的一层真实软胶皮肤。

### 面接触的实际计算路径

`contact_geometry.py` 构造与原表面一致的封闭体积；`hydro.py` 使用 Newton 原生 `HydroelasticSDF` 和 `CollisionPipeline`，为五个指尖网格与圆柱生成 SDF 接触面。保留所有面片，不做接触点缩减；每个面片的面积参与接触刚度计算。面片摩擦力与各自的力臂共同产生接触面的抗扭力矩，单点的 `mu_torsional`、`mu_rolling` 均设为 0。

详细网格在原生腱模式下会产生超过 16384 个同时接触面片，因此接触缓冲区已扩至 65536，并保留溢出检查；不能通过静默丢弃面片来维持旧容量。

**当前固定版本的 XPBD / VBD 不读取 `Contacts.rigid_contact_stiffness` 等逐接触材料数组。** 因此本项目调用 Newton 自带的 `eval_body_contact_forces`，读取 Hydroelastic 输出，累加分布式接触力和力矩到 `state.body_f`，再交给 XPBD / VBD 积分。Hydro 面片不会再次传给刚体求解器；默认 `backed` 模式另外将刚性支撑与其余手部的普通接触行传给求解器。Hydro 部分仍是显式接触力适配，不是 XPBD / VBD 内部的隐式 Hydroelastic 求解，也不宣称与 Drake 的离散接触结果一致。适配函数来自 Newton 的私有模块，更新 Newton 后应重新运行验证。

默认参数：`--hydro-kh 2e7`（压力梯度 N/m³）、`--contact-mu 0.7`、`--sdf-resolution 64`。网格接触的外扩 margin 与 SDF 表面偏移均为 0；0.5 mm 的 gap / SDF 烘焙 padding 是接触搜索和网格覆盖范围，不是附加厚度。增大 kh 会增加相同压入量的恢复力，同时需要更小步长；增大 mu 会增加摩擦上限；提高 SDF 分辨率会增加几何精度及计算、内存开销。Hydro + Bowden 默认每帧 **128 子步**，30 fps 时步长约 **0.2604 ms**；新表面网格 + 原生 tendon 默认 **256 子步**，约 **0.1302 ms**，以适应其更强的约束与接触瞬态。显式接触对步长敏感，勿将默认自由空间的 32 子步直接视为接触模式的等价设置。

Hydro 面接触仍限定为五个指尖体与固定圆柱。默认 `--contact-response backed` 另外使用所有原始手部显示网格参与手—圆柱碰撞，包括近节、中节、掌部和腕部；不使用外扩凸包替代这些网格。手内接触使用简化碰撞体，由刚体求解器处理，拇指支撑力只统计拇指与圆柱之间的接触。圆柱为运动学固定物体，重力仍为零；本例不是自由物体举升或实物标定的抓力模型。

### 穿模原因与刚性支撑修正

只把五个指尖 SDF 对齐显示网格，不能保证整手无穿透。之前版本没有给中节、近节和掌部添加圆柱碰撞；同时指尖只有有限刚度的 Hydro 恢复力，位置驱动和腱力可以继续将其压入。旧视频轨迹的独立表面检查发现最大深度约 **21.98 mm**，主要在中节与近节，指尖约 3–5 mm。旧轨迹由记录关节角度做 FK 重建，忽略了当时小于 0.08 mm 的关节连接误差；这不影响厘米级穿透的判断。先前的几何贴合及数值稳定验证没有检查这一项，不能作为无穿模证明。

`rigid_backing.py` 实现两层响应：

- 近节、中节、掌部等原始三角网格与圆柱外表面产生普通接触，由 XPBD / VBD 直接求解。
- 五个指尖继续保留 Hydro 面接触；在同一圆柱刚体内增加一个径向和轴向均内缩 **0.25 mm** 的隐藏刚性接触体，用来代表允许的柔顺压入之后的支撑。可见圆柱和手部网格的位置、大小均不改变。
- 支撑刚度默认 `--backing-ke 2e6` N/m。拇指的刚性支撑与外层 Hydro 分别按各自承担的法向载荷产生摩擦，默认均使用 `--contact-mu 0.7`。其余四指的指尖摩擦由 Hydro 层提供。`--thumb-backing-mu 0` 可关闭拇指刚性支撑的摩擦。

这是带有限柔顺量的接触模型，不追求数学意义的零交叠，也不是通过逐帧裁剪位姿隐藏问题。`--skin-compression 0.00025` 单位为米，控制内部支撑前的柔顺余量；调整材料或驱动后应重新验证。仅增大 `hydro-kh` 会加重显式力积分的刚性，不能补上遗漏的碰撞部位。

`penetration.py` 独立地对原始显示三角网格加密采样（边长不超过 2 mm），按**实际求解后的刚体位姿**计算各部位相对解析圆柱的穿透深度。它不依赖代理形状或接触求解器报告的距离。每帧写入 `history[].penetration`，界面也显示最大值；超过默认 `--max-penetration-mm 0.6` 会报错停止。0.6 mm 是检测阈值，0.25 mm 是柔顺设计余量，二者含义不同。该采样不是连续时间或所有表面点的严格无交叠证明。

```bash
# 正常使用：完整手部碰撞 + 指尖柔顺层与刚性支撑
bash run_contact_bowden.sh --viewer --seconds 0 --show-contact-shapes
# 只用于复现旧穿模原因：关闭支撑与其余指节碰撞，记录但不因穿透停止
bash run_contact_bowden.sh --viewer --seconds 0 --contact-response hydro-only --max-penetration-mm 0
# 重做独立穿透检查、三种求解组合和 RTX 视频
bash verify_penetration.sh
```

完整 7 秒 / 210 帧验证中，最大采样压入分别为 VBD + Bowden **0.2535 mm**、XPBD + Bowden **0.2539 mm**、VBD + 原生 tendon **0.2553 mm**，均接近设计的 0.25 mm 柔顺量；所有非指尖部位最大均小于 **0.005 mm**。三组松开后均回到零穿透，原始资产哈希保持一致。OVRTX 交互窗口也已实际启动检查。

穿透修正的历史验证位于 `outputs/penetration_fix/`（早于拇指接触保持修正）：开合视频（`outputs/penetration_fix/grasp_backed_ovrtx.mp4`）、穿透前后对比图（`outputs/penetration_fix/penetration_comparison.png`）、验证报告（`outputs/penetration_fix/validation.json`）、旧轨迹穿透测量（`outputs/penetration_fix/previous_penetration.json`）。

### 拇指接触保持

原本的五关节同步闭合让拇指先扫过圆柱端缘，之后目标姿态继续转动，保持阶段失去接触。默认 `--thumb-control contact` 先将拇指移到预抓姿态，再沿圆柱侧面的法线接近。接近及松开的参考角度连续变化。保持时，控制器以实际末节位姿计算指面标记点的径向间隙，并小幅调整沿法线的关节目标。位置驱动在碰撞约束下形成法向预载，遥测单独记录支撑层法向载荷。

这组参考角与法线方向针对固定圆柱拟合。小幅移动时，间隙反馈使用圆柱的实际位姿。换物体、位置或手模型后应检查拇指的接近姿态和保持载荷。标记点的切向运动用于检查保持阶段的漂移，由实际刚体位置和速度计算。它与随时可能更换材料点的接触面中心轨迹含义不同。

```bash
bash run_contact_bowden.sh --viewer --seconds 0 --show-contact-shapes
# 用初始圆柱位置对照上一版控制与无摩擦支撑
bash run_contact_bowden.sh --viewer --seconds 0 --cylinder-palm-offset-mm 0 --thumb-control pose --thumb-backing-mu 0
```

圆柱默认通过 `--cylinder-palm-offset-mm 5` 沿掌面水平朝手腕移动 5 mm（世界坐标 −X），中心为 `(0.360, 0, 0.052)` m。指定 `20` 时，中心为 `(0.345, 0, 0.052)` m。圆柱显示网格、Hydro 接触和内部刚性支撑随同一个刚体移动。设为 `0` 可恢复初始位置。

当圆柱在中立腕姿下与手部重叠时，程序在启动求解器前沿 `rh_WRJ1` 的避让方向搜索张手姿态，要求手部采样表面与圆柱间保有约 4 mm 间隙。选中的腕角也是开合周期的腕关节控制目标。如果在腕关节限位内找不到可用姿态，启动时会提示重叠部位与偏移参数。

此前的 5 mm 垂直偏移（`outputs/cylinder_palm_5mm/validation.json`） 和 20 mm 垂直偏移（`outputs/cylinder_palm_20mm/validation.json`） 是旧参数含义下的历史记录。

当前水平偏移已完成 默认 5 mm 的物理测试（`outputs/cylinder_wrist_5mm/validation.json`） 和 20 mm 的 OVRTX 窗口测试（`outputs/cylinder_wrist_20mm/validation.json`）。两组 7 秒开合均使用中立腕姿。20 mm 的保持段拇指接触 31/31 帧，整手最大采样压入约 0.250 mm，松开后回到零。

在初始圆柱位置的 VBD + Bowden 对照中，旧控制在 2.5–3.5 秒保持段最大分离 **6.91 mm**。新控制在该段每个采样帧均保持接触，拇指支撑法向载荷最低约 **0.053 N**，指面标记点最大切向漂移 **0.121 mm**。完整周期的整手最大压入约 **0.253 mm**，松开后回到零。界面显示拇指间隙和支撑载荷，间隙为负值时表示柔顺压入。

初始圆柱位置的拇指验证报告（`outputs/thumb_contact/validation.json`）

### 鲍登前置 Kernel

`bowden.py` 的 `transmission` Kernel 执行：

```text
收放线目标 + 实测 q、qd
  → 可选前馈逆补偿（独立估计参数及历史）
  → 行程限位 → 受载回差 → 双段弹性与松弛
  → 双向 Capstan 黏着或滑动 → 非负出口张力 T
  → R(q) = -∂L/∂q，τ = R(q)ᵀ T → control.joint_f
```

每个 GPU 线程处理一个环境中的一根手指，拥有两个被动关节和一对拮抗腱，状态不跨环境共享。屈肌的 R(q) 由简化跨关节路长解析计算；伸肌使用恒定导轮半径。保留 16 个直接位置驱动，只有四指 J2/J1 共 8 个关节由本 Kernel 写入广义力。这不是整手纯腱驱动。

`--transmission bowden` 时不创建原生 `add_tendon`，避免把广义力和原生腱力叠加；此时也没有橙色原生腱线。`--transmission native` 可切回原生八条腱，与 Hydro 接触独立组合：

```bash
bash run_ovrtx.sh --solver vbd --transmission native --contact hydro --viewer --seconds 0
# 无物体的鲍登传动测试
bash run_ovrtx.sh --solver vbd --transmission bowden --bowden-compensation on --viewer --seconds 0
```

[双段传动模型](../wrist_tendon_lab/BOWDEN.md)在收线滑动时满足 `Tout/Tin = exp(−μθ)`，在反向滑动时满足 `Tout/Tin = exp(+μθ)`，黏着时允许两者之间的比值。Dahl 摩擦只进入电机侧驱动力。`--disable-tendons` 在 Bowden 模式也会禁用传动。

通过 `--bowden-config bowden_params.json` 分开设置 `actual`（仿真传动）与 `estimate`（补偿估计）。补偿只读取命令、q/qd 和自身估计历史，不读取实际传动的内部迟滞状态。配置项如下：

- `stiffness`：线缆等效刚度 N/m；`damping`：目标张力的速度阻尼 N·s/m。
- `mu`：护套等效摩擦系数；`wrap`：固定总包角 rad；`wrap_gain`：随关节弯曲增加的包角系数。
- `slack`：松弛长度 m；`backlash`：play 回差半宽 m。
- `dahl_force`：电机侧摩擦幅值 N；`dahl_length`：迟滞状态变化的位移尺度 m。
- `preload`：预张力参数 N；`max_force`：输出张力限幅 N；`max_travel`：电机收放线行程限幅 m。

这些参数是实验值，**未经过真实 Shadow Hand / 鲍登线辨识**。当前 Sim-to-Real 成果是可标定的传动和补偿接口；迁移到实物仍需采集电机行程、关节角度及张力数据进行辨识与验证。

### 接触与补偿验证

```bash
# GPU 数值验证与一万个环境的补偿 Kernel 基准
../.venv/bin/python check_physics.py
# 完整的两个求解器、原生腱接触、RTX 视频验证
bash verify_contact_bowden.sh
```

`outputs/hydro_bowden/checks_all.json` 记录抗扭、材料刚度缩放、单向松弛、Capstan 比例、R(q) 数值微分、虚功映射、迟滞、环境独立重置和补偿误差的检查。固定关节收放线时，采用双段模型且参数匹配，补偿将出口张力 RMSE 从 0.479 N 降到 0.000001 N 以下。设定摩擦、松弛、回差与刚度误差后由 0.572 N 降到 0.144 N。结果仅用于检查仿真前馈。文中已有抓握、穿透和接触视频记录沿用此前版本。

球 / 平面扭转测试得到 852 个接触面片，法向力 1.365 N，绕法线的阻力矩约 0.00352 N·m；摩擦系数置零后该力矩降至约 3.7e-8 N·m，kh 加倍后法向力约加倍。没有使用单点抗扭项。

本机 RTX PRO 4500 Blackwell 上，**10,000 个环境 / 80,000 条腱的补偿 Kernel** 测得双段模型中位耗时约 10.4 μs / 次。计时使用 CUDA Event，不包含碰撞、刚体求解、IK、传输和渲染；不代表一万只手的完整仿真速度。完整接触演示明显慢于实时，视频的 30 fps 是播放帧率。

本次修正保留了 `outputs/hydro_bowden/validation.json` 与该目录视频中的**旧胶囊代理**历史结果，不能用旧视频判断当前贴合效果；重新执行 `verify_contact_bowden.sh` 会覆盖该目录为新模型结果。独立的修正验证位于 `outputs/surface_alignment/`：

- 几何检查（`outputs/surface_alignment/geometry_check.json`）：原始顶点与新网格最大误差小于 0.000002 mm；64 分辨率下，抽样掌侧三角面中心的 SDF 零面误差，四指最大约 0.0101 mm、拇指约 0.0155 mm。该采样误差不是全表面的严格最大误差界。
- 五个独立小球探针距离原表面 1.5 mm 时均无接触力；压入 1 mm 时均产生外向恢复力，确认接触位置随新网格改变，而非只隐藏了旧胶囊。
- 新接触体开合视频（`outputs/surface_alignment/grasp_surface_ovrtx.mp4`）、张开时蓝色接触体（`outputs/surface_alignment/vbd_bowden_on_hydro_ovrtx_open.png`）、默认原始外观（`outputs/surface_alignment/default_view/vbd_bowden_on_hydro_ovrtx_open.png`）。
- 当前集成验证（`outputs/surface_alignment/validation.json`）：XPBD + Bowden、VBD + 原生腱、VBD + Bowden / OVRTX 的完整 7 秒闭合接触及松开测试。几何变化会改变接触时机、接触力与运动轨迹，不应期待它们与旧外凸胶囊完全相同。

```bash
../.venv/bin/python check_contact_geometry.py
../.venv/bin/python validate_surface_alignment.py
# 重新生成全部表面贴合测试与视频（GPU，耗时数分钟）
bash verify_surface_alignment.sh
```

网格 SDF 接入方式遵循 [Newton 官方接触说明](https://newton-physics.github.io/newton/latest/concepts/collisions.html)；实现和检查以 `provenance.json` 固定的本机 Newton 提交为准。

建模思路参考 Drake 的[柔顺接触](https://drake.mit.edu/doxygen_cxx/group__compliant__contact.html)、[Hydroelastic 指南](https://drake.mit.edu/doxygen_cxx/group__hydroelastic__user__guide.html)与[摩擦模型](https://drake.mit.edu/doxygen_cxx/group__friction__model.html)。运行时仅依赖 Newton / Warp；鲍登 Kernel 是本项目实现。

## 视频与 Isaac Sim 播放

```bash
bash run.sh --solver xpbd --seconds 14 \
  --video outputs/shadow_hand_xpbd.mp4 \
  --usd outputs/shadow_hand_xpbd.usdc
bash run.sh --solver vbd --seconds 14 \
  --video outputs/shadow_hand_vbd.mp4
```

没有桌面时会用 EGL 离屏渲染；物理仍在 NVIDIA GPU 上运行。`--video` 可与 `--viewer` 同时使用。

在 Isaac Sim 中 File → Open 打开 `outputs/shadow_hand_xpbd.usdc`，框选手部、按 F 对焦，然后播放时间轴即可查看 Newton 导出的运动。USD 文件包含采样后的几何运动和腱线，是**动画回放**，不是 Isaac Sim 内部实时调用 Newton，也不是 PhysX 对腱的再次仿真。实时交互控制目前在 Newton Viewer 中完成。

## 参数

- `--solver xpbd|vbd`：选择原生求解器，不走 MuJoCo Warp 后端。
- `--seconds 14`：模拟时长，默认两次开合；0 要求同时使用 `--viewer`。
- `--closure -1`：自动循环；固定值 0..1 指定开合目标，动态 UI 可覆盖它。
- `--stroke 0.024`：虚拟收线端行程，单位 m。增大会增加弯曲，但不是关节角度命令；必须小于首段 30 mm，避免端点穿越导向点。
- `--radius 0.008`：屈肌横向偏置和伸肌导轮半径，单位 m。会改变力臂、几何路长和给定行程对应的弯曲量；更改后需要重新验证。
- `--compliance 2e-5`：原生腱每段的顺应性，单位 m/N。增大使腱更软，同样位移下通常张力更小、形变更大；减小使腱更硬，对数值求解要求更高。Bowden 模式改用 JSON 中的 `stiffness`。
- `--fps 30`、`--substeps`：输出帧率与每帧物理子步数；自由空间默认 32（约 1.042 ms），Hydro + Bowden 默认 128（约 0.2604 ms），表面网格 + 原生 tendon 默认 256（约 0.1302 ms）。子步必须为正偶数。增加子步通常改善稳定性，但更慢。
- `--iterations 40`：每子步求解次数，增加通常减少约束误差，计算更慢。
- `--hide-tendons`：隐藏腱线。
- `--disable-tendons`：真正不创建这 8 条腱，用于对照；根部和拇指控制保持一致。
- `--output`：JSON 输出目录，默认 `outputs`；长时间窗口运行仅保留最后 6000 帧遥测，关闭窗口后写盘。
- `--device cuda:0`：计算设备；`--no-graph` 关闭 CUDA Graph，用于调试。

只有开合目标支持界面实时调整；路由、材料和求解参数在命令行设置后重新启动生效。

## 验证

```bash
bash verify.sh
```

每个求解器跑 14 秒腱驱动，以及 7 秒去除腱的对照。`validate.py` 检查数值有限、8 个被动关节无位置刚度、16 个直接驱动、握拳角度、张开误差、关节连接间隙、对照差异，并检查原生腱没有报告材料守恒错误。结果写入 `outputs/validation.json`。

对照实验中，被动指节仍可能被根部运动产生的惯性带动，所以不要求去掉腱以后完全静止；检查的是相同根部轨迹下，腱是否显著增加并控制指节弯曲和回张。

XPBD 使用线性 / 角度松弛 0.5 / 0.3。VBD 使用线性结构刚度 1e5 N/m、角度结构刚度 1e3 N·m/rad、`rigid_avbd_gamma=0`，避免长时间积累的约束乘子引起漂移。这些是本示例实际验证过的设置，不代表其他模型的通用最优值。两种求解器允许产生不同的指节角度分配，不要求逐帧一致。

参考：Newton 仓库的 [`docs/tendons.md`](https://github.com/newton-physics/newton/blob/main/docs/tendons.md)。原生腱 API 仍属于实验接口；项目版本固定在 `provenance.json` 中的提交。

本机验证结果：两个求解器各完成 420 帧 / 14 秒，两次完整开合；张开后的最大被动关节残余角度 XPBD 为 0.639°、VBD 为 0.630°；最大关节连接间隙分别为 0.0114 mm、0.0502 mm。四指握拳时 J2+J1 约为 122.5° / 126.4–126.9°，去除腱后分别约为 1.4–1.6° / 26.6–29.1°。实时命令的自动 / 手动切换也通过了 GPU 测试，见 `outputs/interactive_validation.json`。视频各为 1120×800、30 fps、14 秒；USD 含 420 帧采样且无缺失依赖。
