# Flex2：官方 demo 复现与 Newton 腱驱迁移

使用用户指定的 [sim-assets-v1.0.0](https://github.com/xynova-tech/Flex2/releases/tag/sim-assets-v1.0.0) 与 [Demo-V1.1.0](https://github.com/xynova-tech/Flex2/releases/tag/Demo-V1.1.0)。运行安装脚本后，两个发布包原样保存在本地 `vendor/`，SHA256、派生模型变更及 Newton 提交见 `provenance.json`。本项目默认右手；未修改两个发布包、Shadow Hand 项目或 Newton 引擎。

## 运行

```bash
cd flex2_tendon_newton
# 官方动作序列 → Newton VBD → 腱与鲍登补偿 → OVLibraries RTX
bash run.sh --viewer --seconds 0
# 使用 XPBD
bash run.sh --solver xpbd --viewer --seconds 0
# 原始 MuJoCo 单指 / 抓握 / 挥腕命令，重力默认与官方一致
bash run.sh --reference mujoco_v1 --viewer --seconds 0
# 根据 Newton 当前接触力闭合 / 暂停，使用 Hydroelastic 接触
bash run_grasp.sh --viewer --show-contact-surface
# 单独比较官方抓握命令：没有 Newton 接触反馈改写目标
bash run.sh --scene grasp --viewer --show-contact-surface
```

`--seconds 0` 持续循环直到关窗；不加 `--video` 就不录制。默认运行一遍参考动作：Isaac Sim 手势 20 秒、MuJoCo 序列 22.9 秒、抓握 3.5 秒。抓握参考只包含闭合与保持，没有松开阶段；需要手动松开时，在窗口中取消 `Replay vendor commands` 并点击 `Open`。`Open / Fist / Pinch` 按钮按 1 rad/s 平滑切换目标。循环回到序列开头时切换回张开目标，不重置物理状态。长时间运行只保留最近 6000 帧遥测。物理与渲染速度取决于求解设置，录制视频的 30 fps 不代表模拟达到实时。

比较选项：

```bash
# 相同命令，关闭鲍登补偿
bash run.sh --compensation off --viewer --seconds 0
# 移除八条主动腱及被动耦合，保留其他十五个直接驱动
bash run.sh --drive none --viewer --seconds 0
# 二十三个关节全部直接位置驱动，作为 Newton 内部对照
bash run.sh --drive direct --viewer --seconds 0
# 去掉柔性耦合，观察一对跨两关节腱的欠驱动角度分配
bash run.sh --coupling 0 --viewer --seconds 0
# 球可以自由运动，绝不逐帧复位球的位置
bash run.sh --scene grasp --object free --viewer
```

运行官方代码：

```bash
bash run_official.sh mujoco
bash run_official.sh isaacsim --loop
bash run_official.sh grasp --viz none
```

原始复现使用 MuJoCo、Isaac Sim 6.1、Isaac Lab 及 OVLibraries。Newton 使用 仓库根目录的 `.venv/bin/python`；`NEWTON_PYTHON` 可指定兼容环境。`prepare_assets.py` 可重新校验或下载发布包，生成只移除 mimic 并解析网格路径的 URDF。

## 官方复现范围与记录方式

- MuJoCo：直接调用发布包的 `test_individual_fingers`、`grasp_motion`、`wave_hand`，分别使用资产 v1.0.0 和 Demo 自带 XML。记录器只跳过不推进物理的墙钟等待；每个物理步和厂商的 mimic `qpos` 同步均保留。输出 `outputs/official/mujoco_v1.npz`、`mujoco_demo.npz`。
- Isaac Sim：实际运行原始控制 demo，并另外记录其 `apply_action` 目标及物理求解后的关节角度。完整 20 秒包含张开、握拳、捏合、挥腕和张开。输出 `outputs/official/isaacsim.npz`。
- Isaac Lab：运行原始 `tactile_grasp`，记录 840 步 / 3.5 秒的目标、关节状态、球位置与五组触觉读数。输出 `outputs/official/grasp.npz`。原始代码逐步重写关节状态，并在每步后重新放置动态球，记录器保留这些行为。

### Newton 1.9 全手法向触觉

抓球场景增加 `--tactile-1-9` 选项。该模式从连杆 CAD 获取法线并重建 1.5 mm 皮层，皮层与球体 SDF 最大分辨率为 128 / 64。15 个模块共享动力学接触的几何和材料。逐点输出法向形变与状态，连杆合力单独记录。实验使用 Newton 原生传感器，厂商的 Tacta SDK 和 RGB-D / ToF 成像属于独立功能。

按[实验方案](../dexhand-newton-tactile/newton-1.9/EXPERIMENT.md)准备环境后，从本目录执行。

```bash
PY19=.runtime/newton-1.9/bin/python
"$PY19" verify_full_hand_tactile.py --output outputs/tactile-1.9
"$PY19" demo.py --scene grasp --tactile-1-9 --seconds 3.5 --tag full_hand_1_9_grasp
```

第一条命令验证 312 点压放和仓库内两段位姿回放。第二条生成 `outputs/full_hand_1_9_grasp.json`，顶层 `taxel_slices` 给出模块的半开编号区间，每帧 `tactile_1_9` 包含 `deformation_m` 与 `status`。统计已解形变时只使用状态恰为 `HIT` 的读数。[全手实验报告](../dexhand-newton-tactile/newton-1.9/README.md) · [交互图解](../dexhand-newton-tactile/newton-1.9/report.html)

## 从 Shadow Hand 迁移时改变了什么

Flex2 是 **23 自由度**：腕部 2、拇指 4、其余四指 17。官方 URDF 有四条 `J1 = J2` mimic 关系。迁移后保留 15 个直接位置驱动，四指 `FF/MF/RF/LF 2、1` 共 8 个关节的位置刚度为零，移除刚性 mimic。拇指仍为直接驱动，因此这是一只混合驱动手。

`transmission.py` 复用 Shadow Hand 的单向松弛、play 回差、Dahl 迟滞、Capstan 衰减和独立估计历史的前馈补偿。Flex2 每根手指独立接收官方目标，按本手的连杆长度及虚拟导向点计算收放线目标；不再使用 Shadow Hand 的统一 24 mm 收线轨迹。

```text
官方关节目标 → 路长目标 L(q*) → 可选鲍登逆补偿
             → 实际传动损失 / 松弛 / 迟滞 → 非负张力 T
             → R(q) = -∂L/∂q → τ = R(q)ᵀ T → control.joint_f
```

每根手指使用一对主动拮抗腱，共八条。为替代原始 mimic，另加四对**被动柔性差动腱**，路长变化为 `±r(q2-q1)`，产生等大反向耦合力矩。这些腱有有限刚度，可以在接触时伸长、松弛，不逐帧强制角度相等。`--coupling 800` 的单位为 N/m，设为 0 可消融；差动腱张力限幅为 12 N。主动腱默认 300 N/m，输出张力限幅 8 N，半径 6 mm。

两类腱均在 Warp Kernel 内计算并映射为广义力，不同时创建 `add_tendon`，避免重复施力。橙色线是**示意路由**；它不是制造商提供的真实走线，也不是原生 `add_tendon` 的求解状态。被动关节没有隐藏的位置伺服、角度重写或运动学状态覆盖。

`bowden_params.json` 分开设置实际传动与补偿估计。路由、摩擦、回差、材料及差动耦合参数均为实验设定，未经过 Xynova 实物辨识，不宣称就是 Flex2 的实际机构。

## 原生空间腱与腕指耦合

`--drive native` 使用 Newton 的 `add_tendon`，将八条拮抗腱从前臂收线端经 `WR1_Link`、`WR2_Link` 路由到四指。加 `--wrist-sweep` 可在自由空间锁住收线端，仅驱动腕关节。运行方法和验证见 [腕指耦合说明](../wrist_tendon_lab/README.md)。

## 接触模型

抓握采用官方默认半径 40 mm 的球，位置换算到本项目未抬高的基座坐标后为 `(0.045, 0.025, 0.315)` m。默认球为固定夹具；`--object free` 使用质量 30 g 的自由球。两者都不逐帧重写状态。默认重力为零，与官方 Isaac Sim / Isaac Lab demo 一致。

默认从发布包的 312 个 taxel 位置和法向构造 **15 个封闭 Tacta 接触皮层**：掌面 1、拇指 2、其余四指各 3。沿用官方胶层构造思路，向内挤出 1.5 mm，三角化并封闭侧壁和底面，检查网格水密性及正体积。这里复用的是几何位置，不是 Tacta SDK 的逐 taxel 感测算法。`--contact-geometry tips` 可切回五个胶囊指腹代理。

接触皮层通过 Newton 原生 `HydroelasticSDF + CollisionPipeline` 与球接触，保留接触面片以产生分布摩擦及其力矩。当前固定 Newton 版本的 XPBD/VBD 不读取逐面片材料数组，因此复用 Newton 的显式接触力求值器，将皮层与球的合力和力矩加入 `state.body_f`。刚体求解器另行接收手内刚体接触。此路径不是求解器内部隐式 Hydroelastic，抗扭转的定量准确性未在本项目另行标定。

默认 `--kh 2e7` N/m³、`--mu 0.7`，皮层网格 SDF 最大分辨率 64，球 SDF 分辨率 32。使用 30 fps、每帧 128 子步，步长约 0.2604 ms。球只与接触皮层交互。手内自碰撞默认启用，使用原 URDF 碰撞网格、0.5 mm 搜索距离和直接关节邻接过滤。加 `--no-self-collision` 可关闭手内接触。薄层的深穿透响应、材料参数及接触力仍是实验模型；不能将它当成完整硅胶实体或与官方 Tacta 读数逐牛顿等同。

`run_grasp.sh` 启用 `--grasp-controller force-stop`：五组手指分别渐进闭合，某组当前接触合力达到 `--contact-stop-force 0.01` N 后暂停，低于一半阈值超过 0.1 秒后恢复闭合。阈值针对本模型，不沿用官方的 0.08 N 作为等效标定值。控制器根据当前力恢复；原始脚本使用累积峰值判断，失去接触后仍可能保持冻结。该控制器只改目标命令，不重写关节或物体状态。

## 版本适配与比较原则

资产 v1.0.0 和 Demo v1.1.0 各自携带模型。官方复现保留各自原文件；Newton 使用用户指定的资产 v1.0.0 URDF、惯量及显示网格。`check_model.py` 将派生模型的正向运动学与 v1.0.0 MuJoCo XML 交叉核对。

本版本 URDF 导入后，`model.body_q` 尚未与零位关节角一致。创建 VBD 前必须先由 FK 初始化该静止参考位姿，否则腕部、拇指会产生虚假的恒定偏差。该适配在 `model.py` 中完成，没有修改 Newton 源码。

比较时向迁移版输入实际记录的官方命令，单独记录实测状态。官方 Isaac Sim 的 mimic 从节目标数组可能保留旧值，因此迁移时根据主节目标构造从节的期望角度，而不是照抄那个未使用的数组元素。轨迹误差使用官方物理求解后的实测关节角度计算。

`replay.py` 可以把官方实测轨迹和 Newton 实测轨迹放在同一资产、同一相机与 OVRTX 渲染下比较。此类视频是已记录物理状态的重渲染，元数据明确标为 `measured_q_replay`；它不重新运行 PhysX，也不将插值动画当成 Newton 仿真。

## 已完成的结果

官方 MuJoCo 两套模型各完整运行 22.9 秒，Isaac Sim 手势完整运行 20 秒，Isaac Lab 抓握完整运行 840 步 / 3.5 秒。Newton 在同一组主关节命令下完成以下对照。RMSE 是八个腱驱关节相对官方**实测仿真状态**的角度误差：

- VBD + 鲍登补偿：**0.653°**；全 23 关节 RMSE 0.467°。
- XPBD + 鲍登补偿：**1.841°**。
- VBD 关闭补偿：**3.513°**。
- VBD 移除腱及耦合传力：**29.487°**，保留的 15 个直接驱动仍正常工作。
- MuJoCo 单指 / 抓握 / 挥腕序列，VBD + 补偿：**1.456°**，使用与官方相同的 −9.81 m/s² 重力。

这些数字不表示对真实手的跟踪精度。四组 20 秒手势运行的最大关节连接间隙均小于 0.006 mm；有重力的 MuJoCo 序列最大约 0.0665 mm。当前单手 VBD 20 秒无渲染仿真约用 155 秒墙钟时间；这是优先验证稳定性的小步长配置，不是实时吞吐配置。

**抓球不能按手势结果称为姿态等价复现。** 官方 Isaac Lab 脚本每步写入关节位置及零速度，四个 mimic 从节的写入目标仍为 0；PhysX 只在随后一个步长内部分恢复耦合。举例，末帧小指 LF2/LF1 实测约 36.11° / 4.74°。迁移版按 URDF 的耦合意图持续施加柔性腱力，末帧为 39.77° / 39.80°。相同主关节闭合命令下，八个腱驱关节相对官方抓握姿态的 RMSE 为 **17.176°**。这一差异保留在结果中，没有通过覆盖关节状态来消除。

官方抓握还在 840 步过程中写入球位姿 841 次；Newton 固定球采用运动学夹具，自由球采用质量 30 g 的动力学物体。自由球验证位移约 **3.77 mm**，不逐帧复位。反馈抓握中四组手指发生接触并暂停，小指未接触、继续到闭合上限；最多记录 **13663 个接触面片**，未超过 16384 容量。Newton 与官方的接触力幅值、接触时机和感测方式均不相同，不能据此宣称同等触觉精度或成功完成有重力的自由物体提举。

本地运行生成的输出文件：

- 官方 / 腱驱并排视频，20 秒（`outputs/flex2_comparison_ovrtx.mp4`）：两次实际物理仿真的测量轨迹统一用 OVRTX 重渲染。
- 接触反馈抓球视频，3.5 秒（`outputs/flex2_grasp_feedback_ovrtx.mp4`）：Newton 物理与 OVRTX 同步运行录制，橙色为示意腱路由。
- 仅复用官方抓球命令的视频（`outputs/flex2_grasp_ovrtx.mp4`）：便于和反馈控制对照。
- 手势轨迹与消融图（`outputs/gesture_comparison.png`）、抓握关节差异图（`outputs/grasp_pose_comparison.png`）、接触力差异图（`outputs/contact_comparison.png`）。
- 完整指标（`outputs/comparison.json`）、资产 / 仿真 / 视频验证（`outputs/validation.json`）。

## 验证入口

```bash
../.venv/bin/python check_model.py
../.venv/bin/python check_transmission.py
../.venv/bin/python check_grasp_control.py
../.venv/bin/python compare.py
../.venv/bin/python validate.py
```

`check_model.py` 检查零位、FK/IK、关节映射和原始模型几何一致性；`check_transmission.py` 检查 R(q) 数值微分、虚功映射、单向松弛、柔性耦合、环境独立重置，并测量一万个环境的传动 Kernel。RTX PRO 4500 Blackwell 上测得中位数约 **10.24 μs**，包含 8 万条主动鲍登腱及 8 万条差动耦合腱；不包含整手物理、碰撞或渲染。`check_grasp_control.py` 检查独立冻结、失载恢复、手动覆盖和循环重置。`validate.py` 校验发布包哈希、原文件内容、完整帧数、状态有限性、驱动隔离、接触容量和视频可解码性。

重新记录官方基线与生成视频：

```bash
/usr/bin/python3 official_mujoco.py --assets v1
/usr/bin/python3 official_mujoco.py --assets demo
"${ISAACSIM_ROOT:-/opt/isaac/IsaacSim/_build/linux-x86_64/release}/python.sh" official_isaacsim.py
bash run_official_grasp.sh --viz none
bash run.sh
bash run.sh --solver xpbd
bash run.sh --compensation off
bash run.sh --drive none
bash run.sh --reference mujoco_v1
bash run.sh --coupling 0 --seconds 6 --tag coupling_off
bash run.sh --scene grasp --video outputs/flex2_grasp_ovrtx.mp4 --show-contact-surface
bash run_grasp.sh --video outputs/flex2_grasp_feedback_ovrtx.mp4 --show-contact-surface
bash run.sh --scene grasp --object free --tag grasp_free
../.venv/bin/python replay.py references/isaacsim.npz --video outputs/flex2_official_isaacsim_ovrtx.mp4
../.venv/bin/python replay.py outputs/isaacsim_vbd_bowden_on.json --video outputs/flex2_tendon_ovrtx.mp4
../.venv/bin/python make_comparison_video.py
../.venv/bin/python compare.py
../.venv/bin/python validate.py
```

部分厂商 SDK 的默认日志目录和 OVRTX 安装目录不可写时会报告日志警告；本次仿真结果与视频写入本项目 `outputs/`。需要 GPU 和桌面显示权限才能运行交互窗口。运行依赖当前固定 Newton 提交；接触适配器引用其内部力求值接口，升级引擎后应重新验证。
