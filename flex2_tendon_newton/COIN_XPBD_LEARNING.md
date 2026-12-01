# Flex2 全腱驱翻币学习

教程提供了硬币经过哪根手指、何时露出币面、由哪根手指接边。Flex2 的具体腕指动作、卷线时序和张力来自仿真。该分支保存了从教程标注到第一个 XPBD 首拍参考的证据，以及接续 PPO 训练和独立验收的入口。

## 从教程提取动作阶段

从 Kay 的 30 fps 原片解码六个关键帧，使用相同的画面裁剪。人工记录币心和币缘的可见像素位置、币面或窄边的朝向，以及附近的手指。2:05.50 是食中夹，2:06.00 币面在中指背展开，2:13.80 是中无夹。2:14.30 开始向无名指背翻，2:15.00 币面在无名指背展开，2:19.80 小指收住币缘。掌侧回位采用拇指接币、沿掌侧回送、食指接币、中指再接边的顺序。视频时间戳用来定位画面。单机位和遮挡使三维关节角、接触力和局部速度需要由仿真另行确定。[Kay 教程](https://www.bilibili.com/video/BV1AZ4y1u7Pm/?t=125) · [抽帧和读数记录](references/coin_xpbd/evidence/tutorial_observations.json)

Flex2 从食指和中指之间的竖直夹币起步。早期控制器把人的动作拆成准备、托举、翻转和闭合四个阶段。中指侧摆把币送向无名指，无名指靠近币缘，腕轴调节托币面的朝向。控制器根据币的掌坐标横移、倾角及指面载荷切换阶段。中指拨动角、无名指靠近角、腕部俯仰及收线幅度由参数搜索确定。每个候选都在仿真里重算自由币的运动。 [早期控制原型](coin_pinch_bridge.py)

接触验收把上述阶段写成可测量事件。以第一拍为例，硬币须越过中指支撑并向无名指横移至少 **12 mm**，相对初夹翻过至少 **150°**。两指在相反币面都达到 **12 mN**，且硬币接近竖直，连续满足 **7 个控制采样点**才计为接稳。第二拍的横移阈值是 **10 mm**。回位用拇指的实际承重、币随拇指向食指侧的净移动和最终食中复夹验收。这些阈值是仿真任务的设计参数。 [交接和回位验收](coin_roll_loop_verify.py)

## 从仿真候选得到第一条 XPBD 首拍

1. **初始化卷线控制。** 早期 XPBD PPO 使用已在 Flex2 仿真中得到的 [MuJoCo Warp 去程两拍卷线](references/coin_xpbd/two_beat_ppo_41967513/nominal_0002/audit.json) 与 [旧版 CPU 掌侧回位卷线](references/coin_xpbd/whole_new_returns_ppo_72506194/nominal_record_0048/audit.json) 初始化。阶段控制在录制行程上增加有界的拮抗腱差动位移，并学习卷线节奏。38 路卷线通过鲍登线模型算出腱张力和关节力矩，硬币由 XPBD 接触推进。 [阶段卷线控制](coin_winch_native_ppo.py) · [张力到力矩](coin_winch_drive.py)
2. **保留 XPBD 实际找到的起翻。** 第 16 轮策略采到一次转过 **114.7°** 的起翻。它在接收前失去中指支撑。用前 29 帧仍属起翻准备的观测和神经网络动作，拟合两个腕轴及食指、中指侧摆的四路输出均值，再继续 PPO。第 18 轮冻结策略的一条轨迹在第 33 帧转到 **175.1°**，移动 **18.8 mm**，对向夹力 **18.9 mN**，只通过了 7 帧要求中的一帧。 [四路拟合记录](references/coin_xpbd/evidence/xpbd_four_output_initialization.json) · [一帧接币实测](references/coin_xpbd/evidence/xpbd_one_frame_catch.json)
3. **在同一初态下扫描夹口闭合。** 以这次单帧接币的卷线动作为对照，比较第 29 或第 31 帧触发、不同的中指及无名指侧摆差动和腕腱行程。16 组共用一个初态，2 组通过。选中的编号 12在第 31 帧开始用两帧叠加中指 **−10 mm** 和无名指 **+10 mm** 差动目标，腕腱执行原卷线。第 32–38 帧连续对夹，最终转角 **174.75°**、横移 **23.46 mm**，这七帧的最低对向夹力 **63.62 mN**。保存从头积分的 38 路卷线、刚体状态和接触记录。 [16 组参数及结果](references/coin_xpbd/evidence/xpbd_closure_screen.json) · [第 38 帧验收](references/coin_xpbd/native_receiver_dwell_witness/audit.json) · [固定机位 OVRTX 回放](references/coin_xpbd/native_receiver_dwell_witness/native_first_beat_fixed.mp4)

## 接入 PPO 与验收

主策略把上述 XPBD 轨迹用于第一拍的卷线基准，根据实时币姿、速度和载荷调整差动行程与相位。接稳中无夹后，从实际卷线位置输出 38 路独立卷线速度，学习第二拍、拇指掌侧回送和后续圈。训练批次同时包含从初态开始由策略控制的环境，以及先连续积分实测卷线、再由策略接手的环境。单独统计两组的接币结果。冻结评估从新币位开始，由策略从第一帧控制。奖励包括两指在相反币面同时承重、合格夹持、交接、整圈回位和再翻转，也计入耗时、掉币及卷线变化惩罚。 [奖励和圈数定义](coin_winch_sustained_reward.py) · [第 41 轮训练配置](references/coin_xpbd/native_continuous_dorsal_materials_ppo/protocol.json)

打包的第 41 轮检查点以 9.81 m/s² 重力运行。独立种子 355094560 的 16 个起点上，平均动作及冻结策略采样均为 **16/16 初夹、0/16 首拍、0 圈**。首拍成功的参考录像来自同一币位的卷线对照。训练日志中各阶段的奖励和批次组成有所变化，可用接币事件和独立复验比较策略。 [独立复验数据](references/coin_xpbd/evidence/heldout_0041_355094560.json) · [截至第 41 轮的训练摘要](references/coin_xpbd/evidence/ppo_history_through_0041.json)

## 运行

在仓库根目录执行。训练需要 Linux、Python 3.12、CUDA GPU、`requirements.txt` 固定的 Newton 和可导入的 PyTorch。仿真模型由脚本从 Xynova 的固定发布包生成。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt torch
.venv/bin/python flex2_tendon_newton/prepare_assets.py
```

从打包的第 41 轮权重、优化器和随机数状态接续训练。这里的 `--updates 42` 指最后一个更新编号。要继续训练，在同一输出目录运行并增大编号。

```bash
bash flex2_tendon_newton/run_coin_xpbd_learning.sh train \
  flex2_tendon_newton/outputs/coin_xpbd_learning/train --updates 42
```

独立检查使用不同输出目录。以下命令复跑第 41 轮的两个冻结模式。评估新权重时在命令末尾传 `--weights`，并为正式验证追加未用于训练或选模型的新种子。

```bash
bash flex2_tendon_newton/run_coin_xpbd_learning.sh evaluate \
  flex2_tendon_newton/outputs/coin_xpbd_learning/frozen_mean --frozen-actions mean

bash flex2_tendon_newton/run_coin_xpbd_learning.sh evaluate \
  flex2_tendon_newton/outputs/coin_xpbd_learning/frozen_sample --frozen-actions sample
```

训练结果记录在 `training.json`，独立复验记录在 `evaluation.json`。看 `audited_events`、`certified_loops` 和 `certified_lap_motion_by_world` 核对同一枚自由币的动作进度、圈数、每圈时长和抖动。OVLibraries 已安装时，可按固定机位渲染随包参考或新的评估轨迹。

```bash
PYTHONPATH=flex2_tendon_newton:shadow_hand_tendon_newton:wrist_tendon_lab \
  .venv/bin/python wrist_tendon_lab/render_coin_loop.py \
  flex2_tendon_newton/references/coin_xpbd/native_receiver_dwell_witness \
  --winch --camera fixed --coin-closeup --end-frame 42 --playback-rate .2 \
  --output flex2_tendon_newton/outputs/coin_xpbd_learning/first_beat_ovrtx.mp4
```
