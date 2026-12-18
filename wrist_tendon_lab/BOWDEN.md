# 双向腱绳传动与锁指复核

Shadow Hand 的 `--transmission bowden` 和 Flex2 的 `--drive bowden` 共用 [Warp 模型](bowden_model.py)。两者都把**出口张力**按 `τ = R(q)ᵀ Tout` 映射到手指。Newton 原生 `add_tendon` 走独立求解路径。

## 在台架上看哪两条线

固定手指，规定入口收线为正。入口张力计放在电机与导向件之间，出口张力计放在导向件与手指之间。同步记录**实际入口位移**、电机行程、双端张力和关节角。滑动方向取决于绳相对导向件的运动，电机反转时可能先黏着。

下表是 Flex2 参数下的准静态计算例。入口从 0 收到 6 mm 再放回，步长 0.1 mm。等效刚度 300 N/m，预拉参数 0.1 N，余绳 0.5 mm，μ = 0.12，包角 π。用 `backlash=0` 直接指定入口行程，电机摩擦单独记录。

| 入口行程 | 导向处 | 入口张力 N | 出口张力 N |
|---|---|---:|---:|
| 收至 3 mm | 正向滑动 | 1.008 | 0.692 |
| 收至 6 mm | 正向滑动 | 2.076 | 1.424 |
| 放至 5 mm | 黏着，出口张力保持 | 1.476 | 1.424 |
| 放至 3 mm | 反向滑动 | 0.692 | 1.008 |
| 放至 0 mm | 松绳 | 0 | 0 |

整圈用梯形法积分得到 `∮ Tin dy ≈ +1.304 mJ`，无摩擦时约为 0。保持默认回差半宽 0.4 mm，若**电机**只收 6 mm，受拉时实际入口仅收 5.6 mm。此时入口循环功约为 +1.132 mJ。比较实验前先对齐零点和测量位置。

## 内核如何计算

- `x` 是限位后的电机行程，`y` 是入口收线量。无载时保留回差半宽 `b`，受拉时贴住受力侧。令 `d = L(q) − L(0)`，`a = preload/k − slack`，则 `y = clamp(min(y_prev, −d−a), x−b, x+b)`。这样受拉状态下不会隔着空行程传力。
- 两段绳等柔度，各段刚度 `2k`。导向处累计输绳量 `s` 向电机为正。两段伸长分别为 `y + a/2 − s` 和 `d + a/2 + s`。总伸长 `e = y+d+a ≤ 0` 时两端张力同时归零。松绳时的输绳量不唯一。
- 令 `r = exp(−μθ)`，`θ = wrap + wrap_gain × (|qa|+|qb|)`。受拉时允许 `r Tin ≤ Tout ≤ Tin/r`。保持原 `s` 若能满足条件就黏着，否则仅滑到最近边界。正向滑动有 `Tout/Tin = r`，反向滑动有 `Tout/Tin = 1/r`。两者都是张力比。反向比值超过 1 时高张力端也换了方向。
- 出口弹簧在 `max_force` 后力保持恒定。令 `c = max_force/(2k)`，`l = e r/(1+r)`。把试算出口伸长 `u = d + a/2 + s_prev` 投影到 `[max(l, e−c/r), e−min(l, c r)]`，得到 `Tin = 2k(e−u)` 和 `Tout = min(2ku, max_force)`。入口张力可超过出口限幅。该设置不提供真机电机限流保护。
- Dahl 摩擦表示电机侧额外驱动力，`motor_effort = Tin + dahl_force × h`。状态 `h` 随电机位移以 `dahl_length` 为尺度趋向运动方向。允许驱动力带符号。给定行程时它不改变绳张力。
- 补偿器按期望出口伸长与估计的黏着状态选择收线边界、放线边界或保持行程。使用独立的 `estimate` 历史，并按实际达到的限位后行程更新。它是理想位置前馈，没模拟电机惯量、速率和电流环。匹配参数且未限位时的低误差只能说明正逆模型一致。

固定指端、无其他做功端且循环储能相同时，被动模型要求入口净功非负。**手指运动时**还要计入出口端，检查 `∫(Tin dy + Tout dL) ≥ ΔU`，其中 `dL` 表示路长增量。若有预紧，先重复同一路径至状态稳定。单次释放预存弹性能时可出现负入口功。

## 复现与迁移

从仓库根目录执行。第一组无需手模或渲染器。

```bash
.venv/bin/python -m wrist_tendon_lab.check_bowden --device cpu
.venv/bin/python -m wrist_tendon_lab.check_bowden --device cuda:0
.venv/bin/python shadow_hand_tendon_newton/check_physics.py --part bowden
.venv/bin/python flex2_tendon_newton/check_transmission.py
```

回归覆盖双向张力、黏着平台、零摩擦、松弛、移动指端、限幅、补偿及直接卷线接口。随机路径用每步末端张力计算离散功，与分段弹簧储能增量比较。实验报告需重新生成两手的 `bowden` 和 `loaded` 数据，命令见[参数实验](README.md)。

- 日志标识为 `bowden_two_span_v2`。Shadow 的 `history[].bowden` 和 Flex2 的 `history[]` 新增 `inlet_m`、`guide_transport_m`、`tension_in_N`、`tension_out_N`、`motor_effort_N`。旧字段 `history[].tension` 仍为出口张力。
- 每条腱的 `drive.memory` 依次为电机行程、入口行程、输绳量、估计输绳量、归一化 Dahl 状态、估计入口行程。直接卷线函数 `delivered` 的三项历史为电机行程、入口行程、输绳量。切换版本后应重置历史。旧快照和依赖旧状态编码的策略需要重新验证。
- 所有参数均为仿真假设。双段等柔度、固定粗糙导向面和相同静动摩擦系数需要用真机数据检验。用双端张力比拟合时仅选明确滑动且高于噪声的样本。包角未知时只能直接辨识乘积 μθ。
