# Newton 1.9 等压面法实验方案

[实验报告](README.md) · [交互图解](report.html) · [参考结果](results/validation.json)

实验分三步。先用已知位移验证每个触点的响应，再固定手与球的位姿比较读数，最后让腱驱模型在线求解抓球运动。每一步都保留原生状态位，便于区分无接触、缺参考面和求解失败。

## 环境与输入

从仓库根目录执行。验证环境为 Linux x86-64、Python 3.12、NVIDIA CUDA GPU、Newton **1.9.0rc1**（`ff283c1c`）和 Warp 1.20.0。该环境独立于根目录 `requirements.txt` 中的 Newton 1.8。首次准备会下载约 355 MB 的厂商资产并校验 SHA-256。首次 GPU 运行还会编译 Warp 内核。

```bash
python3.12 -m venv flex2_tendon_newton/.runtime/newton-1.9
PY19=flex2_tendon_newton/.runtime/newton-1.9/bin/python
"$PY19" -m pip install -r dexhand-newton-tactile/newton-1.9/requirements.txt
"$PY19" flex2_tendon_newton/prepare_assets.py
"$PY19" -c 'import newton, warp; from newton.sensors import SensorTactile; print(newton.__version__, warp.__version__, warp.get_device("cuda:0"))'
```

已有同版本环境时，将 `PY19` 指向对应解释器，执行资产准备和导入检查即可。后续命令沿用这个变量。模型采用 Flex2 右手，点位和模块绑定取自 Demo-V1.1.0 的 `module_binding_template.yaml`。脚本以米为长度单位，报告展示毫米。[版本和依赖](requirements.txt) · [资产准备脚本](../../flex2_tendon_newton/prepare_assets.py)

| 控制项 | 设置 |
|---|---|
| 触点与皮层 | 15 模块，312 点。连杆局部坐标与编号沿用厂商布局，法线取自 CAD 外表面。边缘延伸半个模块内最近邻间距中位数，向内挤出 1.5 mm |
| 有符号距离场（SDF） | 皮层和球的最大分辨率分别为 128、64，窄带 ±5 mm。参考面搜索范围 ±0.5 mm，等压面求解容差 0.01 mm |
| 接触材料 | 球半径 40 mm。双方线性压力梯度均为 2 × 10⁷ Pa/m，摩擦系数 0.7 |
| 回放开关 | 仅当状态恰为 `HIT` 时参与滞回，深度大于 0.20 mm 接通，已接通时大于 0.10 mm 保持，其余情况关闭。每段开始时全部关闭 |
| 计算平台 | 归档结果使用 NVIDIA RTX PRO 4500 Blackwell Server Edition，单手，设备 `cuda:0` |

## 一、参考面与逐点压放

以下命令依次完成步骤一和二。生成的数据位于本地 `outputs` 目录，可直接和 [归档结果](results/) 比较。

```bash
"$PY19" flex2_tendon_newton/verify_full_hand_tactile.py \
  --output flex2_tendon_newton/outputs/tactile-1.9
```

1. 对每个模块生成闭合皮层，按原始顺序整组构造一个 `SensorTactile`，将球指定为唯一感测对象。检查每个点能否沿法线投影到未形变皮面，记录零位偏移。
2. 令触点标称位置为 `x`，外法线为 `n`，球半径为 `R`。将球心放在 `x + (R − δ)n`，依次取 `δ = −0.5、0.4、0.8、−0.5 mm`。负值代表留有间隙。每次只评价当前目标点，遍历 312 点。
3. 验收要求为 15 个整模块、312 个有效参考面。每点四次读数均有限，两次分离状态均为 `NONE` 且深度为零，两级压入均为 `HIT` 且满足 `0 < d浅 < d深`。等刚度平面模型给出 0.2 和 0.4 mm 的参考值，曲面结果按实测范围记录。

`presses.npz` 中的 `deformation_m`、`status` 形状为 `(312, 4)`。另存 `levels_mm`、`passed`、`reference_offset_m`、`local_m` 和 `local_normal`。参考面偏移使用此版本 Newton 内部诊断字段，升级引擎时需要复核字段及状态定义。[几何实现](../../flex2_tendon_newton/tactile_skin.py) · [逐点验证程序](../../flex2_tendon_newton/verify_full_hand_tactile.py)

## 二、固定姿态回放

沿用仓库内 Newton 1.8 的两条 `force-stop` 抓取记录。每段 105 帧，30 Hz，共 3.5 秒。按 `body_id` 和 `object_id` 取出连杆与球的刚体位姿，逐帧更新传感器。程序核对模块顺序、所属连杆和局部点坐标。输入轨迹的 SHA-256 写入 `validation.json`，更换轨迹可传 `--recordings` 指定包含下列两个场景子目录的路径。

| 场景 | 固定球心，世界坐标（m） | 输入 |
|---|---|---|
| 手指抓球 | (0.045, 0.025, 0.315) | [fingers/grasp.npz](../outputs/comparison/fingers/grasp.npz) · [元数据](../outputs/comparison/fingers/grasp.json) |
| 掌面贴球 | (0.0463, 0.017, 0.290) | [palm/grasp.npz](../outputs/comparison/palm/grasp.npz) · [元数据](../outputs/comparison/palm/grasp.json) |

验收时确认两份 `deformation_m`、`status`、`contact` 均为 `(105, 312)`，形变有限，`NO_REFERENCE` 次数为零。逐段统计各状态、单帧最多接通点数和 `HIT` 对应的最大形变。核对掌面第 1.00 秒时只取 PT1 的前 112 列。触点和数组均从 0 编号，首帧时间为 1/30 秒。

```bash
"$PY19" - <<'PY'
from pathlib import Path
import numpy as np
from newton.sensors import SensorTactile

out = Path("flex2_tendon_newton/outputs/tactile-1.9")
flags = SensorTactile.Status
for scene in ("fingers", "palm"):
    with np.load(out / f"{scene}.npz") as a:
        s, d, on = a["status"], a["deformation_m"], a["contact"]
        assert s.shape == d.shape == on.shape == (105, 312)
        assert np.isfinite(d).all() and not (s & int(flags.NO_REFERENCE)).any()
        hit = s == int(flags.HIT)
        assert not (on & ~hit).any()
        print(scene, "peak active", on.sum(1).max(), "peak mm", d[hit].max() * 1000)
        print("GEOMETRIC_MISS", np.count_nonzero(s & int(flags.GEOMETRIC_MISS)))
        if scene == "palm":
            frame = np.flatnonzero(np.isclose(a["t_s"], 1.0)).item()
            print("PT1 at 1.00 s", np.flatnonzero(on[frame, :112]))
PY
```

对照组从同一帧和同一触点取 [有限半径探针](../outputs/comparison/aligned-probes/palm.npz) 的 `newton_contact` 和 [TacSL、TacMap](../outputs/comparison/palm/paired.npz) 的 `tacsl_contact`、`tacmap_contact`。这几组读数沿用原始回放各自的几何设置。解释差异时须同时考虑测量定义、法线和皮层几何。

## 三、在线腱驱抓球

```bash
"$PY19" flex2_tendon_newton/demo.py --scene grasp --tactile-1-9 \
  --solver vbd --drive bowden --object fixed --seconds 3.5 \
  --tag full_hand_1_9_grasp
```

使用 [抓取目标](../../flex2_tendon_newton/references/grasp.npz)、默认 `replay` 控制器、指部球位和零重力，开启手内自碰撞。VBD 每帧 128 子步，每子步 40 次迭代。每帧末读取 15 个模块的法向形变和状态。接触面片容量为 131,072。若本地存在 `flex2_tendon_newton/outputs/official/grasp.npz`，程序会优先采用该录制，复现实验时应核对输出的 `reference`。

检查 `flex2_tendon_newton/outputs/full_hand_1_9_grasp.json` 中的 `completed`、`frames`、`taxel_slices` 和 `history`。模块范围为左闭右开，每帧 `tactile_1_9` 含 312 个 `deformation_m` 和 312 个 `status`。确认 105 帧完整、形变和关节角有限、存在正形变、无缺参考面及缓冲溢出。另查运行日志中的溢出提示，逐帧采样只能反映帧末情况。在线求解的接触轨迹会随数值误差变化，按状态分布和深度范围复核。[归档抓取数据](results/full_hand_1_9_grasp.json)

## 状态和判读

| 状态位 | 处理方式 |
|---|---|
| `NONE = 0` | 有效零读数 |
| `HIT = 1` | 仅该位成立时，计入已解形变和滞回开关 |
| `NO_REFERENCE = 2` | 初始化缺少零位，全手覆盖验收失败 |
| `UNRESOLVED = 4` | 未在容差内隔离压力平衡点，保留原始读数和状态 |
| `GEOMETRIC_MISS = 64` | 物体与皮层重叠，但沿搜索线未在两者内部找到可解等压面。读数按下界处理 |
| `DEPTH_LIMIT = 128` | 搜索到深度上限，读数按下界处理 |

状态可按位组合。报告中的原生形变只对应法向位移。刚体合力来自接触面片，逐点三轴载荷需要额外的力分配与实物验证。[Newton 1.9 状态定义](https://github.com/newton-physics/newton/blob/ff283c1ce2279bbcb2a021974d0fe3867e014c97/newton/_src/sensors/sensor_tactile.py#L730)
