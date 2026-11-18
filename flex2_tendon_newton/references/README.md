# Flex2 手势参考数据

四个 `.npz` 文件由本项目的 `official_*.py` 记录器使用 Xynova 的发布包生成。数据包含 23 个关节的命令目标、仿真实测角度及时间标签。`grasp.npz` 还包含模拟抓球状态与分组接触力。更多录制细节见 [Flex2 文档](../README.md)。

- `isaacsim.npz` 保存 Isaac Sim 手势。
- `mujoco_v1.npz` 和 `mujoco_demo.npz` 分别保存两个发布包的 MuJoCo 序列。
- `grasp.npz` 保存 Isaac Lab 抓球序列。

重新录制时，记录器写入 `outputs/official/`。运行时优先读取该目录中的本地记录，之后读取这里提供的参考数据。
