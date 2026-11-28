# Tabero_X AI 工作流技能

本目录维护 Tabero_X 真机数据到仿真回放、标定和数据发布的项目级 Skill。

## 包含的 Skill

- [批量组装 Replay 数据](taberox-assemble-replay-data/SKILL.md)将 Tacumi 录制数据对齐到目标频率并写出 assembled HDF5。
- [构建 Replay 场景](taberox-build-replay-scene/SKILL.md)配置物体、碰撞、比例和相机。
- [标定触觉传感器](taberox-calibrate-tactile/SKILL.md)管理校准文件和仿真参数。
- [运行真实世界 Replay](taberox-run-replay/SKILL.md)配置并验证单条或批量仿真回放。
- [转换与发布数据](taberox-convert-publish/SKILL.md)生成 LeRobot 数据集并发布到 Hugging Face。

## 按工作选入口

- 有一批 Tacumi 录制时，先用「批量组装 Replay 数据」生成 assembled HDF5。把输出目录、任务 ID、动作类型和采样率交给「运行真实世界 Replay」。
- 换物体、篮子、夹爪或镜头时，先用「构建 Replay 场景」核对 USD、任务 JSON 和相机，再抽样回放。换 Xense 或胶垫时，用「标定触觉传感器」生成并验证左右标定。
- 有回放 HDF5 和视频时，把同一轮的两个输出目录交给「转换与发布数据」。该技能也有从原始录制直接转 LeRobot 的入口。
- 要对照训练数据与 Isaac Sim 推理的力坐标，见[仿真策略的力对齐](taberox-convert-publish/SKILL.md#仿真策略的力对齐)。

## 直接使用

在 Agent 中打开 Tabero_X 仓库。支持项目级 Skill 的 Agent 会读取 `.agents/skills/<skill-name>/SKILL.md`。需要在其他项目中使用时，可在目标 Agent 的 Skill 目录中链接或复制相应文件夹。
