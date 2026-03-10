## 快速目标
让 AI 代码代理能快速在此代码库中有效工作：说明主要组件、运行/调试流程、项目约定、以及能直接引用的文件和例子。

## 一句话架构概览
这个子项目以 ROS + gymnasium 环境为中心，核心示例入口为 `examples/scripts/script.py`（和 `script_auto_test.py`），主要职责是：加载推理配置、创建环境（env），使用 ROS 话题发布/回放机械臂轨迹（rosbag），并调用评估入口（`kuavo_eval` / `kuavo_eval_autotest`）。

## 关键文件（优先查看）
- `examples/scripts/script.py`：主运行脚本，处理命令行（--task, --config, --dry_run），信号控制（SIGUSR1/SIGUSR2），bag 回放逻辑，和与 env/robot 的交互。
- `examples/scripts/script_auto_test.py`、`kuavo_auto_test_data_saver.py`：自动测试 / 数据保存示例，展示如何触发评估流程。
- `log/kuavo_humanoid_sdk/kuavo_humanoid_sdk.log`：运行日志位置，检查运行错误的首选处。
- `outputs/`：评估产出（如 `outputs/eval/take_and_place/...`），用于验证端到端流程是否成功。

## 运行 / 调试 快速命令
- 启动示例（必需指定配置文件）：
  python scripts.py --task <go|run|go_run|here_run|back_to_zero|set_joint_angles> --config /path/to/config.yaml
- 调试信息：添加 `-v` 或 `--verbose` 打开详细日志。
- 干运行（不实际控制机器人）：使用 `--dry_run`。
- 进程信号控制（脚本会打印 PID）：
  - 暂停/恢复：kill -USR1 <pid>
  - 停止：kill -USR2 <pid>

## 可发现的设计 / 约定（对代理特别重要）
- 单位约定：配置/外部消息常以“度”为单位，内部控制用弧度；脚本里有 `deg2rad` 与 `clamp_joint_angles` 转换/检查。
- 机械臂自由度：常量 `NUM_JOINTS = 14`，很多方法假设长度为 14 的关节数组。
- env 接口契约（由示例使用，可搜索 `env.`）：
  - `env.which_arm`（'left'/'right'/'both'）决定消息如何被拼接
  - `env.arm_init` / `env.leju_claw_dof_needed` 表示初始/末端执行器细节
  - `env.robot.control_arm_joint_positions(target_positions)`：发布关节命令
  - `env.lejuclaw.control(...)`, `env.qiangnao.control(...)`, `env.pub_eef_joint.publish(...)`
- bag 回放：脚本读取 `go_bag_path`（由推理配置提供），从话题如 `/kuavo_arm_traj`, `/leju_claw_command`, `/control_robot_hand_position` 均匀发布消息。

## 常见故障与排查步骤（可被代理自动执行）
1. 未启动 ROS 节点 / 话题不可见：检查 `rostopic list`、`rostopic echo <topic>`（环境依赖 ROS）。
2. Bag 文件未配置或找不到：检查配置里的 `go_bag_path`，脚本会在启动时警告并跳过 bag 操作。
3. 角度越界：查看日志中的警告，脚本会调用 `clamp_joint_angles` 并记录被限制的关节。
4. 日志追踪：查看 `log/kuavo_humanoid_sdk/kuavo_humanoid_sdk.log` 和运行时输出（`--verbose`）。

## 依赖点（外部/跨组件）
- ROS（rospy、rosbag、std_msgs、std_srvs）: 核心通信层
- gymnasium: 用于创建 `env` 和评估接口
- numpy: 数值处理
- 配置加载在 `configs.deploy.*`（脚本调用 `load_inference_config` / `load_kuavo_env_config`），代理在修改行为前应读取这些配置以保持一致。

## 变更/补丁建议（给代理任务时可直接应用）
- 修改动作发布：优先在 `examples/scripts/script.py` 中的 `_pub_arm_traj`、`_pub_leju_claw`、`_pub_qiangnao` 做小且可测试的调整。
- 添加单元/集成测试：可添加小脚本模拟 `env`（mock）并验证 `_arm_interpolate_joint`、`_move_to_joint_angles` 对边界角度和步数的行为。

## 交付与验证规则（代理提交 PR 时）
- 保持 `NUM_JOINTS` 及单位一致；若改动涉及角度或末端执行器，更新注释並运行一轮 dry_run 检查。
- 修改控制循环或频率（如 `Rate(100)` 或 `time.sleep(0.01)`）时，请在 PR 中说明对实时性的影响并附上回放/模拟的短日志片段。

## 额外参考点（示例片段）
- 话题：`/kuavo_arm_traj`, `/leju_claw_command`, `/control_robot_hand_position`, `/kuavo/pause_state`, `/kuavo/stop_state`
- 关键调用：`kuavo_eval(config_path=..., env=env)`（触发评估流程）

如果这份说明遗漏了你认为关键的文件或工作流，请告诉我要补充的目标（例如：真实的 `configs` 目录路径或 `kuavo_deploy` 包源码），我会合并并迭代更新。
