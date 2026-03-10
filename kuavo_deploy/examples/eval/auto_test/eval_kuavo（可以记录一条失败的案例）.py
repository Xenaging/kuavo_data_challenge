import subprocess
import sys
from std_srvs.srv import Trigger, TriggerRequest
from lerobot_patches import custom_patches
from pathlib import Path
import hydra
import gymnasium as gym
import imageio
import numpy
import torch
from tqdm import tqdm
from kuavo_train.wrapper.policy.diffusion.DiffusionPolicyWrapper import CustomDiffusionPolicyWrapper
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.random_utils import set_seed
import datetime
import time
import numpy as np
from geometry_msgs.msg import PoseStamped 
import json
import csv
from omegaconf import DictConfig, ListConfig, OmegaConf
from torchvision.transforms.functional import to_tensor
from std_msgs.msg import Bool, String
import rospy
import threading
from threading import Lock
import traceback
from geometry_msgs.msg import PoseStamped
from configs.deploy.config_inference import load_inference_config
from kuavo_deploy.utils.logging_utils import setup_logger
log_model = setup_logger("model")
log_robot = setup_logger("robot")
from kuavo_deploy.kuavo_env.kuavo_sim_env.KuavoSimEnv import KuavoSimEnv
from kuavo_deploy.kuavo_env.kuavo_real_env.KuavoRealEnv import KuavoRealEnv
# 可视化z的变换
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from threading import Thread
# 新增：弹窗提示（需安装tkinter，若不需要可注释）
try:
    import tkinter as tk
    from tkinter import messagebox
    has_tkinter = True
except ImportError:
    has_tkinter = False
    log_robot.warning("⚠️ 未安装tkinter，将不显示错误弹窗提示")

# 全局变量加锁保护
z_positions = []
time_steps = []
plotting_running = False
data_lock = Lock()  # 用于保护共享数据的锁

# -------------------------- 新增：ROS报警发布者初始化 --------------------------
alarm_pub = None  # 报警话题发布者
def init_alarm_publisher():
    """初始化ROS报警话题发布者"""
    global alarm_pub
    alarm_pub = rospy.Publisher('/kuavo/object_fall_alarm', String, queue_size=10)
    time.sleep(0.5)  # 等待发布者初始化完成
# --------------------------------------------------------------------------

def update_plot(frame):
    """更新实时图表数据"""
    plt.cla()  # 清除当前轴
    with data_lock:  # 确保线程安全
        if len(time_steps) > 0 and len(z_positions) > 0:
            plt.plot(time_steps, z_positions, 'b-', marker='o', markersize=3)
            plt.xlabel('Time (Step)')
            plt.ylabel('Z_pos')
            plt.title('Real-time position change of Z-axis')
            plt.grid(True)
    plt.tight_layout()

def start_plotting():
    """启动实时绘图线程"""
    global plotting_running
    plotting_running = True
    fig = plt.figure(figsize=(10, 6))
    
    # 设置动画更新
    ani = FuncAnimation(fig, update_plot, interval=500)  # 每500ms更新一次
    plt.show()
    
    # 当窗口关闭时停止绘图
    plotting_running = False

def pause_callback(msg):
    if msg.data:
        pause_flag.set()
    else:
        pause_flag.clear()

def stop_callback(msg):
    if msg.data:
        stop_flag.set()

pause_sub = rospy.Subscriber('/kuavo/pause_state', Bool, pause_callback, queue_size=10)
stop_sub = rospy.Subscriber('/kuavo/stop_state', Bool, stop_callback, queue_size=10)
stop_flag = threading.Event()
pause_flag = threading.Event()

def check_control_signals():
    """检查控制信号"""
    # 检查暂停状态
    while pause_flag.is_set():
        log_robot.info("🔄 机械臂运动已暂停")
        time.sleep(0.1)
        if stop_flag.is_set():
            log_robot.info("🛑 机械臂运动被停止")
            return False
    
    # 检查是否需要停止
    if stop_flag.is_set():
        log_robot.info("🛑 收到停止信号，退出机械臂运动")
        return False
        
    return True  # 正常继续

def img_preprocess(image, device="cpu"):
    return to_tensor(image).unsqueeze(0).to(device, non_blocking=True)

def depth_preprocess(depth, device="cpu"):
    return torch.tensor(depth,dtype=torch.float32).unsqueeze(0).to(device, non_blocking=True)

def setup_policy(pretrained_path, policy_type, device=torch.device("cuda")):
    """
    Set up and load the policy model.
    
    Args:
        pretrained_path: Path to the checkpoint
        policy_type: Type of policy ('diffusion' or 'act')
        
    Returns:
        Loaded policy model and device
    """
    
    if device.type == 'cpu':
        log_model.warning("Warning: Using CPU for inference, this may be slow.")
        time.sleep(3)  
    
    if policy_type == 'diffusion':
        policy = CustomDiffusionPolicyWrapper.from_pretrained(Path(pretrained_path),strict=True)
    elif policy_type == 'act':
        policy = ACTPolicy.from_pretrained(Path(pretrained_path),strict=True)
    else:
        raise ValueError(f"Unsupported policy type: {policy_type}")
    
    policy.eval()
    policy.to(device)
    policy.reset()
    # Log model info
    log_model.info(f"Model loaded from {pretrained_path}")
    log_model.info(f"Model n_obs_steps: {policy.config.n_obs_steps}")
    log_model.info(f"Model device: {device}")
    
    return policy

success_evt = threading.Event()
def env_success_callback(msg):
    log_model.info("env_success_callback!")
    if msg.data:
        success_evt.set()

# Globals to store latest tracked positions
latest_object_position = None
latest_object_orientation = None
latest_marker1_position = None
latest_marker2_position = None

def box_grab_callback(msg):
    global latest_object_position, latest_object_orientation
    # 回调触发日志（强制刷新，避免缓冲）
    log_robot.info(f"\n🔔 [回调触发] box_grab_callback 被调用！")
    log_robot.info(f"   接收到的位置：x={msg.pose.position.x}, y={msg.pose.position.y}, z={msg.pose.position.z}")
    log_robot.info(f"   接收到的姿态：x={msg.pose.orientation.x}, y={msg.pose.orientation.y}, z={msg.pose.orientation.z}, w={msg.pose.orientation.w}")
    sys.stdout.flush()  # 强制刷新输出
    p = msg.pose.position
    latest_object_position = [p.x, p.y, p.z]
    latest_object_orientation = [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]

def marker1_callback(msg):
    global latest_marker1_position
    p = msg.pose.position
    latest_marker1_position = [p.x, p.y, p.z]

def marker2_callback(msg):
    global latest_marker2_position
    p = msg.pose.position
    latest_marker2_position = [p.x, p.y, p.z]

def check_rostopics(task):
    topics = {}
    if "task1" in task:
        topics.update({
            "/mujoco/box_grab/pose": "geometry_msgs/PoseStamped",
            "/mujoco/marker1/pose": "geometry_msgs/PoseStamped",
            "/mujoco/marker2/pose": "geometry_msgs/PoseStamped"
        })
    elif "take_and_place" in task:
        # 仅检查有数据的核心话题（避免无意义的警告）
        topics.update({
            "/mujoco/box_grab/pose": "geometry_msgs/PoseStamped"
        })
    log_robot.info(f"检查ROS话题 ({len(topics)}个):")
    log_robot.info("=" * 50)
        
    available = 0
    for topic, msg_type in topics.items():
        try:
            # 动态导入消息类型
            if msg_type == "geometry_msgs/PoseStamped":
                from geometry_msgs.msg import PoseStamped
                msg_class = PoseStamped
            else:
                raise ValueError(f"Unsupported message type: {msg_type}")
            
            # 检查话题
            start_time = time.time()
            rospy.wait_for_message(topic, msg_class, timeout=1.0)
            response_time = time.time() - start_time
            
            log_robot.info(f"✅ {topic} ({response_time:.3f}s)")
            available += 1
            
        except Exception as e:
            log_robot.warning(f"❌ {topic}: {str(e)[:50]}...")
    
    log_robot.info("=" * 50)
    log_robot.info(f"结果: {available}/{len(topics)} 个话题可用")
    return available == len(topics)

# 实时记录物体坐标到CSV文件的函数
def log_object_position_to_csv(file_path, step, position, orientation, timestamp):
    """
    记录物体位置和姿态到CSV文件
    
    Args:
        file_path: CSV文件路径
        step: 当前步骤
        position: 位置坐标 [x, y, z]
        orientation: 姿态 [x, y, z, w]
        timestamp: 时间戳
    """
    # 检查文件是否存在，不存在则创建并写入表头
    file_exists = Path(file_path).exists()
    
    with open(file_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'step', 'timestamp', 
                'object_x', 'object_y', 'object_z',
                'orient_x', 'orient_y', 'orient_z', 'orient_w'
            ])
        
        # 处理可能的None值
        if position is None:
            pos_data = [None, None, None]
        else:
            pos_data = position
            
        if orientation is None:
            orient_data = [None, None, None, None]
        else:
            orient_data = orientation
            
        # 写入数据行
        writer.writerow([
            step, timestamp,
            pos_data[0], pos_data[1], pos_data[2],
            orient_data[0], orient_data[1], orient_data[2], orient_data[3]
        ])

# -------------------------- 新增：错误反应核心函数 --------------------------
def conveyor_belt_fall_reaction(env, output_directory, episode, current_frame_map):
    """传送带阶段倒下的反应：急停 + 保存截图 + 发布报警"""
    log_robot.error("🚨 执行传送带阶段倒下反应逻辑")
    
    # 1. 机械臂立即停止运动
    if hasattr(env, 'stop_arm'):
        env.stop_arm()  # 若环境有停止接口，直接调用
    else:
        log_robot.warning("⚠️ 环境无stop_arm接口，通过设置停止标志位急停")
        stop_flag.set()  # 触发控制信号检查，强制停止
    
    # 2. 发布ROS报警话题
    if alarm_pub is not None:
        alarm_msg = f"CONVEYOR_BELT_FALL;EPISODE:{episode};TIME:{datetime.datetime.now().isoformat()}"
        alarm_pub.publish(alarm_msg)
        log_robot.info(f"📢 已发布报警消息：{alarm_msg}")
    
    # 3. 保存现场截图（取最后一帧相机图像）
    for cam, frames in current_frame_map.items():
        if frames:
            last_frame = frames[-1]
            screenshot_path = output_directory / f"fall_screenshot_ep{episode}_{cam}.png"
            imageio.imwrite(str(screenshot_path), (last_frame * 255).astype(np.uint8))
            log_robot.info(f"📸 现场截图已保存至：{screenshot_path}")

def weighing_platform_fall_reaction(env, output_directory, episode, current_frame_map, steps_records):
    """称重台阶段倒下的反应：回归安全位置 + 保存故障片段 + 发布报警"""
    log_robot.error("🚨 执行称重台阶段倒下反应逻辑")
    
    # 1. 机械臂回归安全位置（若环境支持）
    if hasattr(env, 'move_to_safe_position'):
        log_robot.info("🏃 机械臂正在回归安全位置...")
        env.move_to_safe_position()
        log_robot.info("✅ 机械臂已回归安全位置")
    else:
        log_robot.warning("⚠️ 环境无move_to_safe_position接口，仅执行急停")
        if hasattr(env, 'stop_arm'):
            env.stop_arm()
        else:
            stop_flag.set()
    
    # 2. 发布ROS报警话题
    if alarm_pub is not None:
        alarm_msg = f"WEIGHING_PLATFORM_FALL;EPISODE:{episode};TIME:{datetime.datetime.now().isoformat()}"
        alarm_pub.publish(alarm_msg)
        log_robot.info(f"📢 已发布报警消息：{alarm_msg}")
    
    # 3. 保存故障前后5步的视频片段（便于分析）
    fault_step = len(steps_records)
    start_step = max(0, fault_step - 5)
    end_step = min(len(steps_records), fault_step + 5)
    for cam, frames in current_frame_map.items():
        if frames and len(frames) > end_step:
            fault_frames = frames[start_step:end_step]
            fault_video_path = output_directory / f"fall_fault_video_ep{episode}_{cam}.mp4"
            imageio.mimsave(str(fault_video_path), fault_frames, fps=10)
            log_robot.info(f"🎥 故障片段（Step {start_step}-{end_step}）已保存至：{fault_video_path}")

def show_error_popup(error_title, error_msg):
    """显示错误弹窗（可选）"""
    if has_tkinter:
        # 新建线程避免阻塞ROS节点
        def popup_thread():
            root = tk.Tk()
            root.withdraw()  # 隐藏主窗口
            messagebox.showerror(error_title, error_msg)
            root.destroy()
        Thread(target=popup_thread, daemon=True).start()
# --------------------------------------------------------------------------

def main(config_path: str, episode: int):
    global plotting_running
    try:
        if not rospy.core.is_initialized():
            rospy.init_node(f"kuavo_eval_task2_ep{episode}", anonymous=True, disable_signals=True)
            log_robot.info("✅ 手动初始化ROS节点成功")
        else:
            log_robot.info(f"ℹ️ ROS节点已存在：{rospy.get_name()}")
        
        # -------------------------- 初始化报警发布者 --------------------------
        init_alarm_publisher()
        # --------------------------------------------------------------------------
        
        # 加载配置
        cfg = load_inference_config(config_path)
        use_delta = cfg.use_delta
        seed = cfg.seed
        policy_type = cfg.policy_type
        task = cfg.task
        method = cfg.method
        timestamp = cfg.timestamp
        epoch = cfg.epoch
        env_name = cfg.env_name
        pretrained_path = Path(f"outputs/train/{task}/{method}/{timestamp}/epoch{epoch}")
        output_directory = Path(f"outputs/eval/{task}/{method}/{timestamp}/epoch{epoch}")
        output_directory.mkdir(parents=True, exist_ok=True)
        # 创建物体坐标日志文件路径
        object_pos_log_path = output_directory / f"object_position_episode_{episode}.csv"
        log_robot.info(f"物体坐标日志文件将保存至: {object_pos_log_path}")
        # 创建JSON结果文件路径
        json_file_path = output_directory / "evaluation_autotest.json"
        # 设置随机种子
        set_seed(seed=seed)
        # 选择计算设备
        device = torch.device(cfg.device)
        
        # -------------------------- 物体倒下检测配置 --------------------------
        z_diff_threshold = 0.05    # 初始与最终Z轴差值阈值（小于此值判定为倒下）
        z_stage_threshold = 1.05   # 阶段区分阈值（超过则代表进入称重台阶段）
        no_pos_data_threshold = 10 # 未获取位置数据的最大容忍步骤
        # --------------------------------------------------------------------------
        
        # 加载策略模型
        policy = setup_policy(pretrained_path, policy_type, device)
        # 初始化环境
        max_episode_steps = cfg.max_episode_steps
        env = gym.make(
            env_name,
            max_episode_steps=max_episode_steps,
            config_path=config_path,
        )
        # 订阅成功信号
        rospy.Subscriber("/simulator/success", Bool, env_success_callback)
        start_service = rospy.ServiceProxy('/simulator/start', Trigger)
        
        # 根据任务类型订阅不同话题
        if "task1" in task:
            rospy.Subscriber("/mujoco/box_grab/pose", PoseStamped, box_grab_callback)
            rospy.Subscriber("/mujoco/marker1/pose", PoseStamped, marker1_callback)
            rospy.Subscriber("/mujoco/marker2/pose", PoseStamped, marker2_callback)
        elif "take_and_place" in task:
            sub_box_grab = rospy.Subscriber("/mujoco/box_grab/pose", PoseStamped, box_grab_callback)
            log_robot.info(f"📢 已创建订阅对象：{sub_box_grab}")
            log_robot.info(f"📢 订阅的话题名：{sub_box_grab.name}")
            log_robot.info(f"📢 订阅的消息类型：{sub_box_grab.data_class._type}")
            
            # 检查当前节点的所有订阅
            all_subs = rospy.get_published_topics()
            log_robot.info(f"\n📋 当前节点所有订阅的话题：{[t[0] for t in all_subs if 'box_grab' in t[0]]}")
            
            # 检查话题是否有发布者
            try:
                pub_info = subprocess.check_output(["rostopic", "info", "/mujoco/box_grab/pose"]).decode()
                log_robot.info(f"\n📡 /mujoco/box_grab/pose 话题信息：\n{pub_info}")
            except Exception as e:
                log_robot.error(f"❌ 读取话题信息失败：{e}")
        # 检查ROS话题可用性
        check_rostopics(task)
        # 启动绘图线程
        plot_thread = Thread(target=start_plotting, daemon=True)
        plot_thread.start()
        time.sleep(1)  # 等待绘图线程启动
        # 初始化 episode 记录
        episode_record = {
            "episode_index": episode,
            "marker1_position": latest_marker1_position,
            "marker2_position": latest_marker2_position,
            "timestamp": datetime.datetime.now().isoformat(),
        }
        # 验证策略与环境的兼容性
        log_model.info(f"policy.config.input_features: {policy.config.input_features}")
        log_robot.info(f"env.observation_space: {env.observation_space}")
        log_model.info(f"policy.config.output_features: {policy.config.output_features}")
        log_robot.info(f"env.action_space: {env.action_space}")
        # 重置策略和环境
        policy.reset()
        numpy_observation, info = env.reset(seed=seed)
        start_service(TriggerRequest())
        # 准备收集数据
        rewards = []
        cam_keys = [k for k in numpy_observation.keys() if "images" in k or "depth" in k]
        frame_map = {k: [] for k in cam_keys}
        steps_records = []
        step = 0
        done = False
        
        # 初始化Z轴数据记录
        z_initial = None  # 物体初始Z轴位置
        z_max = 0.0       # 全程最大Z轴位置
        
        while not done:
            # 检查控制信号
            if not check_control_signals():
                log_robot.info("🛑 收到停止信号，退出机械臂运动")
                break
            
            start_time = time.time()
            current_timestamp = datetime.datetime.now().isoformat()
            
            # 记录当前步骤的物体坐标
            log_object_position_to_csv(
                object_pos_log_path,
                step,
                latest_object_position,
                latest_object_orientation,
                current_timestamp
            )
            
            # 关键数据记录
            # 记录初始Z轴位置（取前3步的平均值，避免异常值）
            if step < 3 and latest_object_position is not None:
                current_z = latest_object_position[2]
                if z_initial is None:
                    z_initial = [current_z]
                else:
                    z_initial.append(current_z)
                # 步骤3时计算初始位置平均值
                if step == 2:
                    z_initial = np.mean(z_initial)
                    log_robot.info(f"📌 物体初始Z轴位置（前3步平均）：{z_initial:.4f}")
            
            # 记录全程最大Z轴位置
            if latest_object_position is not None:
                current_z = latest_object_position[2]
                if current_z > z_max:
                    z_max = current_z
                    log_robot.debug(f"📈 全程最大Z轴位置更新：{z_max:.4f}（Step {step}）")
            
            # 检测是否长时间未获取到物体位置数据
            if step > no_pos_data_threshold and latest_object_position is None:
                error_msg = f"❌ 未获取到物体位置数据（超过{no_pos_data_threshold}步），程序退出"
                log_robot.error(error_msg)
                episode_record["error"] = error_msg
                episode_record["success"] = False
                episode_record["step_count"] = step
                # 保存结果文件
                data = {}
                if json_file_path.exists():
                    try:
                        with open(json_file_path, "r") as f:
                            data = json.load(f)
                    except Exception:
                        data = {}
                if "episodes" not in data:
                    data = {"task": task, "episode_num": 0, "episodes": []}
                data["episodes"].append(episode_record)
                data["episode_num"] = len(data["episodes"])
                with open(json_file_path, "w") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                # 清理资源后退出
                plotting_running = False
                plt.close('all')
                sys.exit(1)
            
            # 更新Z轴位置图表数据
            if latest_object_position is not None:
                z_pos = latest_object_position[2]  # 获取z轴位置
                with data_lock:  # 线程安全写入
                    z_positions.append(z_pos)
                    time_steps.append(step)
                log_robot.info(f"Step {step} - 物体Z轴位置: {z_pos:.4f}")
            # 准备观测数据
            observation = {}
            for k, v in numpy_observation.items():
                if "images" in k:
                    observation[k] = img_preprocess(v, device=device)
                    # 记录相机帧（用于后续截图/视频保存）
                    frame_map[k].append(observation[k].squeeze(0).cpu().numpy().transpose(1, 2, 0))
                elif "state" in k:
                    observation[k] = torch.from_numpy(v).float().unsqueeze(0).to(device, non_blocking=True)
                elif "depth" in k:
                    observation[k] = depth_preprocess(v, device=device)
                    # 记录深度图（可选）
                    frame_map[k].append(observation[k].squeeze(0).cpu().numpy())
            # 选择动作
            with torch.inference_mode():
                action = policy.select_action(observation)
            numpy_action = action.squeeze(0).cpu().numpy()
            log_model.debug(f"numpy_action: {numpy_action}")
            # 动作裁剪
            if use_delta:
                if env.real:
                    if env.which_arm == "both":
                        for i in [(0, 7), (8, 15)]:
                            numpy_action[i[0]:i[1]] = np.clip(numpy_action[i[0]:i[1]], -0.05, 0.05) + env.start_state[i[0]:i[1]]
                        env.start_state = np.concatenate([
                            np.clip(numpy_action[0:7], env.action_space.low[0:7], env.action_space.high[0:7]),
                            np.clip(numpy_action[8:15], env.action_space.low[8:15], env.action_space.high[8:15])
                        ])
                    else:
                        numpy_action[:7] = np.clip(numpy_action[:7], -0.05, 0.05) + env.start_state[:7]
                        env.start_state = np.clip(numpy_action[:7], env.action_space.low[:7], env.action_space.high[:7])
                else:
                    if env.which_arm == "both":
                        numpy_action[:7] = np.clip(numpy_action[:7], -0.1, 0.1)
                        numpy_action[8:15] = np.clip(numpy_action[8:15], -0.1, 0.1)
                        numpy_action[7] = np.clip(numpy_action[7], -0.05, 0.05)
                        numpy_action[15] = np.clip(numpy_action[15], -0.05, 0.05)
                        numpy_action += numpy_observation["observation.state"]
            # 执行动作
            numpy_observation, reward, terminated, truncated, info = env.step(numpy_action)
            rewards.append(reward)
            # 记录步骤数据
            js = numpy_observation.get("observation.state", None)
            joint_list = js.tolist() if isinstance(js, np.ndarray) else None
            steps_records.append({
                "object_position": latest_object_position,
                "object_orientation": latest_object_orientation,
                "joint_state": joint_list,
                "action": numpy_action.tolist(),
                "reward": reward,
                "done": done
            })
            # 检查是否结束
            done = terminated | truncated | success_evt.is_set()
            step += 1
            end_time = time.time()
            log_model.info(f"Step {step} time: {end_time - start_time:.3f}s")
        
        # 记录最后一步的物体坐标
        log_object_position_to_csv(
            object_pos_log_path,
            step,
            latest_object_position,
            latest_object_orientation,
            datetime.datetime.now().isoformat()
        )
        
        # -------------------------- 物体倒下判断与反应逻辑 --------------------------
        log_robot.info("\n" + "="*60)
        log_robot.info("📊 物体Z轴数据汇总：")
        log_robot.info(f"   初始Z轴位置：{z_initial:.4f}")
        log_robot.info(f"   最终Z轴位置：{latest_object_position[2]:.4f}" if latest_object_position else "   最终Z轴位置：无数据")
        log_robot.info(f"   全程最大Z轴位置：{z_max:.4f}")
        log_robot.info(f"   初始-最终Z轴差值（绝对值）：{abs(latest_object_position[2] - z_initial):.4f}" if (latest_object_position and z_initial is not None) else "   无法计算Z轴差值")
        log_robot.info("="*60)
        
        # 执行倒下判断
        if z_initial is not None and latest_object_position is not None:
            z_diff = abs(latest_object_position[2] - z_initial)
            # 差值小于0.05，判定为物体倒下
            if z_diff < z_diff_threshold:
                # 根据最大Z轴位置区分倒下阶段
                if z_max < z_stage_threshold:
                    error_title = "传送带阶段倒下"
                    error_msg = f"物体在传送带阶段倒下！\n初始Z轴：{z_initial:.4f}\n最终Z轴：{latest_object_position[2]:.4f}\n差值：{z_diff:.4f} < 阈值{z_diff_threshold}\n全程最大Z轴：{z_max:.4f} < {z_stage_threshold}"
                    error_type = "conveyor_belt_fall"
                    
                    # 执行传送带阶段倒下反应
                    conveyor_belt_fall_reaction(env, output_directory, episode, frame_map)
                else:
                    error_title = "称重台阶段倒下"
                    error_msg = f"物体在称重台阶段倒下！\n初始Z轴：{z_initial:.4f}\n最终Z轴：{latest_object_position[2]:.4f}\n差值：{z_diff:.4f} < 阈值{z_diff_threshold}\n全程最大Z轴：{z_max:.4f} ≥ {z_stage_threshold}"
                    error_type = "weighing_platform_fall"
                    
                    # 执行称重台阶段倒下反应
                    weighing_platform_fall_reaction(env, output_directory, episode, frame_map, steps_records)
                
                # 输出错误日志并保存结果
                log_robot.error(error_msg)
                episode_record.update({
                    "error": error_msg,
                    "error_type": error_type,
                    "success": False,
                    "step_count": step,
                    "z_initial": z_initial,
                    "z_final": latest_object_position[2],
                    "z_max": z_max,
                    "z_diff": z_diff
                })
                
                # 显示错误弹窗（可选）
                show_error_popup(error_title, error_msg)
                
                # 保存JSON结果文件
                data = {}
                if json_file_path.exists():
                    try:
                        with open(json_file_path, "r") as f:
                            data = json.load(f)
                    except Exception:
                        data = {}
                if "episodes" not in data:
                    data = {"task": task, "episode_num": 0, "episodes": []}
                data["episodes"].append(episode_record)
                data["episode_num"] = len(data["episodes"])
                with open(json_file_path, "w") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                
                # 清理资源后报错退出
                plotting_running = False
                plt.close('all')
                sys.exit(1)
        # --------------------------------------------------------------------------
        
        # 主循环结束后，添加图像保存逻辑
        with data_lock:
            if len(time_steps) > 0 and len(z_positions) > 0:
                # 创建保存用的图表（补充这部分）
                save_fig = plt.figure(figsize=(10, 6))
                plt.plot(time_steps, z_positions, 'b-', marker='o', markersize=3)
                plt.xlabel('Time (Step)')
                plt.ylabel('Z_pos')
                plt.title('Real-time position change of Z-axis')
                plt.grid(True)
                plt.tight_layout()
                
                # 保存图像到输出目录
                z_plot_path = output_directory / f"z_position_episode_{episode}.png"
                save_fig.savefig(z_plot_path, dpi=500, bbox_inches='tight')
                log_robot.info(f"Z轴位置变化图已保存至: {z_plot_path}")
                plt.close(save_fig)  # 关闭图表释放资源
            else:
                log_robot.warning("没有有效的Z轴位置数据，未保存图像")
        # 保存视频（循环结束后）
        fps = env.ros_rate if hasattr(env, 'ros_rate') else 30
        for cam in cam_keys:
            frames = frame_map[cam]
            if frames:
                output_path = output_directory / f"rollout_{episode}_{cam}.mp4"
                imageio.mimsave(str(output_path), frames, fps=fps)
        # 保存视频（容错）
        fps = env.ros_rate if hasattr(env, 'ros_rate') else 30
        for cam in cam_keys:
            frames = frame_map[cam]
            if frames:  # 只保存有数据的视频
                output_path = output_directory / f"rollout_{episode}_{cam}.mp4"
                imageio.mimsave(str(output_path), frames, fps=fps)
        # 构建episode记录
        success = success_evt.is_set()
        episode_record.update({
            "success": bool(success),
            "step_count": len(steps_records),
            "steps": steps_records,
            # 新增Z轴关键数据记录（成功案例也保留）
            "z_initial": z_initial,
            "z_final": latest_object_position[2] if latest_object_position else None,
            "z_max": z_max,
            "z_diff": abs(latest_object_position[2] - z_initial) if (latest_object_position and z_initial is not None) else None
        })
        # 保存轨迹
        traj_save_path = output_directory / f"trajectory_episode_{episode}.json"
        with open(traj_save_path, "w") as f:
            json.dump(steps_records, f, indent=2, ensure_ascii=False)
        log_robot.info(f"轨迹已保存至: {traj_save_path}")
        # 更新JSON结果文件
        data = {}
        if json_file_path.exists():
            try:
                with open(json_file_path, "r") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        if "episodes" not in data:
            data = {"task": task, "episode_num": 0, "episodes": []}
        data["episodes"].append(episode_record)
        data["episode_num"] = len(data["episodes"])
        with open(json_file_path, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        # 清理绘图资源
        plotting_running = False
        plt.close('all')
        
        sys.exit(0 if success else 1)
    except Exception as e:
        log_robot.error(f"程序发生错误: {str(e)}")
        log_robot.error(traceback.format_exc())
        # 错误时清理资源
        plotting_running = False
        plt.close('all')
        sys.exit(1)

def kuavo_eval(config_path: Path, episode: int):
    main(config_path, episode)

if __name__=="__main__":
    config_path = Path("/home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge/configs/deploy/kuavo_sim_env.yaml")
    main(config_path, 1)