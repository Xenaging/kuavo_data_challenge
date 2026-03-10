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
# 弹窗提示（需安装tkinter，若不需要可注释）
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

# ROS报警发布者初始化
alarm_pub = None
def init_alarm_publisher():
    global alarm_pub
    alarm_pub = rospy.Publisher('/kuavo/object_fall_alarm', String, queue_size=10)
    time.sleep(0.5)

def update_plot(frame):
    """更新实时图表数据"""
    plt.cla()
    with data_lock:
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
    ani = FuncAnimation(fig, update_plot, interval=500)
    plt.show()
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
    while pause_flag.is_set():
        log_robot.info("🔄 机械臂运动已暂停")
        time.sleep(0.1)
        if stop_flag.is_set():
            log_robot.info("🛑 机械臂运动被停止")
            return False
    if stop_flag.is_set():
        log_robot.info("🛑 收到停止信号，退出机械臂运动")
        return False
    return True

def img_preprocess(image, device="cpu"):
    return to_tensor(image).unsqueeze(0).to(device, non_blocking=True)

def depth_preprocess(depth, device="cpu"):
    return torch.tensor(depth,dtype=torch.float32).unsqueeze(0).to(device, non_blocking=True)

def setup_policy(pretrained_path, policy_type, device=torch.device("cuda")):
    """加载策略模型"""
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
    log_model.info(f"Model loaded from {pretrained_path}")
    log_model.info(f"Model n_obs_steps: {policy.config.n_obs_steps}")
    log_model.info(f"Model device: {device}")
    return policy

success_evt = threading.Event()
def env_success_callback(msg):
    log_model.info("env_success_callback!")
    if msg.data:
        success_evt.set()

# 全局变量存储物体位置
latest_object_position = None
latest_object_orientation = None
latest_marker1_position = None
latest_marker2_position = None

def box_grab_callback(msg):
    global latest_object_position, latest_object_orientation
    log_robot.info(f"\n🔔 [回调触发] box_grab_callback 被调用！")
    log_robot.info(f"   接收到的位置：x={msg.pose.position.x}, y={msg.pose.position.y}, z={msg.pose.position.z}")
    log_robot.info(f"   接收到的姿态：x={msg.pose.orientation.x}, y={msg.pose.orientation.y}, z={msg.pose.orientation.z}, w={msg.pose.orientation.w}")
    sys.stdout.flush()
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
    """检查ROS话题可用性"""
    topics = {}
    if "task1" in task:
        topics.update({
            "/mujoco/box_grab/pose": "geometry_msgs/PoseStamped",
            "/mujoco/marker1/pose": "geometry_msgs/PoseStamped",
            "/mujoco/marker2/pose": "geometry_msgs/PoseStamped"
        })
    elif "take_and_place" in task:
        topics.update({"/mujoco/box_grab/pose": "geometry_msgs/PoseStamped"})
    log_robot.info(f"检查ROS话题 ({len(topics)}个):")
    log_robot.info("=" * 50)
    available = 0
    for topic, msg_type in topics.items():
        try:
            if msg_type == "geometry_msgs/PoseStamped":
                from geometry_msgs.msg import PoseStamped
                msg_class = PoseStamped
            else:
                raise ValueError(f"Unsupported message type: {msg_type}")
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

def log_object_position_to_csv(file_path, step, position, orientation, timestamp):
    """记录物体坐标到CSV"""
    file_exists = Path(file_path).exists()
    with open(file_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'step', 'timestamp', 'object_x', 'object_y', 'object_z',
                'orient_x', 'orient_y', 'orient_z', 'orient_w'
            ])
        pos_data = position if position is not None else [None, None, None]
        orient_data = orientation if orientation is not None else [None, None, None, None]
        writer.writerow([
            step, timestamp,
            pos_data[0], pos_data[1], pos_data[2],
            orient_data[0], orient_data[1], orient_data[2], orient_data[3]
        ])

# -------------------------- 新增：失败记录保存函数 --------------------------
def save_failure_record(failure_file_path, task, episode_record):
    """保存失败记录到独立文件"""
    # 读取已有失败记录
    if Path(failure_file_path).exists():
        try:
            with open(failure_file_path, "r") as f:
                failure_data = json.load(f)
        except Exception:
            failure_data = {"task": task, "episode_num": 0, "episodes": []}
    else:
        failure_data = {"task": task, "episode_num": 0, "episodes": []}
    
    # 更新失败记录（确保task一致）
    failure_data["task"] = task
    failure_data["episodes"].append(episode_record)
    failure_data["episode_num"] = len(failure_data["episodes"])
    
    # 保存文件
    with open(failure_file_path, "w") as f:
        json.dump(failure_data, f, ensure_ascii=False, indent=2)
    log_robot.info(f"❌ 失败记录已保存至：{failure_file_path}")
# --------------------------------------------------------------------------

def conveyor_belt_fall_reaction(env, output_directory, episode, current_frame_map):
    """传送带阶段倒下反应"""
    log_robot.error("🚨 执行传送带阶段倒下反应逻辑")
    if hasattr(env, 'stop_arm'):
        env.stop_arm()
    else:
        log_robot.warning("⚠️ 环境无stop_arm接口，通过停止标志位急停")
        stop_flag.set()
    if alarm_pub is not None:
        alarm_msg = f"CONVEYOR_BELT_FALL;EPISODE:{episode};TIME:{datetime.datetime.now().isoformat()}"
        alarm_pub.publish(alarm_msg)
        log_robot.info(f"📢 已发布报警消息：{alarm_msg}")
    for cam, frames in current_frame_map.items():
        if frames:
            last_frame = frames[-1]
            screenshot_path = output_directory / f"fall_screenshot_ep{episode}_{cam}.png"
            imageio.imwrite(str(screenshot_path), (last_frame * 255).astype(np.uint8))
            log_robot.info(f"📸 现场截图已保存至：{screenshot_path}")

def weighing_platform_fall_reaction(env, output_directory, episode, current_frame_map, steps_records):
    """称重台阶段倒下反应"""
    log_robot.error("🚨 执行称重台阶段倒下反应逻辑")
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
    if alarm_pub is not None:
        alarm_msg = f"WEIGHING_PLATFORM_FALL;EPISODE:{episode};TIME:{datetime.datetime.now().isoformat()}"
        alarm_pub.publish(alarm_msg)
        log_robot.info(f"📢 已发布报警消息：{alarm_msg}")
    fault_step = len(steps_records)
    start_step = max(0, fault_step - 5)
    end_step = min(len(steps_records), fault_step + 5)
    for cam, frames in current_frame_map.items():
        if frames and len(frames) > end_step:
            fault_frames = frames[start_step:end_step]
            fault_video_path = output_directory / f"fall_fault_video_ep{episode}_{cam}.mp4"
            imageio.mimsave(str(fault_video_path), fault_frames, fps=10)
            log_robot.info(f"🎥 故障片段已保存至：{fault_video_path}")

def show_error_popup(error_title, error_msg):
    """显示错误弹窗"""
    if has_tkinter:
        def popup_thread():
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(error_title, error_msg)
            root.destroy()
        Thread(target=popup_thread, daemon=True).start()

def main(config_path: str, episode: int):
    global plotting_running
    try:
        if not rospy.core.is_initialized():
            rospy.init_node(f"kuavo_eval_task2_ep{episode}", anonymous=True, disable_signals=True)
            log_robot.info("✅ 手动初始化ROS节点成功")
        else:
            log_robot.info(f"ℹ️ ROS节点已存在：{rospy.get_name()}")
        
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
        
        # -------------------------- 关键：失败记录文件路径 --------------------------
        failure_file_path = output_directory / "failure_records.json"  # 独立失败记录文件
        # --------------------------------------------------------------------------
        
        object_pos_log_path = output_directory / f"object_position_episode_{episode}.csv"
        log_robot.info(f"物体坐标日志文件将保存至: {object_pos_log_path}")
        json_file_path = output_directory / "evaluation_autotest.json"
        set_seed(seed=seed)
        device = torch.device(cfg.device)
        
        # 倒下检测配置
        z_diff_threshold = 0.05
        z_stage_threshold = 1.05
        no_pos_data_threshold = 10
        
        # 初始化组件
        init_alarm_publisher()
        policy = setup_policy(pretrained_path, policy_type, device)
        max_episode_steps = cfg.max_episode_steps
        env = gym.make(
            env_name,
            max_episode_steps=max_episode_steps,
            config_path=config_path,
        )
        rospy.Subscriber("/simulator/success", Bool, env_success_callback)
        start_service = rospy.ServiceProxy('/simulator/start', Trigger)
        
        # 订阅话题
        if "task1" in task:
            rospy.Subscriber("/mujoco/box_grab/pose", PoseStamped, box_grab_callback)
            rospy.Subscriber("/mujoco/marker1/pose", PoseStamped, marker1_callback)
            rospy.Subscriber("/mujoco/marker2/pose", PoseStamped, marker2_callback)
        elif "take_and_place" in task:
            sub_box_grab = rospy.Subscriber("/mujoco/box_grab/pose", PoseStamped, box_grab_callback)
            log_robot.info(f"📢 已创建订阅对象：{sub_box_grab}")
            log_robot.info(f"📢 订阅的话题名：{sub_box_grab.name}")
            log_robot.info(f"📢 订阅的消息类型：{sub_box_grab.data_class._type}")
            all_subs = rospy.get_published_topics()
            log_robot.info(f"\n📋 当前节点所有订阅的话题：{[t[0] for t in all_subs if 'box_grab' in t[0]]}")
            try:
                pub_info = subprocess.check_output(["rostopic", "info", "/mujoco/box_grab/pose"]).decode()
                log_robot.info(f"\n📡 /mujoco/box_grab/pose 话题信息：\n{pub_info}")
            except Exception as e:
                log_robot.error(f"❌ 读取话题信息失败：{e}")
        
        check_rostopics(task)
        plot_thread = Thread(target=start_plotting, daemon=True)
        plot_thread.start()
        time.sleep(1)
        
        # 初始化episode记录
        episode_record = {
            "episode_index": episode,  # 明确标注是第几轮
            "marker1_position": latest_marker1_position,
            "marker2_position": latest_marker2_position,
            "timestamp": datetime.datetime.now().isoformat(),
        }
        
        # 验证兼容性
        log_model.info(f"policy.config.input_features: {policy.config.input_features}")
        log_robot.info(f"env.observation_space: {env.observation_space}")
        log_model.info(f"policy.config.output_features: {policy.config.output_features}")
        log_robot.info(f"env.action_space: {env.action_space}")
        
        # 重置并初始化数据
        policy.reset()
        numpy_observation, info = env.reset(seed=seed)
        start_service(TriggerRequest())
        rewards = []
        cam_keys = [k for k in numpy_observation.keys() if "images" in k or "depth" in k]
        frame_map = {k: [] for k in cam_keys}
        steps_records = []
        step = 0
        done = False
        z_initial = None  # 初始Z轴位置
        z_max = 0.0       # 全程最大Z轴位置
        
        while not done:
            if not check_control_signals():
                log_robot.info("🛑 收到停止信号，退出机械臂运动")
                break
            
            start_time = time.time()
            current_timestamp = datetime.datetime.now().isoformat()
            
            # 记录坐标
            log_object_position_to_csv(
                object_pos_log_path,
                step,
                latest_object_position,
                latest_object_orientation,
                current_timestamp
            )
            
            # 记录初始Z轴（前3步平均）
            if step < 3 and latest_object_position is not None:
                current_z = latest_object_position[2]
                z_initial = [current_z] if z_initial is None else z_initial + [current_z]
                if step == 2:
                    z_initial = np.mean(z_initial)
                    log_robot.info(f"📌 物体初始Z轴位置（前3步平均）：{z_initial:.4f}")
            
            # 记录最大Z轴
            if latest_object_position is not None:
                current_z = latest_object_position[2]
                z_max = max(z_max, current_z)
                log_robot.debug(f"📈 全程最大Z轴位置更新：{z_max:.4f}（Step {step}）")
            
            # 检测无位置数据
            if step > no_pos_data_threshold and latest_object_position is None:
                error_msg = f"❌ 未获取到物体位置数据（超过{no_pos_data_threshold}步），程序退出"
                log_robot.error(error_msg)
                episode_record["error"] = error_msg
                episode_record["success"] = False
                episode_record["step_count"] = step
                # 保存到失败文件
                save_failure_record(failure_file_path, task, episode_record)
                # 保存到普通结果文件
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
                # 清理退出
                plotting_running = False
                plt.close('all')
                sys.exit(1)
            
            # 更新图表数据
            if latest_object_position is not None:
                z_pos = latest_object_position[2]
                with data_lock:
                    z_positions.append(z_pos)
                    time_steps.append(step)
                log_robot.info(f"Step {step} - 物体Z轴位置: {z_pos:.4f}")
            
            # 准备观测数据
            observation = {}
            for k, v in numpy_observation.items():
                if "images" in k:
                    observation[k] = img_preprocess(v, device=device)
                    frame_map[k].append(observation[k].squeeze(0).cpu().numpy().transpose(1, 2, 0))
                elif "state" in k:
                    observation[k] = torch.from_numpy(v).float().unsqueeze(0).to(device, non_blocking=True)
                elif "depth" in k:
                    observation[k] = depth_preprocess(v, device=device)
                    frame_map[k].append(observation[k].squeeze(0).cpu().numpy())
            
            # 选择并执行动作
            with torch.inference_mode():
                action = policy.select_action(observation)
            numpy_action = action.squeeze(0).cpu().numpy()
            log_model.debug(f"numpy_action: {numpy_action}")
            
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
            
            # 检查结束条件
            done = terminated | truncated | success_evt.is_set()
            step += 1
            end_time = time.time()
            log_model.info(f"Step {step} time: {end_time - start_time:.3f}s")
        
        # 记录最后一步坐标
        log_object_position_to_csv(
            object_pos_log_path,
            step,
            latest_object_position,
            latest_object_orientation,
            datetime.datetime.now().isoformat()
        )
        
        # -------------------------- 物体倒下判断与失败记录 --------------------------
        log_robot.info("\n" + "="*60)
        log_robot.info("📊 物体Z轴数据汇总：")
        log_robot.info(f"   初始Z轴位置：{z_initial:.4f}" if z_initial is not None else "   初始Z轴位置：无数据")
        log_robot.info(f"   最终Z轴位置：{latest_object_position[2]:.4f}" if latest_object_position else "   最终Z轴位置：无数据")
        log_robot.info(f"   全程最大Z轴位置：{z_max:.4f}")
        if z_initial is not None and latest_object_position is not None:
            z_diff = abs(latest_object_position[2] - z_initial)
            log_robot.info(f"   初始-最终Z轴差值（绝对值）：{z_diff:.4f}")
        log_robot.info("="*60)
        
        # 执行倒下判断
        if z_initial is not None and latest_object_position is not None:
            z_diff = abs(latest_object_position[2] - z_initial)
            if z_diff < z_diff_threshold:
                # 区分倒下阶段
                if z_max < z_stage_threshold:
                    error_title = "传送带阶段倒下"
                    error_msg = (f"物体在传送带阶段倒下！\n初始Z轴：{z_initial:.4f}\n最终Z轴：{latest_object_position[2]:.4f}\n"
                                f"差值：{z_diff:.4f} < 阈值{z_diff_threshold}\n全程最大Z轴：{z_max:.4f} < {z_stage_threshold}")
                    error_type = "conveyor_belt_fall"
                    conveyor_belt_fall_reaction(env, output_directory, episode, frame_map)
                else:
                    error_title = "称重台阶段倒下"
                    error_msg = (f"物体在称重台阶段倒下！\n初始Z轴：{z_initial:.4f}\n最终Z轴：{latest_object_position[2]:.4f}\n"
                                f"差值：{z_diff:.4f} < 阈值{z_diff_threshold}\n全程最大Z轴：{z_max:.4f} ≥ {z_stage_threshold}")
                    error_type = "weighing_platform_fall"
                    weighing_platform_fall_reaction(env, output_directory, episode, frame_map, steps_records)
                
                # 构建失败记录（与示例格式完全一致）
                failure_episode_record = {
                    "episode_index": episode,  # 明确是第几轮
                    "marker1_position": latest_marker1_position,
                    "marker2_position": latest_marker2_position,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "error": error_msg,
                    "error_type": error_type,
                    "success": False,
                    "step_count": step,
                    "z_initial": float(z_initial),
                    "z_final": float(latest_object_position[2]),
                    "z_max": float(z_max),
                    "z_diff": float(z_diff)
                }
                
                # 保存到独立失败文件
                save_failure_record(failure_file_path, task, failure_episode_record)
                
                # 弹窗提示
                show_error_popup(error_title, error_msg)
                
                # 保存到普通结果文件
                data = {}
                if json_file_path.exists():
                    try:
                        with open(json_file_path, "r") as f:
                            data = json.load(f)
                    except Exception:
                        data = {}
                if "episodes" not in data:
                    data = {"task": task, "episode_num": 0, "episodes": []}
                data["episodes"].append(failure_episode_record)
                data["episode_num"] = len(data["episodes"])
                with open(json_file_path, "w") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                
                # 清理退出
                plotting_running = False
                plt.close('all')
                sys.exit(1)
        # --------------------------------------------------------------------------
        
        # 保存成功案例的图表和视频
        with data_lock:
            if len(time_steps) > 0 and len(z_positions) > 0:
                save_fig = plt.figure(figsize=(10, 6))
                plt.plot(time_steps, z_positions, 'b-', marker='o', markersize=3)
                plt.xlabel('Time (Step)')
                plt.ylabel('Z_pos')
                plt.title('Real-time position change of Z-axis')
                plt.grid(True)
                plt.tight_layout()
                z_plot_path = output_directory / f"z_position_episode_{episode}.png"
                save_fig.savefig(z_plot_path, dpi=500, bbox_inches='tight')
                log_robot.info(f"Z轴位置变化图已保存至: {z_plot_path}")
                plt.close(save_fig)
            else:
                log_robot.warning("没有有效的Z轴位置数据，未保存图像")
        
        # 保存视频
        fps = env.ros_rate if hasattr(env, 'ros_rate') else 30
        for cam in cam_keys:
            frames = frame_map[cam]
            if frames:
                output_path = output_directory / f"rollout_{episode}_{cam}.mp4"
                imageio.mimsave(str(output_path), frames, fps=fps)
        
        # 构建成功案例记录
        success = success_evt.is_set()
        episode_record.update({
            "success": bool(success),
            "step_count": len(steps_records),
            "steps": steps_records,
            "z_initial": float(z_initial) if z_initial is not None else None,
            "z_final": float(latest_object_position[2]) if latest_object_position else None,
            "z_max": float(z_max),
            "z_diff": abs(latest_object_position[2] - z_initial) if (latest_object_position and z_initial is not None) else None
        })
        
        # 保存到普通结果文件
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
        
        # 保存轨迹
        traj_save_path = output_directory / f"trajectory_episode_{episode}.json"
        with open(traj_save_path, "w") as f:
            json.dump(steps_records, f, indent=2, ensure_ascii=False)
        log_robot.info(f"轨迹已保存至: {traj_save_path}")
        
        # 清理资源
        plotting_running = False
        plt.close('all')
        sys.exit(0 if success else 1)
    
    except Exception as e:
        log_robot.error(f"程序发生错误: {str(e)}")
        log_robot.error(traceback.format_exc())
        plotting_running = False
        plt.close('all')
        sys.exit(1)

def kuavo_eval(config_path: Path, episode: int):
    main(config_path, episode)

if __name__=="__main__":
    config_path = Path("/home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge/configs/deploy/kuavo_sim_env.yaml")
    main(config_path, 1)  # 此处的1即为第一轮，运行时可修改episode参数