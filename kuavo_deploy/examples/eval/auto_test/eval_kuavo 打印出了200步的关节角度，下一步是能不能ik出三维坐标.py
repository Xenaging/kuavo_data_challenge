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
from configs.deploy.config_inference import load_inference_config
from kuavo_deploy.utils.logging_utils import setup_logger
log_model = setup_logger("model")
log_robot = setup_logger("robot")
from kuavo_deploy.kuavo_env.kuavo_sim_env.KuavoSimEnv import KuavoSimEnv
from kuavo_deploy.kuavo_env.kuavo_real_env.KuavoRealEnv import KuavoRealEnv

# ========== 核心修改1：禁用Matplotlib交互式绘图（避免线程冲突） ==========
import matplotlib
matplotlib.use('Agg')  # 禁用Tkinter后端，仅保存图像不显示窗口
import matplotlib.pyplot as plt

# 全局变量加锁保护（仅记录数据，不实时绘图）
z_positions = []
time_steps = []
data_lock = Lock()
last_z_pos = None
z_update_interval = 0.1
last_z_update_time = 0

# ROS报警发布者初始化
alarm_pub = None
def init_alarm_publisher():
    global alarm_pub
    alarm_pub = rospy.Publisher('/kuavo/object_fall_alarm', String, queue_size=10)
    time.sleep(0.5)

# ========== 核心修改2：移除实时绘图线程（改为最终保存图像） ==========
def save_z_position_plot(output_path, time_steps, z_positions):
    """最终保存Z轴位置图像（非实时显示）"""
    if len(time_steps) == 0 or len(z_positions) == 0:
        log_robot.warning("无Z轴数据，跳过图像保存")
        return
    fig = plt.figure(figsize=(10, 6))
    valid_len = min(len(time_steps), len(z_positions))
    plt.plot(time_steps[:valid_len], z_positions[:valid_len], 'b-', marker='o', markersize=3)
    plt.xlabel('Time (Step)')
    plt.ylabel('Z_pos')
    plt.title('Real-time position change of Z-axis')
    plt.grid(True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=500, bbox_inches='tight')
    plt.close(fig)
    log_robot.info(f"Z轴位置图已保存至: {output_path}")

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
    while pause_flag.is_set():
        log_robot.info(" 机械臂运动已暂停")
        time.sleep(0.1)
        if stop_flag.is_set():
            log_robot.info(" 机械臂运动被停止")
            return False
    if stop_flag.is_set():
        log_robot.info(" 收到停止信号，退出机械臂运动")
        return False
    return True

# ========== 新增IK服务调用函数 ==========
from kuavo_msgs.msg import twoArmHandPoseCmd, ikSolveParam
from kuavo_msgs.srv import twoArmHandPoseCmdSrv

def call_ik_service(target_pos_xyz, target_quat_xyzw, arm_side="left", z_offset=0.0):
    """
    调用IK服务求解目标位姿的关节角度
    Args:
        target_pos_xyz: 目标位置 [x, y, z]
        target_quat_xyzw: 目标姿态四元数 [x, y, z, w]
        arm_side: 机械臂侧 "left"/"right"
        z_offset: Z轴偏移量（向上为正，向下为负）
    Returns:
        求解成功返回关节角度数组，失败返回None
    """
    # 创建IK请求消息
    eef_pose_msg = twoArmHandPoseCmd()
    
    # 设置IK求解参数
    ik_solve_param = ikSolveParam()
    ik_solve_param.major_optimality_tol = 1e-3
    ik_solve_param.major_feasibility_tol = 1e-3
    ik_solve_param.minor_feasibility_tol = 1e-3
    ik_solve_param.major_iterations_limit = 100
    ik_solve_param.oritation_constraint_tol = 1e-3
    ik_solve_param.pos_constraint_tol = 1e-3
    ik_solve_param.pos_cost_weight = 0.0
    
    eef_pose_msg.ik_param = ik_solve_param
    eef_pose_msg.use_custom_ik_param = True
    eef_pose_msg.joint_angles_as_q0 = False
    eef_pose_msg.hand_poses.left_pose.joint_angles = np.zeros(7)
    eef_pose_msg.hand_poses.right_pose.joint_angles = np.zeros(7)
    
    # 调整Z轴位置
    target_pos_xyz[2] += z_offset
    
    # 设置目标位姿
    if arm_side == "left":
        eef_pose_msg.hand_poses.left_pose.pos_xyz = np.array(target_pos_xyz)
        eef_pose_msg.hand_poses.left_pose.quat_xyzw = target_quat_xyzw
        eef_pose_msg.hand_poses.left_pose.elbow_pos_xyz = np.zeros(3)
    else:
        eef_pose_msg.hand_poses.right_pose.pos_xyz = np.array(target_pos_xyz)
        eef_pose_msg.hand_poses.right_pose.quat_xyzw = target_quat_xyzw
        eef_pose_msg.hand_poses.right_pose.elbow_pos_xyz = np.zeros(3)
    
    # 调用IK服务
    try:
        rospy.wait_for_service('/ik/two_arm_hand_pose_cmd_srv', timeout=5.0)
        ik_srv = rospy.ServiceProxy('/ik/two_arm_hand_pose_cmd_srv', twoArmHandPoseCmdSrv)
        res = ik_srv(eef_pose_msg)
        
        if res.success:
            log_robot.info(f"✅ IK求解成功，耗时: {res.time_cost:.2f}ms")
            if arm_side == "left":
                joint_angles = np.array(res.hand_poses.left_pose.joint_angles)
                pos_error = np.linalg.norm(res.hand_poses.left_pose.pos_xyz - target_pos_xyz)
            else:
                joint_angles = np.array(res.hand_poses.right_pose.joint_angles)
                pos_error = np.linalg.norm(res.hand_poses.right_pose.pos_xyz - target_pos_xyz)
            
            log_robot.info(f"🎯 位置误差: {pos_error*1000:.2f}mm")
            log_robot.info(f"🔧 求解得到的{arm_side}关节角度(deg): {np.degrees(joint_angles)}")
            return joint_angles
        else:
            log_robot.error("❌ IK求解失败")
            return None
    except rospy.ServiceException as e:
        log_robot.error(f"❌ 调用IK服务失败: {str(e)}")
        return None

# ========== 修改后的夹爪控制函数（支持Z轴移动） ==========
def control_left_gripper_open_then_close(env, current_joint_state, duration=10.0, z_move_distance=0.05):
    """
    保持夹爪闭合状态，同时控制机械臂沿Z轴移动
    Args:
        env: 机械臂环境实例
        current_joint_state: 当前关节状态（用于固定关节位置）
        duration: 总控制时长（秒）
        z_move_distance: Z轴移动距离（正数向上，负数向下），默认0.05米
    """
    log_robot.info(f"🤏 开始执行左手夹爪先张开后闭合+Z轴移动操作（移动距离: {z_move_distance}m）")
    
    try:
        # 1. 停止模型控制，确保机械臂进入手动控制模式
        if hasattr(env, 'stop_arm'):
            env.stop_arm()
            log_robot.info("✅ 已停止模型对机械臂的控制")
        
        # 2. 夹爪参数配置
        gripper_open_value = 0.0    # 夹爪张开值
        gripper_close_value = 1.0   # 夹爪闭合值
        open_duration = 2.5         # 张开持续时间
        close_duration = 2.5        # 闭合持续时间
        move_duration = 5.0         # Z轴移动持续时间
        
        # 3. 第一步：控制夹爪张开并保持2.5秒
        log_robot.info(f"🔓 控制左手夹爪张开，保持2.5秒")
        action = np.copy(current_joint_state)
        if env.which_arm == "both":
            action[7] = gripper_open_value  # 左手夹爪控制位
        else:
            action[-1] = gripper_open_value  # 单臂模式下最后一维控制夹爪
        env.step(action)
        
        # 保持张开状态
        open_start_time = time.time()
        while (time.time() - open_start_time) < open_duration and not stop_flag.is_set():
            elapsed = time.time() - open_start_time
            remaining = open_duration - elapsed
            log_robot.info(f"🔓 左手夹爪保持张开状态 (已运行: {elapsed:.1f}s, 剩余: {remaining:.1f}s)")
            time.sleep(0.05)
        
        # 4. 第二步：控制夹爪闭合并保持2.5秒
        log_robot.info(f"🔒 控制左手夹爪闭合，保持2.5秒")
        if env.which_arm == "both":
            action[7] = gripper_close_value
        else:
            action[-1] = gripper_close_value
        env.step(action)
        
        # 保持闭合状态
        close_start_time = time.time()
        while (time.time() - close_start_time) < close_duration and not stop_flag.is_set():
            elapsed = time.time() - close_start_time
            remaining = close_duration - elapsed
            log_robot.info(f"🔒 左手夹爪保持闭合状态 (已运行: {elapsed:.1f}s, 剩余: {remaining:.1f}s)")
            time.sleep(0.05)
        
        # 5. 第三步：获取当前末端执行器位姿（这里需要根据实际环境调整获取方式）
        log_robot.info("📏 获取当前末端执行器位姿，准备Z轴移动")
        # 假设从环境中获取当前位姿（请根据实际环境API调整）
        if hasattr(env, 'get_eef_pose'):
            current_pose = env.get_eef_pose(arm="left")
            current_pos = current_pose['position']  # [x, y, z]
            current_quat = current_pose['orientation']  # [x, y, z, w]
            log_robot.info(f"📍 当前末端执行器位姿: pos={current_pos}, quat={current_quat}")
        else:
            # 备用方案：使用C++示例中的初始关节角度计算位姿
            log_robot.warning("⚠️ 环境无get_eef_pose接口，使用默认初始位姿")
            current_pos = [0.5019, 0.325, 0.2842]
            current_quat = [0.0, -0.70682518, 0.0, 0.70738827]
        
        # 6. 调用IK服务求解Z轴移动后的关节角度
        log_robot.info(f"📐 计算Z轴移动{z_move_distance}m后的目标位姿")
        target_pos = current_pos.copy()
        target_pos[2] += z_move_distance  # 调整Z轴位置
        target_quat = [0.0, -0.70682518, 0.0, 0.70738827]
        joint_angles = call_ik_service(target_pos, current_quat, arm_side="left")
        
        if joint_angles is None:
            log_robot.error("❌ IK求解失败，跳过Z轴移动")
            return
        
        # 7. 执行Z轴移动（保持夹爪闭合）
        log_robot.info(f"🚀 开始沿Z轴移动{z_move_distance}m，保持夹爪闭合")
        move_action = np.copy(action)  # 保持夹爪闭合状态
        
        # 更新关节角度（根据机械臂配置调整索引）
        if env.which_arm == "both":
            move_action[:7] = joint_angles  # 左手臂关节
            move_action[7] = gripper_close_value  # 保持夹爪闭合
        else:
            move_action[:7] = joint_angles
            move_action[-1] = gripper_close_value
        
        # 发送移动指令并保持
        env.step(move_action)
        move_start_time = time.time()
        while (time.time() - move_start_time) < move_duration and not stop_flag.is_set():
            elapsed = time.time() - move_start_time
            remaining = move_duration - elapsed
            log_robot.info(f"📈 Z轴移动中 (已运行: {elapsed:.1f}s, 剩余: {remaining:.1f}s)，当前Z轴位置: {latest_object_position[2] if latest_object_position else '未知'}")
            time.sleep(0.1)
            # 持续发送指令保持位置
            env.step(move_action)
        
        total_elapsed = (time.time() - open_start_time)
        log_robot.info(f"✅ 夹爪控制+Z轴移动完成，总时长: {total_elapsed:.1f}秒")
        
    except Exception as e:
        log_robot.error(f"❌ 控制夹爪+Z轴移动失败: {str(e)}")
        log_robot.error(traceback.format_exc())

def img_preprocess(image, device="cpu"):
    return to_tensor(image).unsqueeze(0).to(device, non_blocking=True)

def depth_preprocess(depth, device="cpu"):
    return torch.tensor(depth,dtype=torch.float32).unsqueeze(0).to(device, non_blocking=True)

def setup_policy(pretrained_path, policy_type, device=torch.device("cuda")):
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
    global latest_object_position, latest_object_orientation, last_z_pos, last_z_update_time
    try:
        log_robot.debug(f" [回调触发] box_grab_callback 被调用！")
        p = msg.pose.position
        latest_object_position = [p.x, p.y, p.z]
        latest_object_orientation = [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]
        
        # Z轴数据过滤
        current_time = time.time()
        current_z = p.z
        if not np.isfinite(current_z):
            log_robot.warning(f"无效的Z轴值: {current_z}，已忽略")
            return
        if current_time - last_z_update_time < z_update_interval:
            return
        if last_z_pos is not None and abs(current_z - last_z_pos) > 0.5:
            log_robot.warning(f"Z轴值突变过大: {last_z_pos} -> {current_z}，已忽略")
            return
        
        last_z_pos = current_z
        last_z_update_time = current_time
        
    except Exception as e:
        log_robot.error(f"box_grab_callback 出错: {str(e)}")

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

def save_failure_record(failure_file_path, task, episode_record):
    if Path(failure_file_path).exists():
        try:
            with open(failure_file_path, "r") as f:
                failure_data = json.load(f)
        except Exception:
            failure_data = {"task": task, "episode_num": 0, "episodes": []}
    else:
        failure_data = {"task": task, "episode_num": 0, "episodes": []}
    
    failure_data["task"] = task
    failure_data["episodes"].append(episode_record)
    failure_data["episode_num"] = len(failure_data["episodes"])
    
    with open(failure_file_path, "w") as f:
        json.dump(failure_data, f, ensure_ascii=False, indent=2)
    log_robot.info(f"❌ 失败记录已保存至：{failure_file_path}")

def conveyor_belt_fall_reaction(env, output_directory, episode, current_frame_map):
    log_robot.error(" 执行传送带阶段倒下反应逻辑")
    if hasattr(env, 'stop_arm'):
        env.stop_arm()
    else:
        log_robot.warning("⚠️ 环境无stop_arm接口，通过停止标志位急停")
        stop_flag.set()
    if alarm_pub is not None:
        alarm_msg = f"CONVEYOR_BELT_FALL;EPISODE:{episode};TIME:{datetime.datetime.now().isoformat()}"
        alarm_pub.publish(alarm_msg)
        log_robot.info(f" 已发布报警消息：{alarm_msg}")
    for cam, frames in current_frame_map.items():
        if frames:
            last_frame = frames[-1]
            screenshot_path = output_directory / f"fall_screenshot_ep{episode}_{cam}.png"
            imageio.imwrite(str(screenshot_path), (last_frame * 255).astype(np.uint8))
            log_robot.info(f" 传送带阶段倒下截图已保存至：{screenshot_path}")
            
            # ========== 新增：生成failure.json文件 ==========
            failure_json_path = output_directory / "failure_conveyor_belt.json"
            
            # 构建failure.json的内容结构
            failure_data = {
                "episode_num": 1,
                "episodes": [
                    {
                        "episode_index": episode,
                        "marker1_position": latest_marker1_position,
                        "marker2_position": latest_marker2_position,
                        "timestamp": datetime.datetime.now().isoformat(),
                        "error": (f"物体在传送带阶段未抓起！"),
                        "error_type": "conveyor_belt_fall",
                        "success": False,
                        "step_count": 1,  # 补全
                        "z_final": float(latest_object_position[2])
                    }
                ]
            }
            
        # 如果文件已存在，读取现有内容并追加
        if failure_json_path.exists():
            try:
                with open(failure_json_path, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
                
                # 更新episode数量
                existing_data["episode_num"] = len(existing_data["episodes"]) + 1
                # 追加当前失败记录
                existing_data["episodes"].append(failure_data["episodes"][0])
                failure_data = existing_data
                
            except Exception as e:
                log_robot.warning(f"读取现有failure.json失败，将创建新文件: {e}")
        
        # 写入failure.json文件
        with open(failure_json_path, "w", encoding="utf-8") as f:
            json.dump(failure_data, f, ensure_ascii=False, indent=2)
        
        log_robot.info(f"❌ 失败记录已保存至failure.json: {failure_json_path}")
                

def weighing_platform_fall_reaction(env, output_directory, episode, current_frame_map, steps_records):
    log_robot.error(" 执行称重台阶段倒下反应逻辑")
    if hasattr(env, 'move_to_safe_position'):
        log_robot.info(" 机械臂正在回归安全位置...")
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
        log_robot.info(f" 已发布报警消息：{alarm_msg}")
    fault_step = len(steps_records)
    start_step = max(0, fault_step - 5)
    end_step = min(len(steps_records), fault_step + 5)
    for cam, frames in current_frame_map.items():
        if frames and len(frames) >= end_step:
            fault_frames = frames[start_step:end_step]
            fault_video_path = output_directory / f"fall_fault_video_ep{episode}_{cam}.mp4"
            imageio.mimsave(str(fault_video_path), fault_frames, fps=10)
            log_robot.info(f" 故障片段已保存至：{fault_video_path}")
            fault_last_frame = fault_frames[-1]  # 取故障片段最后一帧
            screenshot_path2 = output_directory / f"fall_screenshot_ep{episode}_{cam}_weighing.png"
            imageio.imwrite(str(screenshot_path2), (fault_last_frame * 255).astype(np.uint8))
            log_robot.info(f" 称重台倒下截图已保存至：{screenshot_path2}")
    
            failure_json_path = output_directory / "failure_weighing_platform.json"
            failure_data = {
                "episode_num": 1,
                "episodes": [
                    {
                        "episode_index": episode,
                        "marker1_position": latest_marker1_position,
                        "marker2_position": latest_marker2_position,
                        "timestamp": datetime.datetime.now().isoformat(),
                        "error": "物体在称重台阶段倒下！",
                        "error_type": "weighing_platform_fall",
                        "success": False,
                        "step_count": fault_step,
                        "z_final": float(latest_object_position[2]) if (latest_object_position and np.isfinite(latest_object_position[2])) else None
                    }
                ]
            }
            # 读取现有文件并追加（原有逻辑复用）
            if failure_json_path.exists():
                try:
                    with open(failure_json_path, "r", encoding="utf-8") as f:
                        existing_data = json.load(f)
                    existing_data["episode_num"] = len(existing_data["episodes"]) + 1
                    existing_data["episodes"].append(failure_data["episodes"][0])
                    failure_data = existing_data
                except Exception as e:
                    log_robot.warning(f"读取现有failure.json失败，将创建新文件: {e}")
            # 写入文件
            with open(failure_json_path, "w", encoding="utf-8") as f:
                json.dump(failure_data, f, ensure_ascii=False, indent=2)
            log_robot.info(f"❌ 称重台失败记录已保存至failure.json: {failure_json_path}")    

def show_error_popup(error_title, error_msg):
    """替换为终端打印（彻底禁用Tkinter弹窗）"""
    log_robot.error(f"\n❌ {error_title}：\n{error_msg}")

def main(config_path: str, episode: int):
    global z_positions, time_steps
    try:
        # 初始化清空数据
        with data_lock:
            z_positions.clear()
            time_steps.clear()
        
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
        
        failure_file_path = output_directory / "failure_records.json"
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
            rospy.Subscriber("/mujoco/marker1/pose", PoseStamped, marker1_callback)
            rospy.Subscriber("/mujoco/marker2/pose", PoseStamped, marker2_callback)
            log_robot.info(f" 已创建订阅对象：{sub_box_grab}")
            log_robot.info(f" 订阅的话题名：{sub_box_grab.name}")
            log_robot.info(f" 订阅的消息类型：{sub_box_grab.data_class._type}")
            all_subs = rospy.get_published_topics()
            log_robot.info(f"\n 当前节点所有订阅的话题：{[t[0] for t in all_subs if 'box_grab' in t[0]]}")
            try:
                pub_info = subprocess.check_output(["rostopic", "info", "/mujoco/box_grab/pose"]).decode()
                log_robot.info(f"\n /mujoco/box_grab/pose 话题信息：\n{pub_info}")
            except Exception as e:
                log_robot.error(f"❌ 读取话题信息失败：{e}")
        
        check_rostopics(task)
        
        # 初始化episode记录
        episode_record = {
            "episode_index": episode,
            "marker1_position": latest_marker1_position,
            "marker2_position": latest_marker2_position,
            "timestamp": datetime.datetime.now().isoformat(),
        }
        
        # 打印观测空间调试信息
        log_model.info(f"policy.config.input_features: {policy.config.input_features}")
        log_robot.info(f"env.observation_space: {env.observation_space}")
        log_model.info(f"policy.config.output_features: {policy.config.output_features}")
        log_robot.info(f"env.action_space: {env.action_space}")
        
        # 重置并初始化数据
        policy.reset()
        numpy_observation, info = env.reset(seed=seed)
        # ========== 核心修改3：补全 observation.state 字段 ==========
        log_robot.info(f"原始观测数据键: {list(numpy_observation.keys())}")
        # 从numpy_observation中提取state（适配不同键名）
        state_data = numpy_observation.get("observation.state", 
                                          numpy_observation.get("state", 
                                                              np.zeros((16,), dtype=np.float32)))  # 兜底默认值
        log_robot.info(f"提取的state数据形状: {state_data.shape}, 类型: {state_data.dtype}")
        
        start_service(TriggerRequest())
        rewards = []
        cam_keys = [k for k in numpy_observation.keys() if "images" in k or "depth" in k]
        frame_map = {k: [] for k in cam_keys}
        steps_records = []
        step = 0
        done = False
        z_initial = None
        z_max = 0.0
        z_valid_count = 0
        
        while not done:
            if not check_control_signals():
                log_robot.info(" 收到停止信号，退出机械臂运动")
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
            
            # 记录初始Z轴
            if z_valid_count < 3 and latest_object_position is not None:
                current_z = latest_object_position[2]
                if np.isfinite(current_z):
                    z_initial = [current_z] if z_initial is None else z_initial + [current_z]
                    z_valid_count += 1
                    if z_valid_count == 3:
                        z_initial = np.mean(z_initial)
                        log_robot.info(f" 物体初始Z轴位置：{z_initial:.4f}")
            
            # 记录最大Z轴
            if latest_object_position is not None:
                current_z = latest_object_position[2]
                if np.isfinite(current_z):
                    z_max = max(z_max, current_z)
                    log_robot.debug(f" 全程最大Z轴位置更新：{z_max:.4f}（Step {step}）")
            
            # 检测无位置数据
            if step > no_pos_data_threshold and (latest_object_position is None or not np.isfinite(latest_object_position[2])):
                error_msg = f"❌ 未获取到有效的物体位置数据（超过{no_pos_data_threshold}步），程序退出"
                log_robot.error(error_msg)
                episode_record["error"] = error_msg
                episode_record["success"] = False
                episode_record["step_count"] = step
                save_failure_record(failure_file_path, task, episode_record)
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
                sys.exit(1)
            
            # 更新Z轴数据（仅记录，不实时绘图）
            if latest_object_position is not None:
                z_pos = latest_object_position[2]
                if np.isfinite(z_pos):
                    with data_lock:
                        z_positions.append(z_pos)
                        time_steps.append(step)
                    log_robot.info(f"Step {step} - 物体Z轴位置: {z_pos:.4f}")
                else:
                    log_robot.warning(f"Step {step} - 无效的Z轴位置: {z_pos}")
            
            # ========== 核心修改4：构建完整的observation（包含state） ==========
            observation = {}
            for k, v in numpy_observation.items():
                if "images" in k:
                    observation[k] = img_preprocess(v, device=device)
                    frame_data = observation[k].squeeze(0).cpu().numpy().transpose(1, 2, 0)
                    if frame_data.ndim == 2:
                        frame_data = np.expand_dims(frame_data, axis=-1)
                    if frame_data.shape[-1] == 1:
                        frame_data = np.repeat(frame_data, 3, axis=-1)
                    if frame_data.dtype == np.float32 or frame_data.dtype == np.float64:
                        frame_data = (frame_data * 255).clip(0, 255).astype(np.uint8)
                    frame_map[k].append(frame_data)
                    
                elif "depth" in k:
                    observation[k] = depth_preprocess(v, device=device)
                    frame_data = observation[k].squeeze(0).cpu().numpy()
                    if frame_data.ndim == 2:
                        frame_data = np.expand_dims(frame_data, axis=-1)
                    frame_data = np.repeat(frame_data, 3, axis=-1)
                    if frame_data.dtype != np.uint8:
                        frame_data = (frame_data - frame_data.min()) / (frame_data.max() - frame_data.min() + 1e-8)
                        frame_data = (frame_data * 255).astype(np.uint8)
                    frame_map[k].append(frame_data)
            
            # 强制添加模型所需的observation.state
            current_state = numpy_observation.get("observation.state", 
                                                 numpy_observation.get("state", 
                                                                     np.zeros((16,), dtype=np.float32)))
            # 转换为模型要求的格式（torch tensor + 设备对齐）
            observation["observation.state"] = torch.tensor(current_state, dtype=torch.float32).unsqueeze(0).to(device)
            log_robot.debug(f"添加的observation.state形状: {observation['observation.state'].shape}")
            
            # ================ 核心修改：200步时接管控制执行夹爪保持闭合+Z轴移动 ================
            if step == 200 and not done:
                # 打印"重新抓取"，保持与原有日志风格一致
                log_robot.info("重新抓取")
                
                # 1. 完全隔绝模型控制
                log_robot.info("🛑 暂停模型推理，完全接管机械臂控制")
                
                # 2. 获取当前关节状态（用于固定关节位置）
                current_joint_state = numpy_observation.get("observation.state", 
                                                           numpy_observation.get("state", 
                                                                               np.zeros(env.action_space.shape)))
                
                # ========== 核心需求：仅在200步打印双臂关节角度 ==========
                log_robot.info("="*80)
                log_robot.info(f"📊 第200步 - 双臂关节角度信息")
                log_robot.info("="*80)
                
                # 提取双臂关节角度（前14个值：左7个+右7个）
                if len(current_joint_state) >= 14:
                    left_arm_joints_rad = current_joint_state[:7]
                    right_arm_joints_rad = current_joint_state[7:14]
                    
                    # 转换为角度（度）便于阅读
                    left_arm_joints_deg = np.degrees(left_arm_joints_rad)
                    right_arm_joints_deg = np.degrees(right_arm_joints_rad)
                    
                    # 打印左手关节角度
                    log_robot.info(f"🤖 左手关节角度（弧度）: {np.round(left_arm_joints_rad, 4)}")
                    log_robot.info(f"🤖 左手关节角度（角度）: {np.round(left_arm_joints_deg, 2)}°")
                    log_robot.info(f"   关节1: {left_arm_joints_deg[0]:.2f}° | 关节2: {left_arm_joints_deg[1]:.2f}° | 关节3: {left_arm_joints_deg[2]:.2f}°")
                    log_robot.info(f"   关节4: {left_arm_joints_deg[3]:.2f}° | 关节5: {left_arm_joints_deg[4]:.2f}° | 关节6: {left_arm_joints_deg[5]:.2f}° | 关节7: {left_arm_joints_deg[6]:.2f}°")
                    
                    # 打印右手关节角度
                    log_robot.info(f"🤖 右手关节角度（弧度）: {np.round(right_arm_joints_rad, 4)}")
                    log_robot.info(f"🤖 右手关节角度（角度）: {np.round(right_arm_joints_deg, 2)}°")
                    log_robot.info(f"   关节1: {right_arm_joints_deg[0]:.2f}° | 关节2: {right_arm_joints_deg[1]:.2f}° | 关节3: {right_arm_joints_deg[2]:.2f}°")
                    log_robot.info(f"   关节4: {right_arm_joints_deg[3]:.2f}° | 关节5: {right_arm_joints_deg[4]:.2f}° | 关节6: {right_arm_joints_deg[5]:.2f}° | 关节7: {right_arm_joints_deg[6]:.2f}°")
                else:
                    log_robot.warning(f"⚠️ 第200步关节状态数据不足，仅获取到 {len(current_joint_state)} 个值")
                    log_robot.info(f"   当前关节状态: {current_joint_state}")
                log_robot.info("="*80)
                
                # 3. 执行夹爪保持闭合+Z轴移动（向上移动0.05米，可根据需要调整）
                control_left_gripper_open_then_close(env, current_joint_state, duration=10.0, z_move_distance=0.05)
                
                # 4. 若过程中收到停止信号，直接退出循环
                if stop_flag.is_set():
                    log_robot.info(" 夹爪控制期间收到停止信号，退出任务")
                    break
                
                # 5. 恢复模型控制
                log_robot.info("▶️ 恢复模型控制，继续执行任务")
                if hasattr(env, 'resume_arm'):
                    env.resume_arm()
            
            # 执行模型推理（非200步时正常执行，200步时跳过）
            if step != 200 or done:
                # 选择并执行动作
                with torch.inference_mode():
                    action = policy.select_action(observation)  # 现在有state，不会再KeyError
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
            else:
                # 200步时跳过模型推理，保持关节状态
                reward = 0

            # 记录步骤数据
            js = numpy_observation.get("observation.state", numpy_observation.get("state", None))
            joint_list = js.tolist() if isinstance(js, np.ndarray) else None
            steps_records.append({
                "object_position": latest_object_position,
                "object_orientation": latest_object_orientation,
                "joint_state": joint_list,
                "action": numpy_action.tolist() if 'numpy_action' in locals() else [],
                "reward": reward if 'reward' in locals() else 0,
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
        
        # 物体倒下判断
        log_robot.info("\n" + "="*60)
        log_robot.info(" 物体Z轴数据汇总：")
        log_robot.info(f"   初始Z轴位置：{z_initial:.4f}" if z_initial is not None else "   初始Z轴位置：无数据")
        log_robot.info(f"   最终Z轴位置：{latest_object_position[2]:.4f}" if (latest_object_position and np.isfinite(latest_object_position[2])) else "   最终Z轴位置：无数据")
        log_robot.info(f"   全程最大Z轴位置：{z_max:.4f}")
        if z_initial is not None and latest_object_position is not None and np.isfinite(latest_object_position[2]):
            z_diff = abs(latest_object_position[2] - z_initial)
            log_robot.info(f"   初始-最终Z轴差值（绝对值）：{z_diff:.4f}")
        log_robot.info("="*60)
        
        # 执行倒下判断
        if z_initial is not None and latest_object_position is not None and np.isfinite(latest_object_position[2]):
            z_diff = abs(latest_object_position[2] - z_initial)
            if z_diff < z_diff_threshold:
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
                
                failure_episode_record = {
                    "episode_index": episode,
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
                
                save_failure_record(failure_file_path, task, failure_episode_record)
                show_error_popup(error_title, error_msg)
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
                sys.exit(1)
        
        # ========== 核心修改5：最终保存Z轴图像（替代实时绘图） ==========
        z_plot_path = output_directory / f"z_position_episode_{episode}.png"
        save_z_position_plot(z_plot_path, time_steps, z_positions)
        
        # 保存视频（保持不变）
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
            "z_final": float(latest_object_position[2]) if (latest_object_position and np.isfinite(latest_object_position[2])) else None,
            "z_max": float(z_max),
            "z_diff": abs(latest_object_position[2] - z_initial) if (latest_object_position and z_initial is not None and np.isfinite(latest_object_position[2])) else None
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
        
        sys.exit(0 if success else 1)
    
    except Exception as e:
        log_robot.error(f"程序发生错误: {str(e)}")
        log_robot.error(traceback.format_exc())
        sys.exit(1)

def kuavo_eval(config_path: Path, episode: int):
    main(config_path, episode)

if __name__=="__main__":
    config_path = Path("/home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge/configs/deploy/kuavo_sim_env.yaml")
    main(config_path, 1)