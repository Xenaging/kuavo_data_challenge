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

# ========== IK功能所需依赖（直接集成，无需移动文件夹） ==========
try:
    from kuavo_msgs.msg import twoArmHandPoseCmd, ikSolveParam
    from kuavo_msgs.srv import twoArmHandPoseCmdSrv
    from sensor_msgs.msg import JointState
except ImportError as e:
    log_robot.error(f"导入kuavo_msgs失败，请先编译ROS工作空间：{e}")
    log_robot.error("提示：执行 source ~/kuavo-ros-opensource/devel/setup.bash 后再运行程序")
    sys.exit(1)

# ========== 禁用Matplotlib交互式绘图（避免线程冲突） ==========
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 全局变量加锁保护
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

pause_sub = None
stop_sub = None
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

# ========== 增强：手臂判断函数（新增详细日志输出，确保日志可见） ==========
def judge_grab_arm_by_error(error_title):
    """
    根据error_title判断抓取手臂（增强日志输出，确保日志中可见判断结果）
    :param error_title: 错误标题（传送带阶段倒下 / 称重台阶段倒下）
    :return: "right"（右手抓取）、"left"（左手抓取）、None（无法判断）
    """
    if not error_title:
        log_robot.warning("❌ 未获取到错误标题，无法判断抓取手臂")
        return None
    
    error_title = error_title.strip()
    # 传送带阶段倒下 → 右手抓取（新增醒目日志，确保日志中可见）
    if "传送带阶段倒下" in error_title:
        log_robot.info("="*60)
        log_robot.info("📌 【错误场景判断结果】")
        log_robot.info(f"   错误类型：{error_title}")
        log_robot.info(f"   选定抓取手臂：右手（执行抓取动作）")
        log_robot.info(f"   非抓取手臂：左手（保持默认姿态不变，不执行任何动作）")
        log_robot.info("="*60)
        return "right"
    # 称重台阶段倒下 → 左手抓取（新增醒目日志，确保日志中可见）
    elif "称重台阶段倒下" in error_title:
        log_robot.info("="*60)
        log_robot.info("📌 【错误场景判断结果】")
        log_robot.info(f"   错误类型：{error_title}")
        log_robot.info(f"   选定抓取手臂：左手（执行抓取动作）")
        log_robot.info(f"   非抓取手臂：右手（保持默认姿态不变，不执行任何动作）")
        log_robot.info("="*60)
        return "left"
    else:
        log_robot.warning(f"❌ 无法识别的错误场景：{error_title}，暂无法选定抓取手臂")
        return None

# ========== 简化版IK服务调用函数（仅输出结果，无过渡姿态） ==========
def call_ik_srv_simplified(eef_pose_msg):
    """
    简化版IK服务调用，仅返回初始姿态结果，无过渡姿态
    :param eef_pose_msg: twoArmHandPoseCmd消息
    :return: IK求解结果
    """
    try:
        rospy.wait_for_service('/ik/two_arm_hand_pose_cmd_srv', timeout=5.0)
        ik_srv = rospy.ServiceProxy('/ik/two_arm_hand_pose_cmd_srv', twoArmHandPoseCmdSrv)
        res = ik_srv(eef_pose_msg)
        return res
    except rospy.ServiceException as e:
        log_robot.error(f"IK服务调用失败: {e}")
        # 构造伪返回对象，避免后续报错
        return type('obj', (object,), {'success': False, 'hand_poses': None, 'time_cost': 0.0})
    except rospy.ROSException as e:
        log_robot.error(f"等待IK服务超时: {e}")
        return type('obj', (object,), {'success': False, 'hand_poses': None, 'time_cost': 0.0})

# ========== 全局变量：存储最新物体坐标（直接供custom_pause_at_200_steps使用） ==========
latest_object_position = [None, None, None]  # 对应pos_data[0], pos_data[1], pos_data[2]
log_robot.info(f"188行的latest_object_position：{latest_object_position}")   #这时候都是[None, None, None]   正常
global_last_error_title = None
cfg = None
# 新增：记录已保存错误的episode索引，避免重复保存
saved_failure_episodes = set()

# ========== 定义200步后非抓取手臂的默认关节姿态（全局常量） ==========
DEFAULT_NON_GRAB_JOINT_ANGLES_DEG = [
    70.0, 70.0, 50.0, -120.0, 0.0, 0.0, 0.0,  # 左手臂7个关节
    70.0, -70.0, -50.0, -120.0, 0.0, 0.0, 0.0  # 右手臂7个关节
]
# 角度转弧度
DEFAULT_NON_GRAB_JOINT_ANGLES_RAD = np.array(DEFAULT_NON_GRAB_JOINT_ANGLES_DEG) * (np.pi / 180.0)


# ========== 新增：夹爪控制函数（闭合/松开） ==========
def control_gripper(arm_name, gripper_state):
    """
    控制夹爪闭合/松开
    :param arm_name: "left" 或 "right"（此处仅用left）
    :param gripper_state: "close" 闭合 / "open" 松开
    """
    try:
        # 模拟夹爪控制（可根据实际ROS服务替换）
        if arm_name != "left":
            log_robot.warning(f"仅支持左手夹爪控制，忽略{arm_name}手请求")
            return False
        
        gripper_cmd = 1.0 if gripper_state == "close" else 0.0
        log_robot.info(f"✅ 控制{arm_name}手夹爪：{gripper_state}（指令值：{gripper_cmd}）")
        # 实际场景中替换为ROS夹爪服务调用
        time.sleep(0.5)  # 模拟夹爪动作耗时
        return True
    except Exception as e:
        log_robot.error(f"❌ 夹爪控制失败：{e}")
        return False

# ========== 修复：手臂单轴移动函数（沿Z轴精准移动） ==========
def move_arm_z_axis(arm_name, current_pose, z_offset, env=None):
    """
    保持手臂当前XY位置和姿态不变，仅沿Z轴移动
    :param arm_name: "left" 或 "right"
    :param current_pose: 手臂当前姿态（包含pos_xyz和quat_xyzw）
    :param z_offset: Z轴偏移量（正数向上，负数向下，单位：米）
    :param env: 环境实例（用于实际运动，可选）
    :return: 移动后的姿态 / None（失败）
    """
    try:
        # 修复：不再使用type(current_pose)()，直接构造规范的姿态对象（兼容原有逻辑）
        # 手动复制当前姿态属性，避免匿名类实例化报错
        class PoseObj:
            def __init__(self, pos_xyz, quat_xyzw, joint_angles):
                self.pos_xyz = pos_xyz
                self.quat_xyzw = quat_xyzw
                self.joint_angles = joint_angles

        # 复制当前姿态数据，创建新的姿态对象
        new_pose = PoseObj(
            pos_xyz=np.copy(current_pose.pos_xyz),
            quat_xyzw=np.copy(current_pose.quat_xyzw),
            joint_angles=np.copy(current_pose.joint_angles)
        )
        
        # 仅更新Z轴位置
        new_pose.pos_xyz[2] += z_offset
        log_robot.info(f"✅ {arm_name}手沿Z轴移动：{z_offset*100}cm（原Z：{current_pose.pos_xyz[2]:.4f} → 新Z：{new_pose.pos_xyz[2]:.4f}）")
        
        # 调用IK服务验证并执行移动
        eef_pose_msg = twoArmHandPoseCmd()
        eef_pose_msg.use_custom_ik_param = True
        eef_pose_msg.joint_angles_as_q0 = True
        eef_pose_msg.ik_param = ikSolveParam()
        # IK参数沿用原有配置
        eef_pose_msg.ik_param.major_optimality_tol = 1e-3
        eef_pose_msg.ik_param.major_feasibility_tol = 1e-3
        eef_pose_msg.ik_param.minor_feasibility_tol = 1e-3
        eef_pose_msg.ik_param.major_iterations_limit = 500
        eef_pose_msg.ik_param.oritation_constraint_tol = 1e-3
        eef_pose_msg.ik_param.pos_constraint_tol = 1e-3
        eef_pose_msg.ik_param.pos_cost_weight = 1.0

        # 非移动手臂保持默认姿态
        if arm_name == "left":
            # 手动映射PoseObj到eef_pose_msg的左手姿态
            eef_pose_msg.hand_poses.left_pose.pos_xyz = new_pose.pos_xyz
            eef_pose_msg.hand_poses.left_pose.quat_xyzw = new_pose.quat_xyzw
            eef_pose_msg.hand_poses.left_pose.joint_angles = new_pose.joint_angles
            # 右手保持默认姿态
            eef_pose_msg.hand_poses.right_pose.pos_xyz = np.array([0.6847, -0.1095, 0.242])
            eef_pose_msg.hand_poses.right_pose.quat_xyzw = [0.0, -0.70682518, 0.0, 0.70738827]
            eef_pose_msg.hand_poses.right_pose.joint_angles = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[7:]
        else:
            # 手动映射PoseObj到eef_pose_msg的右手姿态
            eef_pose_msg.hand_poses.right_pose.pos_xyz = new_pose.pos_xyz
            eef_pose_msg.hand_poses.right_pose.quat_xyzw = new_pose.quat_xyzw
            eef_pose_msg.hand_poses.right_pose.joint_angles = new_pose.joint_angles
            # 左手保持默认姿态
            eef_pose_msg.hand_poses.left_pose.pos_xyz = np.array([0.4954, 0.0264, 0.2842])
            eef_pose_msg.hand_poses.left_pose.quat_xyzw = [0.0, -0.70682518, 0.0, 0.70738827]
            eef_pose_msg.hand_poses.left_pose.joint_angles = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[:7]

        # 调用IK服务执行移动
        res = call_ik_srv_simplified(eef_pose_msg)
        if res.success and res.hand_poses is not None:
            log_robot.info(f"✅ {arm_name}手Z轴移动成功")
            # 返回对应手臂的姿态（兼容原有返回值类型）
            if arm_name == "left":
                return PoseObj(
                    pos_xyz=res.hand_poses.left_pose.pos_xyz,
                    quat_xyzw=res.hand_poses.left_pose.quat_xyzw,
                    joint_angles=res.hand_poses.left_pose.joint_angles
                )
            else:
                return PoseObj(
                    pos_xyz=res.hand_poses.right_pose.pos_xyz,
                    quat_xyzw=res.hand_poses.right_pose.quat_xyzw,
                    joint_angles=res.hand_poses.right_pose.joint_angles
                )
        else:
            log_robot.error(f"❌ {arm_name}手Z轴移动失败（IK求解失败）")
            return None
    except Exception as e:
        log_robot.error(f"❌ {arm_name}手Z轴移动异常：{e}")
        return None

# ========== 修复：移动手臂到指定位置（XYZ精准定位） ==========
def move_arm_to_target(arm_name, target_pos_xyz, current_quat, env=None):
    """
    移动手臂到指定XYZ位置，保持四元数姿态不变
    :param arm_name: "left" 或 "right"
    :param target_pos_xyz: 目标位置 [x, y, z]（单位：米）
    :param current_quat: 当前四元数 [x, y, z, w]
    :param env: 环境实例（可选）
    :return: 移动后的姿态 / None（失败）
    """
    try:
        # 复用规范的PoseObj类，避免匿名对象问题
        class PoseObj:
            def __init__(self, pos_xyz, quat_xyzw, joint_angles):
                self.pos_xyz = pos_xyz
                self.quat_xyzw = quat_xyzw
                self.joint_angles = joint_angles

        # 构造目标姿态（关节角度先设为空，后续由IK求解填充）
        target_pose = PoseObj(
            pos_xyz=np.array(target_pos_xyz),
            quat_xyzw=np.array(current_quat),
            joint_angles=np.array([])
        )

        log_robot.info(f"✅ 准备移动{arm_name}手到目标位置：{target_pos_xyz}（保持姿态不变）")
        
        # 调用IK服务执行移动
        eef_pose_msg = twoArmHandPoseCmd()
        eef_pose_msg.use_custom_ik_param = True
        eef_pose_msg.joint_angles_as_q0 = True
        eef_pose_msg.ik_param = ikSolveParam()
        # IK参数沿用原有配置
        eef_pose_msg.ik_param.major_optimality_tol = 1e-3
        eef_pose_msg.ik_param.major_feasibility_tol = 1e-3
        eef_pose_msg.ik_param.minor_feasibility_tol = 1e-3
        eef_pose_msg.ik_param.major_iterations_limit = 500
        eef_pose_msg.ik_param.oritation_constraint_tol = 1e-3
        eef_pose_msg.ik_param.pos_constraint_tol = 1e-3
        eef_pose_msg.ik_param.pos_cost_weight = 1.0

        # 非移动手臂保持默认姿态
        if arm_name == "left":
            # 映射目标姿态到eef_pose_msg
            eef_pose_msg.hand_poses.left_pose.pos_xyz = target_pose.pos_xyz
            eef_pose_msg.hand_poses.left_pose.quat_xyzw = target_pose.quat_xyzw
            eef_pose_msg.hand_poses.left_pose.joint_angles = target_pose.joint_angles
            # 右手保持默认姿态
            eef_pose_msg.hand_poses.right_pose.pos_xyz = np.array([0.6847, -0.1095, 0.242])
            eef_pose_msg.hand_poses.right_pose.quat_xyzw = [0.0, -0.70682518, 0.0, 0.70738827]
            eef_pose_msg.hand_poses.right_pose.joint_angles = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[7:]
        else:
            # 映射目标姿态到eef_pose_msg
            eef_pose_msg.hand_poses.right_pose.pos_xyz = target_pose.pos_xyz
            eef_pose_msg.hand_poses.right_pose.quat_xyzw = target_pose.quat_xyzw
            eef_pose_msg.hand_poses.right_pose.joint_angles = target_pose.joint_angles
            # 左手保持默认姿态
            eef_pose_msg.hand_poses.left_pose.pos_xyz = np.array([0.4954, 0.0264, 0.2842])
            eef_pose_msg.hand_poses.left_pose.quat_xyzw = [0.0, -0.70682518, 0.0, 0.70738827]
            eef_pose_msg.hand_poses.left_pose.joint_angles = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[:7]

        # 调用IK服务执行移动
        res = call_ik_srv_simplified(eef_pose_msg)
        if res.success and res.hand_poses is not None:
            log_robot.info(f"✅ {arm_name}手移动到目标位置成功")
            # 返回规范的PoseObj对象
            if arm_name == "left":
                return PoseObj(
                    pos_xyz=res.hand_poses.left_pose.pos_xyz,
                    quat_xyzw=res.hand_poses.left_pose.quat_xyzw,
                    joint_angles=res.hand_poses.left_pose.joint_angles
                )
            else:
                return PoseObj(
                    pos_xyz=res.hand_poses.right_pose.pos_xyz,
                    quat_xyzw=res.hand_poses.right_pose.quat_xyzw,
                    joint_angles=res.hand_poses.right_pose.joint_angles
                )
        else:
            log_robot.error(f"❌ {arm_name}手移动到目标位置失败（IK求解失败）")
            return None
    except Exception as e:
        log_robot.error(f"❌ {arm_name}手移动到目标位置异常：{e}")
        return None
    
# ========== 修复：非倒下场景“放得准”抓取执行函数 ==========
def execute_accurate_place():
    """
    非倒下场景左手“放得准”抓取逻辑：
    1. 右手保持现有动作，左手沿Z轴向下移动5cm
    2. 闭合左手夹爪
    3. 左手沿Z轴向上抬起5cm
    4. 左手移动到latest_marker2_position上方6cm处
    5. 松开左手夹爪
    6. 等待20步未结束则重试
    """
    global latest_marker2_position
    # 修复：使用规范的PoseObj类构造初始姿态，避免匿名对象问题
    class PoseObj:
        def __init__(self, pos_xyz, quat_xyzw, joint_angles):
            self.pos_xyz = pos_xyz
            self.quat_xyzw = quat_xyzw
            self.joint_angles = joint_angles

    # 步骤1：获取左手当前姿态（沿用200步默认姿态）
    left_current_pose = PoseObj(
        pos_xyz=np.array([0.4954, 0.0264, 0.2842]),
        quat_xyzw=np.array([0.0, -0.70682518, 0.0, 0.70738827]),
        joint_angles=DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[:7]
    )
    right_current_pose = PoseObj(
        pos_xyz=np.array([0.6847, -0.1095, 0.242]),
        quat_xyzw=np.array([0.0, -0.70682518, 0.0, 0.70738827]),
        joint_angles=DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[7:]
    )
    log_robot.info("="*80)
    log_robot.info("📌 开始执行非倒下场景“放得准”抓取逻辑")
    log_robot.info(f"   右手保持当前姿态：位置{right_current_pose.pos_xyz}，姿态{right_current_pose.quat_xyzw}")
    log_robot.info(f"   左手初始姿态：位置{left_current_pose.pos_xyz}，姿态{left_current_pose.quat_xyzw}")
    log_robot.info("="*80)

    # 重试计数器（用于判断20步是否结束，修复：改为20步，与需求一致）
    retry_count = 0
    max_retry_wait = 20  # 修复：从10步改为20步，匹配需求
    execute_success = False

    while retry_count < max_retry_wait and not execute_success:
        try:
            # 步骤1：左手沿Z轴向下移动5cm（-0.15米）
            log_robot.info(f"\n🔹 步骤1/5：左手沿Z轴向下移动5cm（重试次数：{retry_count}/{max_retry_wait}）")
            left_pose_after_down = move_arm_z_axis("left", left_current_pose, -0.15)
            if left_pose_after_down is None:
                log_robot.error("❌ 左手向下移动失败，准备重试")
                retry_count += 1
                time.sleep(0.5)
                continue

            # 步骤2：闭合左手夹爪
            log_robot.info("\n🔹 步骤2/5：闭合左手夹爪")
            gripper_close_success = control_gripper("left", "close")
            if not gripper_close_success:
                log_robot.error("❌ 左手夹爪闭合失败，准备重试")
                retry_count += 1
                time.sleep(0.5)
                continue

            # 步骤3：左手沿Z轴向上抬起5cm（+0.05米）
            log_robot.info("\n🔹 步骤3/5：左手沿Z轴向上抬起5cm")
            left_pose_after_up = move_arm_z_axis("left", left_pose_after_down, 0.05)
            if left_pose_after_up is None:
                log_robot.error("❌ 左手向上抬起失败，准备重试")
                retry_count += 1
                time.sleep(0.5)
                continue

            # 步骤4：检查latest_marker2_position有效性，移动到其上方6cm处
            log_robot.info("\n🔹 步骤4/5：左手移动到latest_marker2_position上方6cm处")
            if latest_marker2_position is None or not np.isfinite(latest_marker2_position).all():
                log_robot.error("❌ latest_marker2_position无效，准备重试")
                retry_count += 1
                time.sleep(0.5)
                continue
            # 计算目标位置（Z轴上方6cm → +0.06米）
            target_pos = np.array(latest_marker2_position)
            target_pos[2] += 0.06  # Z轴向上6cm
            # 保持左手当前姿态，移动到目标位置
            left_pose_at_marker = move_arm_to_target("left", target_pos, left_pose_after_up.quat_xyzw)
            if left_pose_at_marker is None:
                log_robot.error("❌ 左手移动到marker2上方失败，准备重试")
                retry_count += 1
                time.sleep(0.5)
                continue

            # 步骤5：松开左手夹爪
            log_robot.info("\n🔹 步骤5/5：松开左手夹爪")
            gripper_open_success = control_gripper("left", "open")
            if not gripper_open_success:
                log_robot.error("❌ 左手夹爪松开失败，准备重试")
                retry_count += 1
                time.sleep(0.5)
                continue

            # 所有步骤执行成功
            execute_success = True
            log_robot.info("="*80)
            log_robot.info("✅ “放得准”抓取逻辑执行全部成功！")
            log_robot.info("="*80)
            break

        except Exception as e:
            log_robot.error(f"❌ “放得准”逻辑执行异常：{e}，准备重试")
            retry_count += 1
            time.sleep(0.5)
            continue

    # 若重试次数耗尽仍未成功
    if not execute_success:
        log_robot.error("="*80)
        log_robot.error(f"❌ 重试{max_retry_wait}次后，“放得准”抓取逻辑仍未执行成功！")
        log_robot.error("="*80)



# ========== 内嵌物体倒下判断的辅助函数（供custom_pause_at_200_steps调用） ==========
def internal_judge_object_fall():
    """
    内部物体倒下判断函数，与main函数中的判断逻辑一致
    用于200步暂停时前置执行，更新全局错误标题
    """
    global z_positions, z_initial, z_max, z_diff_threshold, z_stage_threshold
    local_error_title = None
    # 校验必要数据
    if len(z_positions) == 0 or z_initial is None:
        log_robot.warning("【200步暂停前置】无有效Z轴数据，无法执行物体倒下判断")
        return None, local_error_title
    
    # 获取最终Z轴值
    latest_z = z_positions[-1]
    if not np.isfinite(latest_z):
        log_robot.warning("【200步暂停前置】最终Z轴值无效，无法执行物体倒下判断")
        return None, local_error_title
    
    # 计算Z轴差值
    z_diff = abs(latest_z - z_initial)
    # 判断倒下场景
    if z_diff < z_diff_threshold:
        if z_max < z_stage_threshold:
            local_error_title = "传送带阶段倒下"
        else:
            local_error_title = "称重台阶段倒下"
        log_robot.info(f"【200步暂停前置】物体倒下判断完成：{local_error_title}")
    else:
        log_robot.info(f"【200步暂停前置】Z轴差值{z_diff:.4f} ≥ 阈值{z_diff_threshold}，非倒下场景")
    
    return z_diff, local_error_title

# ========== 核心修改：200步暂停入口（内嵌物体倒下判断，确保全局错误标题非空） ==========
def custom_pause_at_200_steps(episode, step):
    """
    200步时的自定义暂停入口，核心优化：内嵌物体倒下判断，优先更新全局错误标题
    1.  强制打印入口日志，确认函数已执行
    2.  前置执行物体倒下判断，更新global_last_error_title
    3.  直接引用pos_data（latest_object_position）的坐标值，无需独立CSV读取
    4.  增强日志输出，明确打印手臂选择结果和姿态保持逻辑
    5.  抓取手臂执行IK求解，另一只手保持预设默认姿态（200步后固定姿态）
    6.  仅终端显示过程，后续可扩展为实际机械臂运动
    """
    global latest_object_position, global_last_error_title, z_initial, z_max, z_diff_threshold, z_stage_threshold

    # 1. 强制打印入口日志，确认函数执行（醒目提示，确保终端可见）
    log_robot.info("="*80)
    log_robot.info(f"🔴 【自定义暂停函数已触发】回合{episode}，步数{step}（200步触发）")
    log_robot.info("="*80)

    # 2. 【核心新增】前置执行物体倒下判断，优先更新全局错误标题
    log_robot.info("🔍 【200步暂停前置】开始执行物体倒下判断（优先更新全局错误标题）")
    z_diff, local_error_title = internal_judge_object_fall()
    # 更新全局错误标题
    if local_error_title is not None:
        global_last_error_title = local_error_title
        # 提前执行手臂判断日志，确保可见
        judge_grab_arm_by_error(global_last_error_title)
    else:
        log_robot.warning("【200步暂停前置】未检测到倒下场景，全局错误标题仍为空，使用默认左手抓取")
        global_last_error_title = "称重台阶段倒下"  # 兜底默认值
        judge_grab_arm_by_error(global_last_error_title)

    # 3. 直接获取pos_data坐标（无需独立CSV函数，直接引用）
    pos_x, pos_y, pos_z = latest_object_position
    # 校验坐标有效性 object_x
    if pos_x is None or pos_y is None or pos_z is None or not np.isfinite([pos_x, pos_y, pos_z]).all():
        log_robot.error("❌ 获取的pos_data坐标无效（None或非有限值），跳过IK求解")
        log_robot.info("="*80)
        return

    # 4. Z轴坐标转换（按公式：new_z = z - 0.828 + 0.2）
    new_z = pos_z - 0.828 + 0.2
    log_robot.info(f"✅ 坐标转换完成：")
    log_robot.info(f"   原始pos_data坐标 (x, y, z): ({pos_x:.4f}, {pos_y:.4f}, {pos_z:.4f})")
    log_robot.info(f"   转换后目标坐标 (x, y, new_z): ({pos_x:.4f}, {pos_y:.4f}, {new_z:.4f})")
    log_robot.info(f"   Z轴转换公式：new_z = {pos_z:.4f} - 0.828 + 0.2")

    # 5. 判断抓取手臂（此时全局错误标题已非空，不会再报警告）
    log_robot.info("🔍 开始根据错误场景判断抓取手臂...")
    # 优先使用全局错误标题，兜底处理极端情况
    if not global_last_error_title:
        log_robot.warning("⚠️  全局错误标题仍为空，使用默认抓取手臂（左手）")
        grab_arm = "left"
    else:
        grab_arm = judge_grab_arm_by_error(global_last_error_title)
    if grab_arm is None:
        log_robot.error("❌ 无法选定抓取手臂，使用默认左手抓取")
        grab_arm = "left"
        log_robot.info("="*80)
        return

    # 6. 初始化IK参数（简化版，无过渡姿态）
    log_robot.info("📋 初始化IK求解参数（仅输出初始姿态，无过渡姿态）")
    use_custom_ik_param = True
    joint_angles_as_q0 = True
    ik_solve_param = ikSolveParam()
    # SNOPT求解器参数
    ik_solve_param.major_optimality_tol = 1e-3
    ik_solve_param.major_feasibility_tol = 1e-3
    ik_solve_param.minor_feasibility_tol = 1e-3
    ik_solve_param.major_iterations_limit = 500
    # 约束和代价参数
    ik_solve_param.oritation_constraint_tol = 1e-3
    ik_solve_param.pos_constraint_tol = 1e-3
    ik_solve_param.pos_cost_weight = 1.0  # 高精度模式

    # 初始化末端执行器姿态消息
    eef_pose_msg = twoArmHandPoseCmd()
    eef_pose_msg.ik_param = ik_solve_param
    eef_pose_msg.use_custom_ik_param = use_custom_ik_param
    eef_pose_msg.joint_angles_as_q0 = joint_angles_as_q0

    # 初始关节角度：使用200步后默认姿态（非抓取手臂将保持该姿态）
    eef_pose_msg.hand_poses.left_pose.joint_angles = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[:7]
    eef_pose_msg.hand_poses.right_pose.joint_angles = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[7:]

    # 7. 设置左右手姿态（抓取手臂用转换后坐标，另一只手保持200步后默认姿态，确保日志可见）
    target_pos_xyz = np.array([pos_x, pos_y, new_z])
    target_quat_xyzw = [0.0, -0.70682518, 0.0, 0.70738827]  # 抓取姿态沿用默认

    if grab_arm == "right":
        # 右手：抓取手臂，使用转换后目标坐标
        eef_pose_msg.hand_poses.right_pose.pos_xyz = target_pos_xyz
        eef_pose_msg.hand_poses.right_pose.quat_xyzw = target_quat_xyzw
        # 左手：非抓取手臂，保持200步后默认姿态（全局常量）
        eef_pose_msg.hand_poses.left_pose.pos_xyz = np.array([0.4954, 0.0264, 0.2842])
        eef_pose_msg.hand_poses.left_pose.quat_xyzw = [0.0, -0.70682518, 0.0, 0.70738827]
        eef_pose_msg.hand_poses.left_pose.joint_angles = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[:7]
        # 增强日志：明确打印左右手姿态设置结果（确保终端可见）
        log_robot.info("✅ 【右手抓取 - 姿态设置完成】")
        log_robot.info(f"   右手（抓取手臂）目标位置：{target_pos_xyz}")
        log_robot.info(f"   右手（抓取手臂）目标四元数：{target_quat_xyzw}")
        log_robot.info(f"   左手（非抓取手臂）保持200步后默认位置：{eef_pose_msg.hand_poses.left_pose.pos_xyz}")
        log_robot.info(f"   左手（非抓取手臂）保持200步后默认四元数：{eef_pose_msg.hand_poses.left_pose.quat_xyzw}")
        log_robot.info(f"   左手（非抓取手臂）默认关节角度（度）：{DEFAULT_NON_GRAB_JOINT_ANGLES_DEG[:7]}")
    else:  # grab_arm == "left"
        # 左手：抓取手臂，使用转换后目标坐标
        eef_pose_msg.hand_poses.left_pose.pos_xyz = target_pos_xyz
        eef_pose_msg.hand_poses.left_pose.quat_xyzw = target_quat_xyzw
        # 右手：非抓取手臂，保持200步后默认姿态（全局常量）
        eef_pose_msg.hand_poses.right_pose.pos_xyz = np.array([0.6847, -0.1095, 0.242])
        eef_pose_msg.hand_poses.right_pose.quat_xyzw = [0.0, -0.70682518, 0.0, 0.70738827]
        eef_pose_msg.hand_poses.right_pose.joint_angles = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[7:]
        # 增强日志：明确打印左右手姿态设置结果（确保终端可见）
        log_robot.info("✅ 【左手抓取 - 姿态设置完成】")
        log_robot.info(f"   左手（抓取手臂）目标位置：{target_pos_xyz}")
        log_robot.info(f"   左手（抓取手臂）目标四元数：{target_quat_xyzw}")
        log_robot.info(f"   右手（非抓取手臂）保持200步后默认位置：{eef_pose_msg.hand_poses.right_pose.pos_xyz}")
        log_robot.info(f"   右手（非抓取手臂）保持200步后默认四元数：{eef_pose_msg.hand_poses.right_pose.quat_xyzw}")
        log_robot.info(f"   右手（非抓取手臂）默认关节角度（度）：{DEFAULT_NON_GRAB_JOINT_ANGLES_DEG[7:]}")

    # 肘部位置均设为0（不启用肘部约束，保持原样）
    eef_pose_msg.hand_poses.left_pose.elbow_pos_xyz = np.zeros(3)
    eef_pose_msg.hand_poses.right_pose.elbow_pos_xyz = np.zeros(3)

    # 8. 调用IK服务并输出指定格式结果（仅初始姿态，无过渡）
    log_robot.info(f"🚀 执行初始姿态IK求解（{grab_arm}手抓取，另一只手保持200步后默认姿态）")
    # 调用IK服务
    log_robot.error(f"ik的入口参数是这个：{eef_pose_msg}")
    res = call_ik_srv_simplified(eef_pose_msg)

    log_robot.info(f"看这个值和s2j读取的json值对应不：")
    # pos_data
    log_robot.info(f"366行的latest_object_position：{latest_object_position}")
    log_robot.info(f"这时候的latest_object_position是：{latest_object_position}")    #这时候的latest_object_position=latest_object_position按理说是已经到达想要的位置了
    log_robot.info(f"{res.success}")
    log_robot.info(f"来解决为什么没有数据的问题")
    log_robot.info(f"{res.hand_poses}")
    if res.success and res.hand_poses is not None:
        # 获取左右手实际姿态
        left_pose = res.hand_poses.left_pose
        right_pose = res.hand_poses.right_pose

        # 计算位置误差（抓取手臂误差重点输出，非抓取手臂标注“保持200步默认姿态”）
        if grab_arm == "right":
            grab_pos = target_pos_xyz
            grab_pose = right_pose
            non_grab_pose = left_pose
            non_grab_default_pos = np.array([0.4954, 0.0264, 0.2842])
            non_grab_default_joint = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[:7]
            grab_arm_name = "右手"
            non_grab_arm_name = "左手"
        else:
            grab_pos = target_pos_xyz
            grab_pose = left_pose
            non_grab_pose = right_pose
            non_grab_default_pos = np.array([0.6847, -0.1095, 0.242])
            non_grab_default_joint = DEFAULT_NON_GRAB_JOINT_ANGLES_RAD[7:]
            grab_arm_name = "左手"
            non_grab_arm_name = "右手"

        # 计算误差
        grab_pos_error = np.linalg.norm(grab_pose.pos_xyz - grab_pos)
        non_grab_pos_error = np.linalg.norm(non_grab_pose.pos_xyz - non_grab_default_pos)
        non_grab_joint_error = np.linalg.norm(non_grab_pose.joint_angles - non_grab_default_joint)

        # 弧度转角度
        left_joint_angles_deg = np.array(left_pose.joint_angles) * (180 / np.pi)
        right_joint_angles_deg = np.array(right_pose.joint_angles) * (180 / np.pi)

        # 按需求格式打印结果（增强日志，明确标注抓取/非抓取手臂，确保终端可见）
        log_robot.info("="*60)
        log_robot.info(f"✅ 【IK求解成功 - 初始姿态结果】")
        log_robot.info(f"   抓取手臂：{grab_arm_name}，非抓取手臂：{non_grab_arm_name}（保持200步默认姿态）")
        log_robot.info(f"   耗时：{res.time_cost:.2f} ms")
        log_robot.info(f"   {grab_arm_name}位置误差：{1e3*grab_pos_error:.2f} mm")
        log_robot.info(f"   {non_grab_arm_name}位置误差：{1e3*non_grab_pos_error:.2f} mm（默认姿态偏差）")
        log_robot.info(f"   {non_grab_arm_name}关节角度误差：{1e3*non_grab_joint_error:.2f} mrad（默认姿态偏差）")
        log_robot.info(f"   左手关节角度（度）：{np.round(left_joint_angles_deg, 2)}")
        log_robot.info(f"   右手关节角度（度）：{np.round(right_joint_angles_deg, 2)}")
        
        # 打印抓取手臂的目标与实际四元数
        if grab_arm == "right":
            log_robot.info(f"   右手（抓取）目标四元数：{target_quat_xyzw}")
            log_robot.info(f"   右手（抓取）实际四元数：{tuple(right_pose.quat_xyzw)}")
        else:
            log_robot.info(f"   左手（抓取）目标四元数：{target_quat_xyzw}")
            log_robot.info(f"   左手（抓取）实际四元数：{tuple(left_pose.quat_xyzw)}")
        log_robot.info("="*60)
    else:
        log_robot.error(f"❌ IK求解失败 - 求解状态：{res.success}")
        log_robot.info("="*60)

    # 9. 功能结束提示
    log_robot.info("ℹ️  自定义暂停功能执行完毕（仅终端显示，未执行实际机械臂运动），即将恢复任务")
    log_robot.info("="*80)

success_evt = threading.Event()
def env_success_callback(msg):
    log_model.info("env_success_callback!")
    if msg.data:
        success_evt.set()

# 全局变量存储物体位置和姿态
latest_object_position = None
latest_object_orientation = None
latest_marker1_position = None
latest_marker2_position = None

def box_grab_callback(msg):
    global latest_object_position, latest_object_orientation, last_z_pos, last_z_update_time, latest_object_position
    try:
        log_robot.debug(f"[回调触发] box_grab_callback 被调用！")
        p = msg.pose.position
        # log_robot.info(f"448行latest_object_position直接更新latest_object_position（对应pos_data[0], pos_data[1], pos_data[2]）:({latest_object_position})")
        latest_object_position = [p.x, p.y, p.z]
        latest_object_orientation = [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]
        # 直接更新latest_object_position（对应pos_data[0], pos_data[1], pos_data[2]）
        latest_object_position = [p.x, p.y, p.z]
        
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
    global latest_object_position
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
        # 直接使用pos_data，同时更新latest_object_position（确保数据一致性）
        latest_object_position = [pos_data[0], pos_data[1], pos_data[2]]
        log_robot.info(f"526行的写入csv文件的latest_object_position: {latest_object_position}")   #从开始之后就一直写   但是latest_object_position写到哪个文件中呢
        log_robot.info(f"应该和上面是一样的: {latest_object_position}")
        log_robot.info(f"应该和上面是一样的: {latest_object_position}")
        log_robot.info(f"四元数：{orient_data[0]}")
        writer.writerow([
            step, timestamp,
            pos_data[0], pos_data[1], pos_data[2],
            orient_data[0], orient_data[1], orient_data[2], orient_data[3]
        ])

# ========== 修复：图像维度校验与调整函数（解决Image must be 2D报错） ==========
def fix_image_dimension(image):
    """
    修复图像维度，确保满足imageio.imwrite要求（2D/3D，通道数1/3/4）
    :param image: 输入图像数组
    :return: 维度合法的图像数组
    """
    # 去除多余维度（如batch维度、单维度）
    while image.ndim > 3:
        # 移除长度为1的维度
        if image.shape[0] == 1:
            image = image.squeeze(0)
        else:
            # 若第一个维度不是1，取第一个元素
            image = image[0]
    
    # 处理2D图像（灰度图，无需调整）
    if image.ndim == 2:
        return image
    
    # 处理3D图像，确保通道数为1/3/4
    if image.ndim == 3:
        h, w, c = image.shape
        # 若通道数不合法，转换为RGB（3通道）
        if c not in [1, 3, 4]:
            # 取前3个通道，或重复单通道至3通道
            if c > 3:
                image = image[:, :, :3]
            else:
                # 单通道转3通道
                image = np.repeat(image, 3, axis=-1)
        return image
    
    # 极端情况：维度不足，返回空数组（避免报错）
    log_robot.warning("图像维度异常，已转换为默认灰度图")
    return np.zeros((480, 640), dtype=np.uint8)

# ========== 核心优化：解决错误记录重复保存问题 + 仅保存头部相机 ==========
def save_failure_record(failure_file_path, task, episode_record):
    global global_last_error_title, saved_failure_episodes
    episode_index = episode_record.get("episode_index")
    
    # 关键：判断该episode是否已保存过错误记录，避免重复
    if episode_index in saved_failure_episodes:
        log_robot.info(f"ℹ️ Episode {episode_index} 错误记录已保存，跳过重复写入")
        return
    
    # 保存错误标题到全局变量，供200步暂停时的手臂判断
    if "error" in episode_record and "传送带阶段倒下" in episode_record["error"]:
        global_last_error_title = "传送带阶段倒下"
        # 提前打印判断日志，确保日志可见
        log_robot.info(f"📌 检测到传送带阶段倒下错误，已更新全局错误标题：{global_last_error_title}")
    elif "error" in episode_record and "称重台阶段倒下" in episode_record["error"]:
        global_last_error_title = "称重台阶段倒下"
        # 提前打印判断日志，确保日志可见
        log_robot.info(f"📌 检测到称重台阶段倒下错误，已更新全局错误标题：{global_last_error_title}")
    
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
    
    # 关键：将该episode索引加入已保存集合，标记为已保存
    saved_failure_episodes.add(episode_index)


def conveyor_belt_fall_reaction(env, output_directory, episode, current_frame_map):
    global global_last_error_title, saved_failure_episodes
    log_robot.error(" 执行传送带阶段倒下反应逻辑")
    # 更新全局错误标题，并打印日志
    global_last_error_title = "传送带阶段倒下"
    log_robot.info(f"📌 已标记错误场景：{global_last_error_title}")
    
    # 先判断该episode是否已处理，避免重复执行
    if episode in saved_failure_episodes:
        log_robot.info(f"ℹ️ Episode {episode} 传送带倒下事件已处理，跳过重复操作")
        return
    
    if hasattr(env, 'stop_arm'):
        env.stop_arm()
    else:
        log_robot.warning("⚠️ 环境无stop_arm接口，通过停止标志位急停")
        stop_flag.set()
    if alarm_pub is not None:
        alarm_msg = f"CONVEYOR_BELT_FALL;EPISODE:{episode};TIME:{datetime.datetime.now().isoformat()}"
        alarm_pub.publish(alarm_msg)
        log_robot.info(f" 已发布报警消息：{alarm_msg}")
    
    # 核心优化：仅处理头部相机（过滤其他相机）
    head_cam_key = None
    for cam_key in current_frame_map.keys():
        # 匹配头部相机（包含head_cam/h等关键词，根据实际键名调整）
        if "head_cam" in cam_key or "observation.images.head_cam_h" in cam_key:
            head_cam_key = cam_key
            break
    
    if head_cam_key is None:
        log_robot.warning("❌ 未找到头部相机，跳过截图保存")
        return
    
    # 仅处理头部相机的帧
    frames = current_frame_map[head_cam_key]
    if frames:
        last_frame = frames[-1]
        # 修复：保存截图前先调整图像维度
        last_frame_fixed = fix_image_dimension(last_frame)
        screenshot_path = output_directory / f"fall_screenshot_ep{episode}_{head_cam_key}.png"
        # 使用修复后的图像保存
        imageio.imwrite(str(screenshot_path), (last_frame_fixed * 255).astype(np.uint8))
        log_robot.info(f" 传送带阶段倒下（头部相机）截图已保存至：{screenshot_path}")
        
        # 生成failure.json文件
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
                    "step_count": 1,
                    "z_final": float(latest_object_position[2]) if latest_object_position else None
                }
            ]
        }
        
        # 如果文件已存在，读取现有内容并追加（同时去重）
        if failure_json_path.exists():
            try:
                with open(failure_json_path, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
                
                # 去重：检查现有数据中是否已存在该episode
                existing_episode_indices = [ep.get("episode_index") for ep in existing_data.get("episodes", [])]
                if episode not in existing_episode_indices:
                    # 更新episode数量
                    existing_data["episode_num"] = len(existing_data["episodes"]) + 1
                    # 追加当前失败记录
                    existing_data["episodes"].append(failure_data["episodes"][0])
                    failure_data = existing_data
                else:
                    log_robot.info(f"ℹ️ Episode {episode} 已存在于failure_conveyor_belt.json，跳过重复追加")
                    
            except Exception as e:
                log_robot.warning(f"读取现有failure.json失败，将创建新文件: {e}")
        
        # 写入failure.json文件
        with open(failure_json_path, "w", encoding="utf-8") as f:
            json.dump(failure_data, f, ensure_ascii=False, indent=2)
        
        log_robot.info(f"❌ 失败记录已保存至failure.json: {failure_json_path}")
    
    # 标记该episode已处理，避免重复
    saved_failure_episodes.add(episode)
                

def weighing_platform_fall_reaction(env, output_directory, episode, current_frame_map, steps_records):
    global global_last_error_title, saved_failure_episodes
    log_robot.error("执行称重台阶段倒下反应逻辑")
    # 更新全局错误标题，并打印日志
    global_last_error_title = "称重台阶段倒下"
    log_robot.info(f"📌 已标记错误场景：{global_last_error_title}")
    
    # 先判断该episode是否已处理，避免重复执行
    if episode in saved_failure_episodes:
        log_robot.info(f"ℹ️ Episode {episode} 称重台倒下事件已处理，跳过重复操作")
        return
    
    if hasattr(env, 'move_to_safe_position'):
        log_robot.info("机械臂正在回归安全位置...")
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
    
    # 核心优化：仅处理头部相机（过滤其他相机）
    head_cam_key = None
    for cam_key in current_frame_map.keys():
        # 匹配头部相机（包含head_cam/h等关键词，根据实际键名调整）
        if "head_cam" in cam_key or "observation.images.head_cam_h" in cam_key:
            head_cam_key = cam_key
            break
    
    if head_cam_key is None:
        log_robot.warning("❌ 未找到头部相机，跳过截图和视频保存")
        return
    
    # 仅处理头部相机的帧
    frames = current_frame_map[head_cam_key]
    if frames and len(frames) >= end_step:
        fault_frames = frames[start_step:end_step]
        # 修复：视频帧维度校验
        fault_last_frame = fault_frames[-1]
        fault_last_frame_fixed = fix_image_dimension(fault_last_frame)
        fault_video_path = output_directory / f"fall_fault_video_ep{episode}_{head_cam_key}.mp4"
        # 视频保存（若仍报错，可对每个帧调用fix_image_dimension）
        try:
            imageio.mimsave(str(fault_video_path), fault_frames, fps=10)
        except ValueError as e:
            log_robot.warning(f"视频保存失败，尝试修复帧维度：{e}")
            fixed_fault_frames = [fix_image_dimension(frame) for frame in fault_frames]
            imageio.mimsave(str(fault_video_path), fixed_fault_frames, fps=10)
        log_robot.info(f" 故障片段（头部相机）已保存至：{fault_video_path}")
        
        screenshot_path2 = output_directory / f"fall_screenshot_ep{episode}_{head_cam_key}_weighing.png"
        imageio.imwrite(str(screenshot_path2), (fault_last_frame_fixed * 255).astype(np.uint8))
        log_robot.info(f" 称重台倒下（头部相机）截图已保存至：{screenshot_path2}")
    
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
        # 读取现有文件并追加（去重）
        if failure_json_path.exists():
            try:
                with open(failure_json_path, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
                # 去重：检查现有数据中是否已存在该episode
                existing_episode_indices = [ep.get("episode_index") for ep in existing_data.get("episodes", [])]
                if episode not in existing_episode_indices:
                    existing_data["episode_num"] = len(existing_data["episodes"]) + 1
                    existing_data["episodes"].append(failure_data["episodes"][0])
                    failure_data = existing_data
                else:
                    log_robot.info(f"ℹ️ Episode {episode} 已存在于failure_weighing_platform.json，跳过重复追加")
            except Exception as e:
                log_robot.warning(f"读取现有failure.json失败，将创建新文件: {e}")
        # 写入文件
        with open(failure_json_path, "w", encoding="utf-8") as f:
            json.dump(failure_data, f, ensure_ascii=False, indent=2)
        log_robot.info(f"❌ 称重台失败记录已保存至failure.json: {failure_json_path}")
    
    # 标记该episode已处理，避免重复
    saved_failure_episodes.add(episode)

def show_error_popup(error_title, error_msg):
    """替换为终端打印（彻底禁用Tkinter弹窗，增强日志输出）"""
    global global_last_error_title
    # 保存错误标题到全局变量
    global_last_error_title = error_title
    # 增强日志：醒目打印错误信息和对应的手臂判断提示
    log_robot.error(f"\n" + "="*60)
    log_robot.error(f"❌ 错误标题：{error_title}")
    log_robot.error(f"❌ 错误信息：{error_msg}")
    log_robot.error(f"📌 即将根据该错误场景判断抓取手臂：{error_title}")
    log_robot.error("="*60)

def main(config_path: str, episode: int):
    global z_positions, time_steps, global_last_error_title, cfg, saved_failure_episodes, pause_sub, stop_sub
    # 声明z_initial、z_max、z_diff_threshold、z_stage_threshold为全局变量，供内部倒下判断函数使用
    global z_initial, z_max, z_diff_threshold, z_stage_threshold
    try:
        # 初始化清空数据
        with data_lock:
            z_positions.clear()
            time_steps.clear()
        # 初始化全局错误标题和已保存失败episode集合
        global_last_error_title = None
        saved_failure_episodes.clear()  # 每次运行main函数清空已保存标记
        
        if not rospy.core.is_initialized():
            rospy.init_node(f"kuavo_eval_task2_ep{episode}", anonymous=True, disable_signals=True)
            log_robot.info("✅ 手动初始化ROS节点成功")
        else:
            log_robot.info(f"ℹ️ ROS节点已存在：{rospy.get_name()}")
        
        # 初始化ROS订阅者（修复原代码订阅者未初始化问题）
        global pause_sub, stop_sub
        pause_sub = rospy.Subscriber('/kuavo/pause_state', Bool, pause_callback, queue_size=10)
        stop_sub = rospy.Subscriber('/kuavo/stop_state', Bool, stop_callback, queue_size=10)
        log_robot.info("✅ ROS暂停/停止信号订阅者初始化成功")
        
        # 加载配置并赋值给全局变量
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
        
        # 倒下检测配置（全局变量，供内部判断函数使用）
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
            log_robot.info(f"已创建订阅对象：{sub_box_grab}")
            log_robot.info(f"订阅的话题名：{sub_box_grab.name}")
            log_robot.info(f"订阅的消息类型：{sub_box_grab.data_class._type}")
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
        log_robot.info(f"原始观测数据键: {list(numpy_observation.keys())}")
        # 从numpy_observation中提取state（适配不同键名）
        state_data = numpy_observation.get("observation.state", 
                                          numpy_observation.get("state", 
                                                              np.zeros((16,), dtype=np.float32)))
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
                log_robot.info("收到停止信号，退出机械臂运动")
                break
            
            start_time = time.time()
            current_timestamp = datetime.datetime.now().isoformat()
            
            # 记录坐标（同时更新latest_object_position）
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
                        log_robot.info(f"物体初始Z轴位置：{z_initial:.4f}")
            
            # 记录最大Z轴
            if latest_object_position is not None:
                current_z = latest_object_position[2]
                if np.isfinite(current_z):
                    z_max = max(z_max, current_z)
                    log_robot.debug(f"全程最大Z轴位置更新：{z_max:.4f}（Step {step}）")
            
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
                # 写入前先去重
                existing_episode_indices = [ep.get("episode_index") for ep in data.get("episodes", [])]
                if episode not in existing_episode_indices:
                    data["episodes"].append(episode_record)
                    data["episode_num"] = len(data["episodes"])
                    with open(json_file_path, "w") as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
                else:
                    log_robot.info(f"ℹ️ Episode {episode} 已存在于evaluation_autotest.json，跳过重复追加")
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
            
            # 构建完整的observation（包含state）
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
            # 转换为模型要求的格式
            observation["observation.state"] = torch.tensor(current_state, dtype=torch.float32).unsqueeze(0).to(device)
            log_robot.debug(f"添加的observation.state形状: {observation['observation.state'].shape}")
            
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
            js = numpy_observation.get("observation.state", numpy_observation.get("state", None))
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

            # 200步判断与自定义暂停入口（强制触发，确保函数执行）
            if step == 200 and not done:
                log_robot.warning(f"🔴 即将触发200步自定义暂停函数（step={step}）")
                custom_pause_at_200_steps(episode, step)
                # 暂停10秒，期间仍检查停止信号
                pause_remaining = 10.0
                while pause_remaining > 0 and not stop_flag.is_set():
                    time.sleep(0.1)
                    pause_remaining -= 0.1
                if stop_flag.is_set():
                    log_robot.info("暂停期间收到停止信号，退出任务")
                    break
            # ==============================================================
            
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
        log_robot.info("物体Z轴数据汇总：")
        log_robot.info(f"   初始Z轴位置：{z_initial:.4f}" if z_initial is not None else "   初始Z轴位置：无数据")
        log_robot.info(f"   最终Z轴位置：{latest_object_position[2]:.4f}" if (latest_object_position and np.isfinite(latest_object_position[2])) else "   最终Z轴位置：无数据")
        log_robot.info(f"   全程最大Z轴位置：{z_max:.4f}")
        if z_initial is not None and latest_object_position is not None and np.isfinite(latest_object_position[2]):
            z_diff = abs(latest_object_position[2] - z_initial)
            log_robot.info(f"   初始-最终Z轴差值（绝对值）：{z_diff:.4f}")
            # 提前打印场景判断提示
            # log_robot.info(f"🔍 Z轴差值{z_diff:.4f} ? 阈值{z_diff_threshold}，即将判断具体倒下场景...")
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
                    # 主动调用手臂判断，确保日志输出
                    judge_grab_arm_by_error(error_title)
                else:
                    error_title = "称重台阶段倒下"
                    error_msg = (f"物体在称重台阶段倒下！\n初始Z轴：{z_initial:.4f}\n最终Z轴：{latest_object_position[2]:.4f}\n"
                                f"差值：{z_diff:.4f} < 阈值{z_diff_threshold}\n全程最大Z轴：{z_max:.4f} ≥ {z_stage_threshold}")
                    error_type = "weighing_platform_fall"
                    weighing_platform_fall_reaction(env, output_directory, episode, frame_map, steps_records)
                    # 主动调用手臂判断，确保日志输出
                    judge_grab_arm_by_error(error_title)
                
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
                # 写入前去重
                existing_episode_indices = [ep.get("episode_index") for ep in data.get("episodes", [])]
                if episode not in existing_episode_indices:
                    data["episodes"].append(failure_episode_record)
                    data["episode_num"] = len(data["episodes"])
                    with open(json_file_path, "w") as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
                else:
                    log_robot.info(f"ℹ️ Episode {episode} 已存在于evaluation_autotest.json，跳过重复追加")
                sys.exit(1)

            # 非倒下场景判断：执行左手“放得准”抓取逻辑
            if z_diff >= z_diff_threshold:
                if z_max >= z_stage_threshold:
                    log_robot.info(f"非倒下场景，左手2场景放的不准")
                    # 调用“放得准”核心执行函数
                    execute_accurate_place()
       



        # 最终保存Z轴图像
        z_plot_path = output_directory / f"z_position_episode_{episode}.png"
        save_z_position_plot(z_plot_path, time_steps, z_positions)
        
        # 保存视频（仅保存头部相机）
        fps = env.ros_rate if hasattr(env, 'ros_rate') else 30
        # 筛选头部相机
        head_cam_key = None
        for cam_key in cam_keys:
            if "head_cam" in cam_key or "observation.images.head_cam_h" in cam_key:
                head_cam_key = cam_key
                break
        if head_cam_key is not None:
            frames = frame_map[head_cam_key]
            if frames:
                output_path = output_directory / f"rollout_{episode}_{head_cam_key}.mp4"
                # 修复：视频保存前校验帧维度
                try:
                    imageio.mimsave(str(output_path), frames, fps=fps)
                except ValueError as e:
                    log_robot.warning(f"视频{output_path}保存失败，尝试修复帧维度：{e}")
                    fixed_frames = [fix_image_dimension(frame) for frame in frames]
                    imageio.mimsave(str(output_path), fixed_frames, fps=fps)
        else:
            log_robot.warning("❌ 未找到头部相机，跳过视频保存")
        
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
        
        # 保存到普通结果文件（去重）
        data = {}
        if json_file_path.exists():
            try:
                with open(json_file_path, "r") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        if "episodes" not in data:
            data = {"task": task, "episode_num": 0, "episodes": []}
        # 去重：检查是否已存在该episode
        existing_episode_indices = [ep.get("episode_index") for ep in data.get("episodes", [])]
        if episode not in existing_episode_indices:
            data["episodes"].append(episode_record)
            data["episode_num"] = len(data["episodes"])
            with open(json_file_path, "w") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            log_robot.info(f"ℹ️ Episode {episode} 已存在于evaluation_autotest.json，跳过重复追加")
        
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
    # 若需单episode执行，直接调用main
    main(config_path, 1)
    # 若需批量执行多个episode，可添加循环
    # for ep in range(1, 5):  # 执行episode 1到4
    #     main(config_path, ep)
    #     time.sleep(2)  # 间隔2秒，避免资源占用过高