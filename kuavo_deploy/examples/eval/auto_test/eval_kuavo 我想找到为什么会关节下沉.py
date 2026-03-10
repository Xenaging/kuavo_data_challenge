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

import math, random

# ========== 新增：添加跨目录引用路径 + 导入Utils类 ==========
# 添加utils.py所在目录到Python路径
# 添加utils所在目录到Python路径（只加一次）
utils_root = Path("/home/robot/Kuavo_Data_Challenge_zhu/kuavo-ros-opensource/src/data_challenge_simulator")
if str(utils_root) not in sys.path:
    sys.path.insert(0, str(utils_root))
    
try:
    from utils import Utils  # 导入你提供的Utils类
    log_robot.info("✅ 成功导入跨目录的Utils类")
except ImportError as e:
    log_robot.error(f"❌ 导入Utils类失败: {e}")
    log_robot.error("⚠️ 尝试使用备用路径导入...")
    # 备用导入方式（如果上面失败）
    sys.path.append('/home/robot/Kuavo_Data_Challenge_zhu/kuavo-ros-opensource/src/data_challenge_simulator')
    try:
        from utils.utils import Utils
        log_robot.info("✅ 备用路径导入Utils类成功")
    except:
        log_robot.error("❌ 所有导入方式都失败，请检查路径是否正确")
        raise

# ========== 新增：导入Kuavo SDK相关类（适配Utils.compute_pose） ==========
try:
    from kuavo_humanoid_sdk import KuavoPose, KuavoRobotState, KuavoRobot
    from scipy.spatial.transform import Rotation as R
    log_robot.info("✅ 成功导入Kuavo SDK相关类")
except ImportError as e:
    log_robot.error(f"❌ 导入Kuavo SDK失败: {e}")
    raise

# ========== 固定四元数定义（全局常量）==========
ORI_FINAL = (-0.2984213394927986, -0.7120386976902843, 0.5975628002405355, 0.2164816317740088)
log_robot.info(f"📌 第二次放置固定四元数: {ORI_FINAL}")

# ========== 新增IK求解相关导入（保留，但后续会替换）==========
import rospy
import numpy as np
from kuavo_msgs.msg import twoArmHandPoseCmd, ikSolveParam
from kuavo_msgs.srv import twoArmHandPoseCmdSrv
from sensor_msgs.msg import JointState

# ========== 新增FK求解相关导入（保留）==========
import rospy
import numpy as np
from kuavo_msgs.srv import fkSrv

# ========== 核心修改：替换原有IK函数为使用Utils.compute_pose的版本 ==========
def solve_ik_for_marker_position(target_pos_xyz: list, current_quat: list = None, use_fixed_quat: bool = False) -> list:
    """
    改进版IK求解函数：使用Utils.compute_pose，支持固定四元数
    Args:
        target_pos_xyz: 目标位置三维坐标 [x,y,z]（世界坐标系）
        current_quat: 夹爪当前四元数 [x, y, z, w]
        use_fixed_quat: 是否使用固定的ORI_FINAL四元数（第二次放置时设为True）
    Returns:
        list: 左臂7个关节的角度（度），求解失败返回None
    """
    # 1. 参数校验
    if not isinstance(target_pos_xyz, (list, np.ndarray)) or len(target_pos_xyz) != 3:
        log_robot.error(f"❌ 目标位置格式错误：{target_pos_xyz}，需为[x,y,z]三维列表/数组")
        return None
    
    # 2. 初始化ROS节点
    if not rospy.core.is_initialized():
        rospy.init_node("kuavo_ik_solver", anonymous=True, disable_signals=True)
    time.sleep(0.5)
    
    try:
        # 3. 获取机器人实例和状态（适配Kuavo SDK）
        robot = KuavoRobot()
        robot_state = KuavoRobotState()
        
        # 4. 确定使用的四元数
        if use_fixed_quat:
            target_quat = ORI_FINAL
            log_robot.info(f"🔒 使用固定四元数: {target_quat}")
        elif current_quat is not None:
            target_quat = current_quat
            log_robot.info(f"ℹ️ 使用当前夹爪四元数: {target_quat}")
        else:
            # 默认四元数（备用）
            target_quat = [0.25936443181130997, -0.16012372169018393, -0.8104115618473008, 0.5003234810475115]
            log_robot.info(f"ℹ️ 未指定四元数，使用默认值: {target_quat}")
        
        # 5. 使用Utils.compute_pose进行IK求解（核心修改）
        left_q, _ = Utils.compute_pose(
            robot=robot,
            robot_state=robot_state,
            mode="left",  # 只求解左臂
            pos_left=target_pos_xyz,
            quat_left=target_quat
        )
        
        # 6. 弧度转角度
        left_joint_deg = np.rad2deg(left_q).tolist()
        
        # 7. 打印求解结果
        log_robot.info("="*80)
        log_robot.info(f"📊 IK求解结果（左臂关节角度）")
        log_robot.info("="*80)
        for i in range(7):
            log_robot.info(f"   关节{i+1}：{left_joint_deg[i]:.1f}° (弧度：{left_q[i]:.4f})")
        log_robot.info("="*80)
        
        return left_joint_deg
    
    except RuntimeError as e:
        log_robot.error(f"❌ IK求解失败：{e}")
        return None
    except Exception as e:
        log_robot.error(f"❌ IK求解过程出错：{e}")
        log_robot.error(traceback.format_exc())
        return None

# ========== 核心：FK正解函数（保持不变）==========
def solve_fk_for_joint_angles(joint_angles_rad: list, arm_side: str = "left") -> np.ndarray:
    """
    调用Kuavo的FK服务，根据关节角度求解末端执行器的实际三维位置
    Args:
        joint_angles_rad: 7个关节的角度（弧度），左臂/右臂均可
        arm_side: 机械臂侧（"left"/"right"）
    Returns:
        np.ndarray: 末端执行器三维位置 [x,y,z]，求解失败返回None
    """
    # 1. 参数校验
    if not isinstance(joint_angles_rad, (list, np.ndarray)) or len(joint_angles_rad) != 7:
        log_robot.error(f"❌ 关节角度格式错误：{joint_angles_rad}，需为7个弧度值的列表/数组")
        return None
    
    # 2. 初始化ROS节点（避免重复初始化）
    if not rospy.core.is_initialized():
        rospy.init_node("kuavo_fk_solver", anonymous=True, disable_signals=True)
    time.sleep(0.5)
    
    # 3. 构造14个关节角度（左臂+右臂，右臂用默认值）
    full_joint_angles = np.zeros(14, dtype=np.float32)
    if arm_side == "left":
        full_joint_angles[0:7] = joint_angles_rad  # 左臂占前7位
    else:
        full_joint_angles[7:14] = joint_angles_rad # 右臂占后7位
    
    # 4. 调用FK服务
    try:
        rospy.wait_for_service('/ik/fk_srv', timeout=5.0)
        fk_srv = rospy.ServiceProxy('/ik/fk_srv', fkSrv)
        log_robot.info(f"🔍 调用FK服务求解{arm_side}臂实际位置...")
        fk_result = fk_srv(full_joint_angles)
    except rospy.ServiceException as e:
        log_robot.error(f"❌ FK服务调用失败：{e}")
        return None
    except rospy.ROSException as e:
        log_robot.error(f"❌ 等待FK服务超时：{e}")
        return None
    
    # 5. 处理结果
    if not fk_result.success:
        log_robot.error(f"❌ FK求解失败！success={fk_result.success}")
        return None
    
    # 6. 提取对应臂的末端位置
    if arm_side == "left":
        actual_pos = np.array(fk_result.hand_poses.left_pose.pos_xyz, dtype=np.float32)
    else:
        actual_pos = np.array(fk_result.hand_poses.right_pose.pos_xyz, dtype=np.float32)
    
    log_robot.info(f"✅ FK求解成功！{arm_side}臂实际位置：{actual_pos}")
    return actual_pos

# ========== IK求解参数配置（全局）==========
# 是否使用自定义IK参数
use_custom_ik_param = True
# 是否用指定关节角度作为初始猜测
joint_angles_as_q0 = False
# IK求解器参数（沿用示例配置）
ik_solve_param = ikSolveParam()
ik_solve_param.major_optimality_tol = 1e-3
ik_solve_param.major_feasibility_tol = 1e-3
ik_solve_param.minor_feasibility_tol = 1e-3
ik_solve_param.major_iterations_limit = 100
ik_solve_param.oritation_constraint_tol = 1e-3
ik_solve_param.pos_constraint_tol = 1e-3  # 位置精度0.001m
ik_solve_param.pos_cost_weight = 1.0      # 高位置精度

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

# ========== 新增关节角度控制函数（参考提供的示例代码） ==========
# 机械臂关节限制常量
JOINT_LIMIT_RAD = np.pi  # ±π 弧度
SAFE_JOINT_LIMIT_RAD = JOINT_LIMIT_RAD * 0.95  # 留5%余量
NUM_JOINTS = 14  # Kuavo机械臂关节数量

def deg2rad(degrees: list) -> list:
    """角度转弧度"""
    return [np.deg2rad(d) for d in degrees]

def rad2deg(radians: list) -> list:
    """弧度转角度"""
    return [np.rad2deg(r) for r in radians]

def clamp_joint_angles(angles: list, limit: float = SAFE_JOINT_LIMIT_RAD) -> list:
    """限制关节角度在安全范围内"""
    clamped = []
    for i, angle in enumerate(angles):
        clamped_angle = np.clip(angle, -limit, limit)
        if abs(angle) > limit:
            log_robot.warning(f"⚠️ 关节{i}角度超限: {np.rad2deg(angle):.1f}°，已限制为{np.rad2deg(clamped_angle):.1f}°")
        clamped.append(clamped_angle)
    return clamped

def arm_interpolate_joint(q0: list, q1: list, steps: int = 20) -> list:
    """
    生成从 q0 到 q1 的平滑插值轨迹
    """
    if len(q0) != NUM_JOINTS or len(q1) != NUM_JOINTS:
        raise ValueError(f"期望{NUM_JOINTS}个关节角度，实际q0:{len(q0)}个，q1:{len(q1)}个")
    
    trajectory = []
    for i in range(steps):
        ratio = i / float(steps)
        joint_angles = []
        for j in range(NUM_JOINTS):
            # 线性插值
            angle = q0[j] + ratio * (q1[j] - q0[j])
            # 每一步都检查并限制范围
            angle = np.clip(angle, -SAFE_JOINT_LIMIT_RAD, SAFE_JOINT_LIMIT_RAD)
            joint_angles.append(angle)
        trajectory.append(joint_angles)
    
    return trajectory

def move_to_joint_angles(env, target_angles: list, steps: int = 20) -> None:
    """
    移动到目标关节角度（参考示例代码实现）
    """
    # 校验目标角度
    if len(target_angles) != NUM_JOINTS:
        raise ValueError(f"目标关节角度数量错误: {len(target_angles)}，期望{NUM_JOINTS}个")
    
    # 获取当前关节角度
    try:
        current_angles = env.robot_state.arm_joint_state().position
        # 确保返回14个关节角度
        if len(current_angles) != NUM_JOINTS:
            log_robot.warning(f"当前关节角度数量异常: {len(current_angles)}，期望{NUM_JOINTS}个")
            if len(current_angles) < NUM_JOINTS:
                current_angles = list(current_angles) + [0.0] * (NUM_JOINTS - len(current_angles))
            else:
                current_angles = current_angles[:NUM_JOINTS]
    except Exception as e:
        log_robot.error(f"获取当前关节角度失败: {e}，使用全零初始值")
        current_angles = [0.0] * NUM_JOINTS
    
    # 打印当前角度
    current_deg = rad2deg(current_angles)
    log_robot.info(f"🤖 当前关节角度: {[f'{d:.1f}' for d in current_deg]}°")
    
    # 生成插值轨迹
    arm_inter = arm_interpolate_joint(current_angles, target_angles, steps=steps)
    
    # 执行插值运动  
    for idx, joint_angles in enumerate(arm_inter):
        if not check_control_signals():
            log_robot.info("🛑 关节角度插值被停止")
            return
        
        # 每10步打印一次进度
        if idx % 10 == 0:
            angle_deg = rad2deg(joint_angles)
            log_robot.info(f"🔄 机械臂运动进度 {idx}/{steps}，当前关节角度: {[f'{d:.1f}' for d in angle_deg[:7]]}° (左手)")
            log_robot.info(f"手臂动没动")
        
        # 发布关节角度
        try:
            env.robot.control_arm_joint_positions(joint_angles)   #这是拿起来快慢的关键
            time.sleep(0.1)
        except Exception as e:
            log_robot.error(f"发布关节角度失败: {e}")
            continue
        
        time.sleep(0.01)  # 控制运动速度

def kuavo_eval(config_path: str, episode: int):
    """
    外部autotest脚本调用的入口函数（必须命名为kuavo_eval）
    Args:
        config_path: 配置文件路径
        episode: 第几轮测试
    """
    log_robot.info(f"\n{'='*80}")
    log_robot.info(f"🚀 外部调用 kuavo_eval 函数 - Episode {episode}")
    log_robot.info(f"🔧 配置文件路径: {config_path}")
    log_robot.info(f"{'='*80}\n")
    
    # 调用主程序逻辑
    main(config_path, episode)

# ========== 修改后的夹爪控制函数（核心修改：第二次放置使用固定四元数） ==========
def control_left_gripper_open_then_close(env, current_joint_state, duration=10.0):
    """
    夹爪张开闭合控制 + 4.5秒闭合保持 + 关节5设置为-120度
    直接通过关节角度控制，不使用IK服务
    新增：两次抓取放置（marker2原始位置 + Y轴-0.05）
    修正：所有IK目标位置Z轴减去0.788（坐标系转换）
    核心修改：第二次放置使用固定四元数ORI_FINAL
    关键修复：锁死右手关节，防止下沉
    """
    log_robot.info(f"🤏 开始执行左手夹爪先张开后闭合操作 + 关节5设置为-120度 + 两次抓取放置（Z轴-0.788修正）")
    
    try:
        # 1. 停止模型控制
        if hasattr(env, 'stop_arm'):
            env.stop_arm()
            log_robot.info("✅ 已停止模型对机械臂的控制")
        
        # 2. 夹爪参数配置
        gripper_open_value = 0.0    # 夹爪张开值
        gripper_close_value = 1.0   # 夹爪闭合值
        open_duration = 2.5         # 张开持续时间
        close_duration = 1          # 闭合持续时间
        keep_close_duration = 5     # 闭合后保持时间（5秒）
        z_offset = 0.288            # 坐标系转换：Z轴需要减去的偏移量
        
        # 3. 关键修复：保存右手关节初始角度，用于锁死
        if len(current_joint_state) >= 14:
            # 保存右手关节初始角度（索引7-13）
            right_arm_fixed_angles = current_joint_state[7:14].copy()
            log_robot.info(f"🔒 锁死右手关节角度：{np.round(right_arm_fixed_angles, 4)}")
        else:
            log_robot.warning("⚠️ 关节状态数据不足，无法锁死右手关节")
            right_arm_fixed_angles = None
        
        # 4. 第一步：控制夹爪张开并保持2.5秒
        log_robot.info(f"🔓 控制左手夹爪张开，保持2.5秒")
        action = np.copy(current_joint_state)
        
        # 关键修复：每次更新action时，强制恢复右手关节角度
        if right_arm_fixed_angles is not None and len(action) >= 14:
            action[7:14] = right_arm_fixed_angles
        
        if env.which_arm == "both":
            action[7] = gripper_open_value  # 左手夹爪控制位
            log_robot.info(f"控制夹爪张开的关节角度{action}")
        else:
            action[-1] = gripper_open_value  # 单臂模式下最后一维控制夹爪
        env.step(action)
        
        # 保持张开状态
        open_start_time = time.time()
        while (time.time() - open_start_time) < open_duration and not stop_flag.is_set():
            elapsed = time.time() - open_start_time
            remaining = open_duration - elapsed
            log_robot.info(f"🔓 左手夹爪保持张开状态 (已运行: {elapsed:.1f}s, 剩余: {remaining:.1f}s)")
            
            # 关键修复：持续发送包含锁死右手的指令
            if right_arm_fixed_angles is not None and len(action) >= 14:
                action[7:14] = right_arm_fixed_angles
            env.step(action)  # 持续发送保持指令
            time.sleep(0.05)
        
        # 5. 第二步：控制夹爪闭合并保持1秒
        log_robot.info(f"🔒 控制左手夹爪闭合，保持1秒")
        
        # 关键修复：更新夹爪状态前先恢复右手关节角度
        if right_arm_fixed_angles is not None and len(action) >= 14:
            action[7:14] = right_arm_fixed_angles
        
        if env.which_arm == "both":
            log_robot.info(f"控制夹爪闭合前的关节角度{action}")
            action[7] = gripper_close_value   #左手夹爪闭合
            log_robot.info(f"控制夹爪闭合并保持1秒的关节角度{action}，其他关节已锁死右手")
        else:
            action[-1] = gripper_close_value
            log_robot.info(f"控制夹爪闭合并保持1秒的关节角度{action}，其他关节已锁死右手")
        env.step(action)
        
        # 保持闭合状态
        close_start_time = time.time()
        while (time.time() - close_start_time) < close_duration and not stop_flag.is_set():
            elapsed = time.time() - close_start_time
            remaining = close_duration - elapsed
            log_robot.info(f"🔒 左手夹爪保持闭合状态 (已运行: {elapsed:.1f}s, 剩余: {remaining:.1f}s)")
            
            # 关键修复：持续发送包含锁死右手的指令
            if right_arm_fixed_angles is not None and len(action) >= 14:
                action[7:14] = right_arm_fixed_angles
            env.step(action)  # 持续发送保持指令
            time.sleep(0.05)

        # 6. 夹爪闭合后额外保持5秒
        log_robot.info(f"🔒 开始额外保持夹爪闭合状态8.5秒")
        keep_close_start_time = time.time()
        while (time.time() - keep_close_start_time) < keep_close_duration and not stop_flag.is_set():
            elapsed = time.time() - keep_close_start_time
            remaining = keep_close_duration - elapsed
            log_robot.info(f"🔒 左手夹爪持续闭合保持 (已运行: {elapsed:.1f}s, 剩余: {remaining:.1f}s)")
            
            # 关键修复：持续发送包含锁死右手的指令
            if right_arm_fixed_angles is not None and len(action) >= 14:
                action[7:14] = right_arm_fixed_angles
            
            # 持续发送闭合指令确保夹爪保持闭合 + 右手锁死
            env.step(action)
            time.sleep(0.05)
        
        # 6. 分步执行关节调整（核心修改：替换为指定的完整关节角度）
        log_robot.info("🔧 开始调整到指定的完整关节角度（夹爪闭合后）")
        
        # ===== 第一步：获取当前完整关节角度（14个）=====
        try:
            current_full_joints = env.robot_state.arm_joint_state().position
            if len(current_full_joints) < 14:
                current_full_joints = list(current_full_joints) + [0.0] * (14 - len(current_full_joints))
            current_full_joints = current_full_joints[:14]
        except Exception as e:
            log_robot.error(f"获取当前关节状态失败: {e}，使用当前动作状态")
            current_full_joints = list(action[:14]) if len(action) >=14 else [0.0]*14
        
        # 打印初始关节角度
        log_robot.info("="*80)
        log_robot.info(f"📊 初始关节角度信息（调整前）")
        log_robot.info("="*80)
        left_joints_deg = rad2deg(current_full_joints[:7])
        right_joints_deg = rad2deg(current_full_joints[7:14])
        log_robot.info(f"🤖 左手关节角度：{[f'{d:.1f}' for d in left_joints_deg]}°")
        log_robot.info(f"   关节1: {left_joints_deg[0]:.1f}° | 关节2: {left_joints_deg[1]:.1f}° | 关节3: {left_joints_deg[2]:.1f}°")
        log_robot.info(f"   关节4: {left_joints_deg[3]:.1f}° | 关节5: {left_joints_deg[4]:.1f}° | 关节6: {left_joints_deg[5]:.1f}° | 关节7: {left_joints_deg[6]:.1f}°")
        log_robot.info(f"🤖 右手关节角度：{[f'{d:.1f}' for d in right_joints_deg]}°")
        log_robot.info(f"   关节1: {right_joints_deg[0]:.1f}° | 关节2: {right_joints_deg[1]:.1f}° | 关节3: {right_joints_deg[2]:.1f}°")
        log_robot.info(f"   关节4: {right_joints_deg[3]:.1f}° | 关节5: {right_joints_deg[4]:.1f}° | 关节6: {right_joints_deg[5]:.1f}° | 关节7: {right_joints_deg[6]:.1f}°")
        log_robot.info("="*80)
        
        # ===== 第二步：执行指定的完整关节角度（替换原来仅调整关节4的逻辑）=====
        log_robot.info("🔹 执行指定的完整关节角度（左臂 [0, 0, 0, -120, -90, 0, 0]、右臂 [20, 0, 0, -120, 90, 0, 0]）")
        # 目标关节角度（度）
        target_angles_deg = [
            0, 0, 0, -120, -90, 0, 0,   # 左臂7个关节
            20, 0, 0, -120, 90, 0, 0    # 右臂7个关节
        ]
        # 转换为弧度
        target_angles_rad = deg2rad(target_angles_deg)
        # 安全限制关节角度
        target_angles_rad = clamp_joint_angles(target_angles_rad)
        
        # 打印目标关节角度
        log_robot.info("="*80)
        log_robot.info(f"📊 目标关节角度信息")
        log_robot.info("="*80)
        target_left_deg = rad2deg(target_angles_rad[:7])
        target_right_deg = rad2deg(target_angles_rad[7:14])
        log_robot.info(f"🤖 左臂目标角度：{[f'{d:.1f}' for d in target_left_deg]}°")
        log_robot.info(f"   关节1: {target_left_deg[0]:.1f}° | 关节2: {target_left_deg[1]:.1f}° | 关节3: {target_left_deg[2]:.1f}°")
        log_robot.info(f"   关节4: {target_left_deg[3]:.1f}° | 关节5: {target_left_deg[4]:.1f}° | 关节6: {target_left_deg[5]:.1f}° | 关节7: {target_left_deg[6]:.1f}°")
        log_robot.info(f"🤖 右臂目标角度：{[f'{d:.1f}' for d in target_right_deg]}°")
        log_robot.info(f"   关节1: {target_right_deg[0]:.1f}° | 关节2: {target_right_deg[1]:.1f}° | 关节3: {target_right_deg[2]:.1f}°")
        log_robot.info(f"   关节4: {target_right_deg[3]:.1f}° | 关节5: {target_right_deg[4]:.1f}° | 关节6: {target_right_deg[5]:.1f}° | 关节7: {target_right_deg[6]:.1f}°")
        log_robot.info("="*80)
        
        # 调用move_to_joint_angles执行动作（30步平滑移动）
        move_to_joint_angles(env, target_angles_rad, steps=30)
        
        # 验证执行结果
        after_step1_joints = env.robot_state.arm_joint_state().position[:14]
        after_step1_left_deg = rad2deg(after_step1_joints[:7])
        after_step1_right_deg = rad2deg(after_step1_joints[7:14])
        log_robot.info("="*80)
        log_robot.info(f"📊 执行后关节角度信息")
        log_robot.info("="*80)
        log_robot.info(f"🤖 左臂实际角度：{[f'{d:.1f}' for d in after_step1_left_deg]}°")
        log_robot.info(f"   关节4目标值: -120.0° | 实际值: {after_step1_left_deg[3]:.1f}°")
        log_robot.info(f"   关节5目标值: -90.0° | 实际值: {after_step1_left_deg[4]:.1f}°")
        log_robot.info(f"🤖 右臂实际角度：{[f'{d:.1f}' for d in after_step1_right_deg]}°")
        log_robot.info(f"   关节1目标值: 20.0° | 实际值: {after_step1_right_deg[0]:.1f}°")
        log_robot.info(f"   关节5目标值: 90.0° | 实际值: {after_step1_right_deg[4]:.1f}°")
        log_robot.info("="*80)
        
        # 保持当前位置1秒
        log_robot.info("⏳ 保持指定关节角度位置1秒...")
        hold_start = time.time()
        while (time.time() - hold_start) < 1.0 and not stop_flag.is_set():
            env.robot.control_arm_joint_positions(after_step1_joints)
            time.sleep(0.01)
        
        # ========== 封装：单次IK+移动+FK验证函数（核心修改：替换为你的精确抓取逻辑） ==========
        def single_ik_place(env, target_pos_original, place_index, after_step1_joints, current_joint_state, use_fixed_quat=False):
            """
            单次IK求解→移动→FK验证→临时松开夹爪
            核心修改：使用你提供的「左手精确抓取位置计算+固定四元数IK」逻辑
            Args:
                env: 环境实例
                target_pos_original: 原始目标位置 [x,y,z]（未转换）
                place_index: 第几次放置（日志区分）
                after_step1_joints: 关节调整后的基础关节角度
                current_joint_state: 夹爪控制用的关节状态
                use_fixed_quat: 是否使用固定四元数ORI_FINAL
            """
            log_robot.info(f"\n{'='*80}")
            log_robot.info(f"📌 开始第{place_index}次放置（原始位置：{target_pos_original}）")
            if use_fixed_quat:
                log_robot.info(f"🔒 第{place_index}次放置将使用固定四元数: {ORI_FINAL}")
            log_robot.info(f"{'='*80}")
            
            # ========== 1. 坐标系转换（保留原有Z轴偏移逻辑） ==========
            z_offset = 0.288
            if target_pos_original is None or len(target_pos_original) != 3:
                log_robot.error(f"❌ 第{place_index}次放置：原始位置无效，使用默认值")
                target_pos_converted = np.array([-14.8, -6.2, 53.1 - z_offset], dtype=np.float32)
            else:
                target_pos_original_np = np.array(target_pos_original, dtype=np.float32)
                target_pos_converted = target_pos_original_np.copy()
                target_pos_converted[2] -= z_offset
                log_robot.info(f"🌐 第{place_index}次放置：坐标系转换（Z-{z_offset}）")
                log_robot.info(f"   转换前：{target_pos_original_np}")
                log_robot.info(f"   转换后：{target_pos_converted}")
            
            try:
                # ========== 2. 核心：计算左手精确抓取位置（你的代码逻辑） ==========
                # 获取当前关节状态
                curr_q1 = env.robot_state.arm_joint_state().position
                l_pose1, r_pose1 = env.robot.arm_fk(curr_q1)
                
                # 获取物体实时位置（如果是第一次放置，用marker2位置；第二次用偏移后的位置）
                if place_index == 1:
                    pos_box1 = latest_marker2_position  # 第一次用marker2原始位置
                else:
                    pos_box1 = target_pos_converted     # 第二次用偏移后的目标位置
                
                # 计算左手目标位置（你的偏移逻辑）
                l_pose_new1 = [
                    pos_box1[0] + 0.04, 
                    pos_box1[1] - 0.025, 
                    l_pose1.position[2] + env.robot_state.robot_position()[2]    #问题在这
                ]
                log_robot.info(f"🤖 第{place_index}次放置：计算的左手目标位置 {l_pose_new1}")
                
                # ========== 3. IK求解（替换为你的compute_pose调用） ==========
                if use_fixed_quat:
                    # 第二次放置：使用固定四元数
                    quat_left = ORI_FINAL
                else:
                    # 第一次放置：使用当前姿态四元数
                    quat_left = l_pose1.orientation
                
                # 调用Utils.compute_pose求解IK
                pose1_left, _ = Utils.compute_pose(
                    robot=env.robot,
                    robot_state=env.robot_state,
                    mode="left",
                    pos_left=l_pose_new1,
                    quat_left=quat_left,
                )
                
                # ========== 4. 构造目标关节角度（你的代码逻辑） ==========
                # 右臂使用q_target2的角度（和你的代码保持一致）
                q_target2 = [20, 0, 0, -120, 90, 0, 0]
                pose1_right1 = [math.radians(x) for x in q_target2]
                q_target1 = pose1_left + pose1_right1
                q_target_deg1 = [math.degrees(x) for x in q_target1]
                
                # ========== 5. 生成插值轨迹并执行（你的代码逻辑） ==========
                # 插值步数（和你的num=30保持一致）
                num = 30
                if place_index == 1:
                    # 第一次放置：从after_step1_joints插值
                    q_list_target1 = Utils.interpolate_joint_trajectory(q_target_deg1, [math.degrees(x) for x in after_step1_joints], num=num)
                else:
                    # 第二次放置：从第一次放置后的角度插值
                    q_list_target1 = Utils.interpolate_joint_trajectory(q_target_deg1, q_target_deg1, num=num)
                
                # 执行轨迹（替换为你的traj_ctrl.execute_trajectory逻辑）
                log_robot.info(f"🔄 第{place_index}次放置：执行机械臂轨迹（{num}步）")
                for joint_angles_deg in q_list_target1:
                    if not check_control_signals():
                        break
                    # 角度转弧度
                    joint_angles_rad = [math.radians(x) for x in joint_angles_deg]
                    # 限制关节角度范围
                    joint_angles_rad = clamp_joint_angles(joint_angles_rad)
                    # 发布关节角度
                    env.robot.control_arm_joint_positions(joint_angles_rad)
                    time.sleep(0.02)
                
                time.sleep(0.5)
                
                # ========== 6. 夹爪操作（你的代码逻辑） ==========
                if place_index == 1:
                    # 第一次放置：闭合夹爪
                    log_robot.info(f"🔒 第{place_index}次放置：闭合左夹爪")
                    if env.which_arm == "both":
                        temp_action = np.copy(current_joint_state)
                        temp_action[7] = 1.0  # 闭合
                        env.step(temp_action)
                else:
                    # 第二次放置：松开夹爪
                    log_robot.info(f"🔓 第{place_index}次放置：松开左夹爪")
                    if env.which_arm == "both":
                        temp_action = np.copy(current_joint_state)
                        temp_action[7] = 0.0  # 张开
                        env.step(temp_action)
                
                # ========== 7. FK验证实际位置 ==========
                after_move_joints = env.robot_state.arm_joint_state().position[:14]
                left_joint_rad = after_move_joints[0:7]
                actual_pos_converted = solve_fk_for_joint_angles(left_joint_rad, arm_side="left")
                
                if actual_pos_converted is not None:
                    target_pos_np = np.array(target_pos_converted, dtype=np.float32)
                    pos_error_m = np.linalg.norm(actual_pos_converted - target_pos_np)
                    pos_error_mm = pos_error_m * 1000
                    
                    log_robot.info("="*80)
                    log_robot.info(f"📊 第{place_index}次放置：位置对比结果")
                    log_robot.info(f"🎯 目标位置：{target_pos_np.round(4)}")
                    log_robot.info(f"📍 实际位置：{actual_pos_converted.round(4)}")
                    log_robot.info(f"⚠️ 位置误差：{pos_error_mm:.2f} mm")
                    log_robot.info("="*80)
                
                # 保持位置2秒
                log_robot.info(f"⏳ 第{place_index}次放置：保持位置2秒...")
                hold_start = time.time()
                while (time.time() - hold_start) < 2.0 and not stop_flag.is_set():
                    env.robot.control_arm_joint_positions(after_move_joints)
                    time.sleep(0.01)
                
                return after_move_joints
                
            except Exception as e:
                log_robot.error(f"❌ 第{place_index}次放置执行失败: {str(e)}")
                log_robot.error(traceback.format_exc())
                # 失败时返回原关节角度
                return after_step1_joints
        
        # ========== 第一次放置：marker2原始位置（Z轴-0.788） ==========
        first_target_original = latest_marker2_position
        single_ik_place(env, first_target_original, 1, after_step1_joints, current_joint_state)
        
        # ========== 第二次放置：marker2 Y轴减0.05 + 固定四元数 ==========
        if latest_marker2_position is not None and len(latest_marker2_position) == 3:
            second_target_original = latest_marker2_position.copy()
            second_target_original[1] -= 0.05  # Y轴减0.05米（原始位置上修改）
        else:
            second_target_original = [-14.8, -6.2-0.05, 53.1]  # 降级默认值
        
        # 执行第二次放置，核心修改：use_fixed_quat=True 强制使用固定四元数
        after_second_move_joints = single_ik_place(
            env, 
            second_target_original, 
            2, 
            after_step1_joints, 
            current_joint_state,
            use_fixed_quat=True  # 第二次放置使用固定四元数
        )
        
        # ========== 最终松开夹爪 + 恢复模型控制 ==========
        log_robot.info("\n" + "="*80)
        log_robot.info("📌 两次放置完成，最终松开夹爪")
        log_robot.info("="*80)
        
        # 1. 构造夹爪张开指令（复用你的逻辑）
        current_full_joints = env.robot_state.arm_joint_state().position[:14]
        if env.which_arm == "both":
            action = np.copy(current_joint_state)
            action[7] = gripper_open_value
        else:
            action = np.copy(current_joint_state)
            action[-1] = gripper_open_value
        
        # 2. 最终松开夹爪（3秒）
        log_robot.info("🔓 最终松开左手夹爪，保持3秒...")
        open_start = time.time()
        while (time.time() - open_start) < 3.0 and not stop_flag.is_set():
            env.step(action)
            env.robot.control_arm_joint_positions(current_full_joints)
            time.sleep(0.01)
        
        log_robot.info("✅ 两次抓取放置完成，左手夹爪已完全松开！")
        log_robot.info(f"   第一次放置原始位置：{first_target_original}（Z轴-0.788后用于IK）")
        log_robot.info(f"   第二次放置原始位置：{second_target_original}（Z轴-0.788后用于IK）")
        log_robot.info(f"   第二次放置使用固定四元数：{ORI_FINAL}")
        
        # 3. 恢复模型控制（你的原有逻辑）
        if hasattr(env, 'resume_arm'):
            env.resume_arm()
            log_robot.info("✅ 已恢复模型对机械臂的控制")
        
    except Exception as e:
        log_robot.error(f"❌ 控制夹爪+关节调整失败: {str(e)}")
        log_robot.error(traceback.format_exc())
        # 异常时仍尝试恢复模型控制
        if hasattr(env, 'resume_arm'):
            env.resume_arm()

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
    if msg.data and not success_evt.is_set():  # 仅在未设置时触发一次
        success_evt.set()
        log_model.info("✅ 任务成功，设置success_evt")

# 全局变量存储物体位置
latest_object_position = None
latest_object_orientation = None
latest_marker1_position = None
latest_marker2_position = None

def box_grab_callback(msg):
    global latest_object_position, latest_object_orientation, last_z_pos, last_z_update_time
    try:
        log_robot.debug(f"[回调触发] box_grab_callback 被调用！")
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
                    # 修复：使用列表暂存，确保最终z_initial是Python原生浮点数
                    z_initial_list = [current_z] if z_initial is None else (z_initial.tolist() if isinstance(z_initial, np.ndarray) else [z_initial]) + [current_z]
                    z_valid_count += 1
                    if z_valid_count == 3:
                        z_initial = float(np.mean(z_initial_list))
                        log_robot.info(f" 物体初始Z轴位置：{z_initial:.4f}")
                    else:
                        z_initial = None  # 未凑够3个值时置空，避免使用不完整的列表
                else:
                    z_initial = None
            else:
                z_initial = None
            
            # 记录最大Z轴
            if latest_object_position is not None:
                current_z = latest_object_position[2]
                if np.isfinite(current_z):
                    z_max = max(z_max, float(current_z))  # 确保是浮点数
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
                        z_positions.append(float(z_pos))  # 确保是浮点数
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
            
            # ================ 核心修改：200步时接管控制执行夹爪保持闭合+关节5调整 ================
            if step == 200 and not done:
                # 打印"重新抓取"，保持与原有日志风格一致
                log_robot.info("重新抓取")
                
                # 1. 完全隔绝模型控制
                log_robot.info("🛑 暂停模型推理，完全接管机械臂控制")
                
                # 2. 获取当前关节状态（用于固定关节位置）
                current_joint_state = numpy_observation.get("observation.state", 
                                                           numpy_observation.get("state", 
                                                                               np.zeros(env.action_space.shape)))
                
                # ========== 打印200步初始关节角度 ==========
                log_robot.info("="*80)
                log_robot.info(f"📊 第200步 - 初始双臂关节角度信息")
                log_robot.info("="*80)
                
                # 提取双臂关节角度（前14个值：左7个+右7个）
                if len(current_joint_state) >= 14:
                    left_arm_joints_rad = current_joint_state[:7]
                    right_arm_joints_rad = current_joint_state[7:14]
                    
                    # 转换为角度（度）便于阅读
                    left_arm_joints_deg = rad2deg(left_arm_joints_rad)
                    right_arm_joints_deg = rad2deg(right_arm_joints_rad)
                    
                    # 打印左手关节角度
                    log_robot.info(f"🤖 左手关节角度（弧度）: {np.round(left_arm_joints_rad, 4)}")
                    log_robot.info(f"🤖 左手关节角度（角度）: {[f'{d:.1f}' for d in left_arm_joints_deg]}°")
                    log_robot.info(f"   关节1: {left_arm_joints_deg[0]:.1f}° | 关节2: {left_arm_joints_deg[1]:.1f}° | 关节3: {left_arm_joints_deg[2]:.1f}°")
                    log_robot.info(f"   关节4: {left_arm_joints_deg[3]:.1f}° | 关节5: {left_arm_joints_deg[4]:.1f}° | 关节6: {left_arm_joints_deg[5]:.1f}° | 关节7: {left_arm_joints_deg[6]:.1f}°")
                    
                    # 打印右手关节角度
                    log_robot.info(f"🤖 右手关节角度（弧度）: {np.round(right_arm_joints_rad, 4)}")
                    log_robot.info(f"🤖 右手关节角度（角度）: {[f'{d:.1f}' for d in right_arm_joints_deg]}°")
                    log_robot.info(f"   关节1: {right_arm_joints_deg[0]:.1f}° | 关节2: {right_arm_joints_deg[1]:.1f}° | 关节3: {right_arm_joints_deg[2]:.1f}°")
                    log_robot.info(f"   关节4: {right_arm_joints_deg[3]:.1f}° | 关节5: {right_arm_joints_deg[4]:.1f}° | 关节6: {right_arm_joints_deg[5]:.1f}° | 关节7: {right_arm_joints_deg[6]:.1f}°")
                else:
                    log_robot.warning(f"⚠️ 关节状态数据长度不足14个，实际长度: {len(current_joint_state)}")
                    log_robot.info(f"🤖 当前关节状态数据: {np.round(current_joint_state, 4)}")
                log_robot.info("="*80)
                
                # 3. 执行核心控制逻辑：夹爪保持闭合 + 关节调整 + 两次抓取放置
                control_left_gripper_open_then_close(env, current_joint_state)
                
                # 4. 恢复模型控制标识
                model_control_resumed = False
                
                # 5. 打印控制完成日志
                log_robot.info("✅ 第200步手动控制逻辑执行完成，准备恢复模型推理")
            
            # ========== 模型推理逻辑（原有逻辑保留） ==========
            with torch.no_grad():
                action = policy.select_action(observation)
            
            # 处理delta动作
            if use_delta:
                action = action.cpu().numpy().flatten()
            else:
                action = action.cpu().numpy().flatten()
            
            # 执行动作
            numpy_observation, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            done = terminated or truncated
            
            # 倒下检测逻辑（修复版本）
            if latest_object_position is not None and z_initial is not None:
                current_z = latest_object_position[2]
                if np.isfinite(current_z):
                    # 确保current_z是Python原生浮点数
                    current_z = float(current_z)
                    # 传送带阶段倒下检测（初始阶段Z轴下降过多）
                    if step < 100 and (z_initial - current_z) > z_diff_threshold:
                        log_robot.error(f" 传送带阶段物体倒下检测！初始Z:{z_initial:.4f}, 当前Z:{current_z:.4f}, 差值:{z_initial - current_z:.4f} > {z_diff_threshold}")
                        conveyor_belt_fall_reaction(env, output_directory, episode, frame_map)
                        episode_record["error"] = f"传送带阶段物体倒下（Z轴下降{z_initial - current_z:.4f}m）"
                        episode_record["success"] = False
                        episode_record["step_count"] = step
                        episode_record["z_initial"] = z_initial
                        episode_record["z_final"] = current_z
                        save_failure_record(failure_file_path, task, episode_record)
                        done = True
                    # 称重台阶段倒下检测（Z轴低于阈值）
                    elif step >= 100 and current_z < z_stage_threshold:
                        log_robot.error(f" 称重台阶段物体倒下检测！当前Z:{current_z:.4f} < {z_stage_threshold}")
                        weighing_platform_fall_reaction(env, output_directory, episode, frame_map, steps_records)
                        episode_record["error"] = f"称重台阶段物体倒下（Z轴{current_z:.4f}m低于阈值{z_stage_threshold}m）"
                        episode_record["success"] = False
                        episode_record["step_count"] = step
                        episode_record["z_initial"] = z_initial
                        episode_record["z_final"] = current_z
                        save_failure_record(failure_file_path, task, episode_record)
                        done = True
            
            # 记录步数信息
            steps_records.append({
                "step": step,
                "reward": reward,
                "timestamp": current_timestamp,
                "z_position": latest_object_position[2] if (latest_object_position and np.isfinite(latest_object_position[2])) else None
            })
            
            # 打印步数进度
            if step % 10 == 0:
                log_robot.info(f"🔄 Step {step}/{max_episode_steps} | Reward: {np.sum(rewards):.2f} | Z_max: {z_max:.4f}")
            
            step += 1
            
            # 检查任务成功
            if success_evt.is_set():
                log_robot.info("🏆 检测到任务成功信号！")
                done = True
            
            # 步数超限检测
            if step >= max_episode_steps:
                log_robot.warning(f"⏰ 达到最大步数 {max_episode_steps}，终止episode")
                done = True
        
        # ========== Episode结束处理 ==========
        # 1. 保存Z轴位置图像
        z_plot_path = output_directory / f"z_position_episode_{episode}.png"
        save_z_position_plot(z_plot_path, time_steps, z_positions)
        
        # 2. 保存视频
        for cam, frames in frame_map.items():
            if frames:
                video_path = output_directory / f"episode_{episode}_{cam.replace('/', '_')}.mp4"
                imageio.mimsave(str(video_path), frames, fps=10)
                log_robot.info(f"🎬 视频已保存至: {video_path}")
        
        # 3. 整理episode记录
        episode_record["step_count"] = step
        episode_record["total_reward"] = float(np.sum(rewards))
        episode_record["success"] = success_evt.is_set()
        episode_record["z_initial"] = float(z_initial) if z_initial is not None else None
        episode_record["z_max"] = float(z_max)
        episode_record["z_final"] = float(latest_object_position[2]) if (latest_object_position and np.isfinite(latest_object_position[2])) else None
        
        # 4. 保存评估结果
        data = {}
        if json_file_path.exists():
            try:
                with open(json_file_path, "r") as f:
                    data = json.load(f)
            except Exception as e:
                log_robot.warning(f"读取评估JSON文件失败: {e}")
                data = {"task": task, "episode_num": 0, "episodes": []}
        else:
            data = {"task": task, "episode_num": 0, "episodes": []}
        
        data["episodes"].append(episode_record)
        data["episode_num"] = len(data["episodes"])
        
        with open(json_file_path, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        # 5. 打印最终结果
        log_robot.info("="*80)
        log_robot.info(f"📊 Episode {episode} 完成总结")
        log_robot.info("="*80)
        log_robot.info(f"✅ 任务成功: {episode_record['success']}")
        log_robot.info(f"📝 总步数: {step}/{max_episode_steps}")
        log_robot.info(f"💰 总奖励: {episode_record['total_reward']:.2f}")
        log_robot.info(f"📏 Z轴初始值: {episode_record['z_initial']:.4f}")
        log_robot.info(f"📈 Z轴最大值: {episode_record['z_max']:.4f}")
        log_robot.info(f"📉 Z轴最终值: {episode_record['z_final']:.4f}")
        log_robot.info(f"📍 Marker1位置: {latest_marker1_position}")
        log_robot.info(f"📍 Marker2位置: {latest_marker2_position}")
        log_robot.info("="*80)
        
        # 6. 清理资源
        env.close()
        success_evt.clear()
        log_robot.info(f"✅ Episode {episode} 资源已清理完成")
        
    except Exception as e:
        log_robot.error(f"❌ Episode {episode} 执行出错: {str(e)}")
        log_robot.error(traceback.format_exc())
        # 异常处理
        episode_record = {
            "episode_index": episode,
            "error": str(e),
            "success": False,
            "step_count": step if 'step' in locals() else 0,
            "timestamp": datetime.datetime.now().isoformat()
        }
        save_failure_record(failure_file_path, task, episode_record)
        # 保存评估结果
        json_file_path = output_directory / "evaluation_autotest.json" if 'output_directory' in locals() else Path("evaluation_autotest.json")
        data = {}
        if json_file_path.exists():
            try:
                with open(json_file_path, "r") as f:
                    data = json.load(f)
            except Exception:
                data = {"task": task if 'task' in locals() else "unknown", "episode_num": 0, "episodes": []}
        else:
            data = {"task": task if 'task' in locals() else "unknown", "episode_num": 0, "episodes": []}
        data["episodes"].append(episode_record)
        data["episode_num"] = len(data["episodes"])
        with open(json_file_path, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        # 清理资源
        if 'env' in locals():
            env.close()
        raise

# ========== 程序入口 ==========
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Kuavo Evaluation Script")
    parser.add_argument("--config", type=str, required=True, help="Path to inference config file")
    parser.add_argument("--episode", type=int, default=0, help="Episode index")
    args = parser.parse_args()
    
    # 运行主程序（兼容直接运行和外部调用）
    kuavo_eval(args.config, args.episode)