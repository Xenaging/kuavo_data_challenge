"""
机器人控制示例程序
提供机械臂运动控制、轨迹回放等功能

使用示例:
  python scripts.py --task go --config /path/to/custom_config.yaml"                   # 先插值到bag第一帧的位置，再回放bag包前往工作位置
  python scripts.py --task run --config /path/to/custom_config.yaml"                  # 从当前位置直接运行模型
  python scripts.py --task go_run --config /path/to/custom_config.yaml"               # 到达工作位置直接运行模型
  python scripts.py --task here_run --config /path/to/custom_config.yaml"             # 插值至bag的最后一帧状态开始运行
  python scripts.py --task back_to_zero --config /path/to/custom_config.yaml"         # 中断模型推理后，倒放bag包回到0位
  python scripts.py --task set_joint_angles --config /path/to/custom_config.yaml"     # 发布指定的关节角度
"""

import rospy
import rosbag
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Optional

from std_srvs.srv import Trigger, TriggerRequest, TriggerResponse

from kuavo_deploy.utils.logging_utils import setup_logger
from kuavo_deploy.kuavo_env.KuavoBaseRosEnv import KuavoBaseRosEnv
from configs.deploy.config_inference import load_inference_config
from configs.deploy.config_kuavo_env import load_kuavo_env_config
import gymnasium as gym

import numpy as np
import signal
import sys,os
import threading
import subprocess
import traceback

from std_msgs.msg import Bool

# 配置日志
log_model = setup_logger("model", "DEBUG")  # 网络日志
log_robot = setup_logger("robot", "DEBUG")  # 机器人日志

# 控制变量
class ArmMoveController:
    def __init__(self):
        self.paused = False
        self.should_stop = False
        self.lock = threading.Lock()
        
    def pause(self):
        with self.lock:
            self.paused = True
            log_robot.info("🔄 机械臂运动已暂停")
    
    def resume(self):
        with self.lock:
            self.paused = False
            log_robot.info("▶️ 机械臂运动已恢复")
    
    def stop(self):
        with self.lock:
            self.should_stop = True
            log_robot.info("⏹️ 机械臂运动已停止")
    
    def is_paused(self):
        with self.lock:
            return self.paused
    
    def should_exit(self):
        with self.lock:
            return self.should_stop

# 控制器实例
arm_controller = ArmMoveController()

# Ros发布暂停/停止信号
pause_pub = rospy.Publisher('/kuavo/pause_state', Bool, queue_size=1)
stop_pub = rospy.Publisher('/kuavo/stop_state', Bool, queue_size=1)

def signal_handler(signum, frame):
    """信号处理器"""
    log_robot.info(f"🔔 收到信号: {signum}")
    if signum == signal.SIGUSR1:  # 暂停/恢复
        if arm_controller.is_paused():
            log_robot.info("🔔 当前状态：已暂停，执行恢复")
            arm_controller.resume()
            pause_pub.publish(False)
        else:
            log_robot.info("🔔 当前状态：运行中，执行暂停")
            arm_controller.pause()
            pause_pub.publish(True)
    elif signum == signal.SIGUSR2:  # 停止
        log_robot.info("⏹️ 执行停止")
        arm_controller.stop()
        stop_pub.publish(True)
    log_robot.info(f"🔔 信号处理完成，当前状态 - 暂停: {arm_controller.is_paused()}, 停止: {arm_controller.should_exit()}")

def setup_signal_handlers():
    """设置信号处理器"""
    signal.signal(signal.SIGUSR1, signal_handler)  # 暂停/恢复
    signal.signal(signal.SIGUSR2, signal_handler)  # 停止
    log_robot.info("📡 信号处理器已设置:")
    log_robot.info("  SIGUSR1 (kill -USR1): 暂停/恢复机械臂运动")
    log_robot.info("  SIGUSR2 (kill -USR2): 停止机械臂运动")

# 机械臂关节限制常量
JOINT_LIMIT_RAD = np.pi  # ±π 弧度
SAFE_JOINT_LIMIT_RAD = JOINT_LIMIT_RAD * 0.95  # 留5%余量
NUM_JOINTS = 14  # Kuavo机械臂关节数量

def deg2rad(degrees: List[float]) -> List[float]:
    """角度转弧度"""
    return [np.deg2rad(d) for d in degrees]

def clamp_joint_angles(angles: List[float], limit: float = SAFE_JOINT_LIMIT_RAD) -> List[float]:
    """限制关节角度在安全范围内"""
    clamped = []
    for i, angle in enumerate(angles):
        clamped_angle = np.clip(angle, -limit, limit)
        if abs(angle) > limit:
            log_robot.warning(f"⚠️ 关节{i}角度超限: {np.rad2deg(angle):.1f}°，已限制为{np.rad2deg(clamped_angle):.1f}°")
        clamped.append(clamped_angle)
    return clamped

class ArmMove:
    """机械臂运动控制类"""
    
    def __init__(self, config_path: Path):
        """
        初始化机械臂控制
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path

        # 设置信号处理器
        self.shutdown_requested = False
        setup_signal_handlers()
        
        # 输出当前进程ID，方便外部控制
        pid = os.getpid()
        log_robot.info(f"🆔 当前进程ID: {pid}")
        log_robot.info(f"💡 使用以下命令控制机械臂运动:")
        log_robot.info(f"   暂停/恢复: kill -USR1 {pid}")
        log_robot.info(f"   停止运动: kill -USR2 {pid}")

        self.inference_config = load_inference_config(config_path)
        
        # 修复：检查bag路径配置
        self.bag_path = getattr(self.inference_config, 'go_bag_path', None)
        if self.bag_path is None or self.bag_path == '/your_bag_path':
            log_robot.warning("⚠️ Bag文件路径未配置，将跳过bag相关操作")
            self.msg_dict_of_list = {}
        else:
            self.msg_dict_of_list = self._read_topic_messages(
                bag_path = self.bag_path,
                topic_names = ["/control_robot_hand_position","/leju_claw_command","/kuavo_arm_traj"]
            )

        rospy.init_node('kuavo_deploy', anonymous=True)
        self.env = gym.make(
            self.inference_config.env_name,
            max_episode_steps=self.inference_config.max_episode_steps,
            config_path=config_path,
        )
        
        # 获取初始关节角度，用于安全校验
        self.initial_joint_angles = self._get_current_joint_angles()
        # 修复：正确的格式化输出
        initial_degrees = [f"{np.rad2deg(angle):.1f}" for angle in self.initial_joint_angles]
        log_robot.info(f"🔧 初始关节角度: {initial_degrees}°")

    def set_joint_angles(self) -> None:
        """发布指定的机械臂关节角度"""
        # 目标关节角度 (14个关节，单位：度，会自动转换为弧度)
        # 注意：设置安全的角度值，避免超限
        # target_angles_deg = [
        #     20.0, 60.0, 0.0, 30.0, 0.0, 0.0, 0.0,
        #     20.0, -60.0, 0.0, 30.0, 0.0, 0.0, 0.0
        # ] #第一步抬手不要打到台面

        # target_angles_deg = [
        #     20.0, 90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 
        #     20.0, -90.0, 0.0, 0.0, 0.0, 0.0, 0.0
        # ] 

        target_angles_deg = [
            70.0, 70.0, 50.0, -120.0, 0.0, 0.0, 0.0,
            70.0, -70.0, -50.0, -120.0, 0.0, 0.0, 0.0
        ]    #招财猫 肩屈曲/伸展 30 手肘收肱二头（核心：只能屈曲，角度为负，范围0° ~ -140°） 前臂旋前/旋后  腕屈曲/伸展 腕内收/外展 准备1

        # target_angles_deg = [
        #     70.0, 70.0, 50.0, -120.0, 0.0, 0.0, 0.0,
        #     20, 0, 0, -120, 90, 0, 0
        # ] 

        target_angles_deg = [
            0, 0, 0, -120, -90, 0, 0,
            20, 0, 0, -120, 90, 0, 0
        ]    #这是最合适的夹抓朝向

        target_angles_deg =  [-29.92565302, 30.69428649, -10.03180973, -81.83157596,  31.31350932, 4.69576824,  17.74359615, -5.36738568,  15.44606748, -10.80721542, -84.75866519,  16.36172109,
   9.10213931,  -2.14955394]
        # target_angles_deg = [
        #     -79.87, -10.21, -26.45, 0.0, -24.24, -75.0, 39.79,
        #     -45.01, 19.97, -55.29, 0.0, -53.42, -40.0, -27.13
        # ]    #招财猫 肩屈曲/伸展 30 手肘收肱二头（核心：只能屈曲，角度为负，范围0° ~ -140°） 前臂旋前/旋后  腕屈曲/伸展 腕内收/外展 双臂架起来


        # target_angles_deg = [
        #     -58.74, -14.38, 73.34, -79.37, -56.61, -59.55, 2.16,
        #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # ]    #招财猫 肩屈曲/伸展 30 手肘收肱二头（核心：只能屈曲，角度为负，范围0° ~ -140°） 前臂旋前/旋后  腕屈曲/伸展 腕内收/外展


        # # target_angles_deg = [
        # #     89.9, 120.0, -12.3, -71.6, -66.8, -75, -40,
        # #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # # ]    #招财猫 肩屈曲/伸展 30 手肘收肱二头（核心：只能屈曲，角度为负，范围0° ~ -140°） 前臂旋前/旋后  腕屈曲/伸展 腕内收/外展
   

        # target_angles_deg = [
        #     -42.7089,  18.1769, -28.075,  -12.7412,  29.844,  -11.573,  -37.8964,
        #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # ]    #招财猫 肩屈曲/伸展 30 手肘收肱二头（核心：只能屈曲，角度为负，范围0° ~ -140°） 前臂旋前/旋后  腕屈曲/伸展 腕内收/外展   z太低了


        # # target_angles_deg = [
        # #     -39.2237,  -3.6102,  40.3478, -80.031,  -14.2303, -38.7387,  20.5224,
        # #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # # ]    #招财猫 肩屈曲/伸展 30 手肘收肱二头（核心：只能屈曲，角度为负，范围0° ~ -140°） 前臂旋前/旋后  腕屈曲/伸展 腕内收/外展   45度


        # target_angles_deg = [
        #     -62.77, 42.91, -36.55, -42.17, -19.61, -51.11, -38.26,
        #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # ]    #招财猫 肩屈曲/伸展 30 手肘收肱二头（核心：只能屈曲，角度为负，范围0° ~ -140°） 前臂旋前/旋后  腕屈曲/伸展 腕内收/外展   翻
        

        # target_angles_deg = [
        #     -53.28, -19.33, 35.66, -72.83, -3.75, 40.00, 18.09,
        #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # ]    #招财猫 肩屈曲/伸展 30 手肘收肱二头（核心：只能屈曲，角度为负，范围0° ~ -140°） 前臂旋前/旋后  腕屈曲/伸展 腕内收/外展   负翻

        # target_angles_deg = [
        #     -40.36, -5.80, 38.63, -82.93, 59.94, 21.60, 40.00,
        #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # ]   #这个也可以 有点相信他是真的解不出来
        
        # target_angles_deg = [
        #     -35.81, 4.00, 28.44, -56.68, 55.99, -35.92, 8.68,
        #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # ]   #这个也可以 
        

        # target_angles_deg = [
        #     -30.00,  30.00,  -30.00, -100.00,  -90.00,  -90.00,  -45.00,
        #     50.0, -60.0, -50.0, -120.0, 0.0, 0.0, 0.0
        # ]   # 这个夹抓是朝桌面的

        # target_angles_deg  = [
        #     -153.6, 36.1, -90.0, -59.8, -58.6, -5.54, -40.0,
        #     20.0, 0.0, 0.0, -30.0, 0.0, 0.0, 0.0] 

        # target_angles_deg  = [
        #     -153.6, 36.1, -90.0, -59.8, -58.6, -5.54, -40.0,
        #     20.0, 0.0, 0.0, -30.0, 0.0, 0.0, 0.0] 
        # 转换为弧度并限制范围
        target_angles_rad = deg2rad(target_angles_deg)
        target_angles_rad = clamp_joint_angles(target_angles_rad)
        
        # 修复：正确的格式化输出
        log_robot.info(f"开始移动到目标关节角度:")
        for i, (deg, rad) in enumerate(zip(target_angles_deg, target_angles_rad)):
            log_robot.info(f"  关节{i}: {deg:.1f}° ({rad:.3f} rad)")
        
        # 使用现有插值方法平滑移动到目标角度，步数设为200使运动更平稳
        self._move_to_joint_angles(target_angles_rad, steps=200)
        log_robot.info("已到达目标关节角度")

    def _check_control_signals(self):
        """检查控制信号"""
        # 检查暂停状态
        while arm_controller.is_paused():
            log_robot.info("🔄 机械臂运动已暂停")
            time.sleep(0.1)
            if arm_controller.should_exit():
                log_robot.info("🛑 机械臂运动被停止")
                return False
        
        # 检查是否需要停止
        if arm_controller.should_exit():
            log_robot.info("🛑 收到停止信号，退出机械臂运动")
            return False
            
        return True  # 正常继续
    
    def _read_topic_messages(self, bag_path, topic_names: list = None) -> dict:
        """
        读取bag包中指定话题的消息并转换为字典
        :param bag_path: bag文件路径
        :param topic_names: 话题名称列表
        :return: 消息字典，key为话题名称，value为该话题的消息列表
        """
        messages_dict = {}
        try:
            if not os.path.exists(bag_path):
                log_robot.error(f"Bag文件不存在: {bag_path}")
                return messages_dict
                
            bag = rosbag.Bag(bag_path)
            for topic, msg, t in bag.read_messages(topics=topic_names):
                if topic not in messages_dict:
                    messages_dict[topic] = []
                messages_dict[topic].append(msg)
            bag.close()
            log_robot.info(f"成功读取Bag文件: {bag_path}，话题数量: {len(messages_dict)}")
            return messages_dict
        except Exception as e:
            log_robot.error(f"读取Bag文件失败: {e}")
            return {}

    def _pub_arm_traj(self, msg) -> None:
        """发布机械臂轨迹"""
        # 如果msg是list，则直接使用
        if isinstance(msg, list):
            position = msg
        else:
            # 从消息中读取并转换为弧度
            position = np.array(msg.position) / 180 * np.pi
        
        # 安全校验：限制关节角度范围
        position = clamp_joint_angles(position)
        
        # 根据控制的手臂选择目标位置
        if self.env.which_arm == "both":
            target_positions = position
        elif self.env.which_arm == "left":
            target_positions = np.concatenate([position[:7], self.env.arm_init[7:]], axis=0)
        elif self.env.which_arm == "right":
            target_positions = np.concatenate([self.env.arm_init[:7], position[7:]], axis=0)
        else:
            raise ValueError(f"无效的手臂选择: {self.env.which_arm}，必须是 'left', 'right', 或 'both'")
        
        # 再次校验目标位置
        target_positions = clamp_joint_angles(target_positions)
        
        try:
            self.env.robot.control_arm_joint_positions(target_positions)
        except ValueError as e:
            # 修复：正确的格式化输出
            error_angles = [f"{np.rad2deg(angle):.1f}" for angle in target_positions]
            log_robot.error(f"发布关节角度失败: {e}")
            log_robot.error(f"失败的关节角度: {error_angles}°")
            raise
    
    def _pub_leju_claw(self, msg) -> None:
        """发布夹爪"""
        if self.env.which_arm == "both":
            target_positions = msg.data.position
        elif self.env.which_arm == "left":
            target_positions = np.concatenate([msg.data.position[:self.env.leju_claw_dof_needed], [0]], axis=0)
        elif self.env.which_arm == "right":
            target_positions = np.concatenate([[0], msg.data.position[self.env.leju_claw_dof_needed:]], axis=0)
        else:
            raise ValueError(f"无效的手臂选择: {self.env.which_arm}，必须是 'left', 'right', 或 'both'")
        self.env.lejuclaw.control(target_positions)
    
    def _pub_qiangnao(self, msg) -> None:
        """发布灵巧手"""
        left_hand_position = np.frombuffer(msg.left_hand_position, dtype=np.uint8)
        right_hand_position = np.frombuffer(msg.right_hand_position, dtype=np.uint8)
        if self.env.which_arm == "both":
            target_positions = np.concatenate([left_hand_position, right_hand_position], axis=0)
        elif self.env.which_arm == "left":
            target_positions = np.concatenate([left_hand_position, [0,0,0,0,0,0]], axis=0)
        elif self.env.which_arm == "right":
            target_positions = np.concatenate([[0,0,0,0,0,0], right_hand_position], axis=0)
        else:
            raise ValueError(f"无效的手臂选择: {self.env.which_arm}，必须是 'left', 'right', 或 'both'")
        self.env.qiangnao.control(target_positions)

    def _pub_rq2f85(self, msg) -> None:
        self.env.pub_eef_joint.publish(msg)

    def play_bag(self, go_bag, reverse=False):
        """
        将机械臂移动到工作姿态。均匀发布机械臂、手部位置和夹爪命令。
        
        Args:
            reverse (bool): 如果为True，则倒序播放命令序列
        """
        if not os.path.exists(go_bag):
            log_robot.error(f"Bag文件不存在: {go_bag}")
            return

        if self.env.eef_type == 'leju_claw':
            topics = ["/kuavo_arm_traj", "/leju_claw_command"]
        elif self.env.eef_type == 'qiangnao':
            topics = ["/kuavo_arm_traj", "/control_robot_hand_position"]
        elif self.env.eef_type == 'rq2f85':
            topics = ["/kuavo_arm_traj", "/gripper_command"]
        else:
            raise ValueError(f"无效的末端执行器类型: {self.env.eef_type}，必须是 'leju_claw'、'qiangnao' 或 'rq2f85'")
        
        msg_dict_of_list = self._read_topic_messages(
            bag_path = go_bag, 
            topic_names = topics
        )
        if reverse:
            msg_dict_of_list = {topic: msg_dict_of_list[topic][::-1] for topic in msg_dict_of_list}
        log_robot.info(f"将回放 {go_bag} 中的 {[topic for topic in msg_dict_of_list.keys()]} 主题的消息")
        
        # 初始化消息字典，检查键值是否存在并获取消息列表
        msg_lists = {}
        for topic in msg_dict_of_list:
            msg_lists[topic] = {
                "msgs": msg_dict_of_list[topic],
                "total": len(msg_dict_of_list[topic]),
                "index": 0,
            }
                
        if not msg_lists:
            log_robot.warning("没有找到任何有效的消息数据可以播放")
            return
        
        # 计算总步数为最长的消息列表的长度
        max_steps = max(info["total"] for info in msg_lists.values())
        log_robot.info(f"开始均匀播放 {max_steps} 步消息数据")
        
        # 均匀发布剩余数据
        rate = rospy.Rate(100)  # 100Hz，可根据需要调整
        for step in range(1, max_steps):
            # 检查控制信号
            if not self._check_control_signals():
                log_robot.info("🛑 轨迹播放被停止")
                return

            for topic, info in msg_lists.items():
                # 计算当前应该发布的索引
                # 使用浮点数计算保证均匀分布，然后取整
                target_index = min(int(step * info["total"] / max_steps), info["total"] - 1)
                
                # 只有当索引变化时才发布新消息
                if target_index > info["index"]:
                    if topic == "/kuavo_arm_traj":
                        self._pub_arm_traj(info["msgs"][target_index])
                    elif topic == "/leju_claw_command":
                        self._pub_leju_claw(info["msgs"][target_index])
                    elif topic == "/control_robot_hand_position":
                        self._pub_qiangnao(info["msgs"][target_index])
                    elif topic == "/gripper_command":
                        self._pub_rq2f85(info["msgs"][target_index])
                    info["index"] = target_index  # 更新索引
                log_robot.debug(f"发布 {topic} 消息 {target_index+1}/{info['total']}")
            # 控制发布频率
            rate.sleep()
        
        # 确保最后一帧数据被发布
        for topic, info in msg_lists.items():
            if info["index"] < info["total"] - 1:
                target_index = info["total"] - 1
                if topic == "/kuavo_arm_traj":
                    self._pub_arm_traj(info["msgs"][target_index])
                elif topic == "/leju_claw_command":
                    self._pub_leju_claw(info["msgs"][target_index])
                elif topic == "/control_robot_hand_position":
                    self._pub_qiangnao(info["msgs"][target_index])
                elif topic == "/gripper_command":
                    self._pub_rq2f85(info["msgs"][target_index])
                log_robot.info(f"发布 {topic} 最终消息")
        
        log_robot.info("消息序列播放完成")

    def _get_current_joint_angles(self) -> List[float]:
        """获取当前关节角度(rad)"""
        try:
            current_angles = self.env.robot_state.arm_joint_state().position
            # 确保返回14个关节角度
            if len(current_angles) != NUM_JOINTS:
                log_robot.warning(f"当前关节角度数量异常: {len(current_angles)}，期望{NUM_JOINTS}个")
                # 补全或截断到14个
                if len(current_angles) < NUM_JOINTS:
                    current_angles = list(current_angles) + [0.0] * (NUM_JOINTS - len(current_angles))
                else:
                    current_angles = current_angles[:NUM_JOINTS]
            return current_angles
        except Exception as e:
            log_robot.error(f"获取当前关节角度失败: {e}")
            return [0.0] * NUM_JOINTS

    def _arm_interpolate_joint(self, q0: List[float], q1: List[float], steps: int = 100) -> List[List[float]]:
        """
        生成从 q0 到 q1 的平滑插值轨迹。
        
        Args:
            q0: 初始关节位置列表
            q1: 目标关节位置列表
            steps: 插值步数
            
        Returns:
            包含插值位置的列表，每个元素是一个长度为NUM_JOINTS的列表
            
        Raises:
            ValueError: 如果输入关节位置数量不正确
        """
        if len(q0) != NUM_JOINTS or len(q1) != NUM_JOINTS:
            raise ValueError(f"期望{NUM_JOINTS}个关节角度，实际q0:{len(q0)}个，q1:{len(q1)}个")
        
        # 生成插值轨迹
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

    def _move_to_joint_angles(self, target_angles: List[float], steps: int = 100) -> None:
        """
        移动到目标关节角度
        
        Args:
            target_angles: 目标关节角度列表（弧度）
            steps: 插值步数
        """
        # 校验目标角度
        if len(target_angles) != NUM_JOINTS:
            raise ValueError(f"目标关节角度数量错误: {len(target_angles)}，期望{NUM_JOINTS}个")
        
        current_angles = self._get_current_joint_angles()
        # 修复：正确的格式化输出
        current_degrees = [f"{np.rad2deg(angle):.1f}" for angle in current_angles]
        log_robot.info(f"当前关节角度: {current_degrees}°")
        
        # 生成插值轨迹
        arm_inter = self._arm_interpolate_joint(
            current_angles, target_angles, steps=steps
        )
        
        # 执行插值运动
        for idx, joint_angles in enumerate(arm_inter):
            if not self._check_control_signals():
                log_robot.info("🛑 关节角度插值被停止")
                return
            
            # 日志输出（每10步输出一次，减少日志量）
            if idx % 10 == 0:
                # 修复：正确的格式化输出
                angle_degrees = [f"{np.rad2deg(angle):.1f}" for angle in joint_angles]
                log_robot.info(f"机械臂运动进度 {idx}/{steps}，当前关节角度: {angle_degrees}°")
            
            self._pub_arm_traj(joint_angles)
            time.sleep(0.01)  # 降低运动速度，从0.1秒改为0.01秒

    def go(self) -> None:
        """先插值到bag第一帧的位置，再回放bag包前往工作位置"""
        if not self.msg_dict_of_list or "/kuavo_arm_traj" not in self.msg_dict_of_list:
            log_robot.error("没有有效的bag轨迹数据，无法执行go操作")
            return
            
        time.sleep(1)
        # 移动到轨迹起始位置
        start_angles = [float(j) for j in self.msg_dict_of_list["/kuavo_arm_traj"][0].position]
        start_angles = np.array(start_angles) / 180 * np.pi
        start_angles = clamp_joint_angles(start_angles)
        self._move_to_joint_angles(start_angles)
        # 播放轨迹
        self.play_bag(go_bag=self.bag_path)

    def here_run(self) -> None:
        """直接插值到bag最后一帧位置运行"""
        if not self.msg_dict_of_list or "/kuavo_arm_traj" not in self.msg_dict_of_list:
            log_robot.error("没有有效的bag轨迹数据，无法执行here_run操作")
            return
            
        time.sleep(1)
        # 移动到轨迹结束位置
        end_angles = [float(j) for j in self.msg_dict_of_list["/kuavo_arm_traj"][-1].position]
        end_angles = np.array(end_angles) / 180 * np.pi
        end_angles = clamp_joint_angles(end_angles)
        self._move_to_joint_angles(end_angles)
        # 执行评估
        self.run()

    def back_to_zero(self) -> None:
        """回到零位"""
        if not self.msg_dict_of_list or "/kuavo_arm_traj" not in self.msg_dict_of_list:
            log_robot.error("没有有效的bag轨迹数据，无法执行back_to_zero操作")
            return
            
        time.sleep(1)
        # 移动到轨迹结束位置
        end_angles = [float(j) for j in self.msg_dict_of_list["/kuavo_arm_traj"][-1].position]
        end_angles = np.array(end_angles) / 180 * np.pi
        end_angles = clamp_joint_angles(end_angles)
        self._move_to_joint_angles(end_angles)
        # 反向播放轨迹
        self.play_bag(go_bag=self.bag_path, reverse=True)
        # 移动到零位
        zero_angles = [0.0] * NUM_JOINTS
        self._move_to_joint_angles(zero_angles)

    def go_run(self) -> None:
        """执行前往并运行"""
        self.go()
        self.run()

    def run(self) -> None:
        """执行运行"""
        from kuavo_deploy.examples.eval.eval_kuavo import kuavo_eval
        kuavo_eval(config_path=self.config_path, env=self.env)
    
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Kuavo机器人控制示例程序",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python scripts.py --task go --config /path/to/custom_config.yaml"                   # 先插值到bag第一帧的位置，再回放bag包前往工作位置
  python scripts.py --task run --config /path/to/custom_config.yaml"                  # 从当前位置直接运行模型
  python scripts.py --task go_run --config /path/to/custom_config.yaml"               # 到达工作位置直接运行模型
  python scripts.py --task here_run --config /path/to/custom_config.yaml"             # 插值至bag的最后一帧状态开始运行
  python scripts.py --task back_to_zero --config /path/to/custom_config.yaml"         # 中断模型推理后，倒放bag包回到0位
  python scripts.py --task set_joint_angles --config /path/to/custom_config.yaml"     # 发布指定的关节角度

任务说明:
  go          - 先插值到bag第一帧的位置，再回放bag包前往工作位置
  run         - 从当前位置直接运行模型
  go_run      - 到达工作位置直接运行模型
  here_run    - 插值至bag的最后一帧状态开始运行
  back_to_zero - 中断模型推理后，倒放bag包回到0位
  set_joint_angles - 发布指定的机械臂关节角度
        """
    )
    
    # 必需参数
    parser.add_argument(
        "--task", 
        type=str, 
        required=True,
        choices=["go", "run", "go_run", "here_run", "back_to_zero", "set_joint_angles"],
        help="要执行的任务类型"
    )
    
    # 可选参数
    parser.add_argument(
        "--config", 
        type=str,
        required=True,
        help="配置文件路径(必须指定)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="启用详细输出"
    )
    
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="干运行模式，只显示将要执行的操作但不实际执行"
    )
    
    return parser.parse_args()

def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 设置日志级别
    if args.verbose:
        log_model.setLevel("DEBUG")
        log_robot.setLevel("DEBUG")
    
    # 确定配置文件路径
    config_path = Path(args.config)
    
    log_robot.info(f"使用配置文件: {config_path}")
    log_robot.info(f"执行任务: {args.task}")
    
    # 初始化机械臂
    try:
        arm = ArmMove(config_path)
        log_robot.info("机械臂初始化成功")
    except Exception as e:
        log_robot.error(f"机械臂初始化失败: {e}")
        traceback.print_exc()
        return
    
    # 干运行模式
    if args.dry_run:
        log_robot.info("=== 干运行模式 ===")
        log_robot.info(f"将要执行的任务: {args.task}")
        log_robot.info("干运行模式结束，未实际执行任何操作")
        return
    
    # 任务映射
    task_map = {
        "go": arm.go,                    # 到达工作位置
        "run": arm.run,                  # 从当前位置直接运行模型
        "go_run": arm.go_run,           # 到达工作位置直接运行模型
        "here_run": arm.here_run,       # 从go_bag的最后一帧状态开始运行
        "back_to_zero": arm.back_to_zero, # 中断模型推理后，倒放bag包回到0位
        "set_joint_angles": arm.set_joint_angles  # 发布指定的关节角度
    }
    
    # 执行任务
    try:
        log_robot.info(f"开始执行任务: {args.task}")
        task_map[args.task]()
        log_robot.info(f"任务 {args.task} 执行完成")
    except KeyboardInterrupt:
        log_robot.info("用户中断操作")
    except Exception as e:
        traceback.print_exc()
        log_robot.error(f"执行任务 {args.task} 时发生错误: {e}")

if __name__ == "__main__":
    main()