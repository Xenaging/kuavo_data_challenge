
import argparse
import threading
import time
import math
from typing import List, Dict, Optional
import rosbag
import rospy
import traceback
from pathlib import Path





from std_srvs.srv import Trigger, TriggerRequest, TriggerResponse

from kuavo_deploy.utils.logging_utils import setup_logger
from kuavo_deploy.kuavo_env.KuavoBaseRosEnv import KuavoBaseRosEnv
from configs.deploy.config_inference import load_inference_config
from configs.deploy.config_kuavo_env import load_kuavo_env_config
import gymnasium as gym

import numpy as np
import signal
import sys,os
import subprocess


from std_msgs.msg import Bool

# 假设的日志配置（根据实际项目调整）
log_robot = rospy

# 控制变量
class ArmMoveController:
    def __init__(self):
        self.paused = False
        self.should_stop = False
        self.lock = threading.Lock()
        
    def pause(self):
        with self.lock:
            self.paused = True
            rospy.loginfo("🔄 机械臂运动已暂停")
    
    def resume(self):
        with self.lock:
            self.paused = False
            rospy.loginfo("▶️ 机械臂运动已恢复")
    
    def stop(self):
        with self.lock:
            self.should_stop = True
            rospy.loginfo("⏹️ 机械臂运动已停止")
    
    def is_paused(self):
        with self.lock:
            return self.paused
    
    def should_exit(self):
        with self.lock:
            return self.should_stop

# 全局控制器实例
arm_controller = ArmMoveController()

# 话题发布者（假设已初始化，根据实际项目调整）
pause_pub = rospy.Publisher('/kuavo/pause', Bool, queue_size=10)
stop_pub = rospy.Publisher('/kuavo/stop', Bool, queue_size=10)

"""信号处理器"""
def signal_handler(signum, frame):
    """信号处理器"""
    rospy.loginfo(f"🔔 收到信号: {signum}")
    if signum == signal.SIGUSR1:  # 暂停/恢复
        if arm_controller.is_paused():
            rospy.loginfo("🔔 当前状态：已暂停，执行恢复")
            arm_controller.resume()
            pause_pub.publish(Bool(data=False))
        else:
            rospy.loginfo("🔔 当前状态：运行中，执行暂停")
            arm_controller.pause()
            pause_pub.publish(Bool(data=True))
    elif signum == signal.SIGUSR2:  # 停止
        rospy.loginfo("⏹️ 执行停止")
        arm_controller.stop()
        stop_pub.publish(Bool(data=True))
    rospy.loginfo(f"🔔 信号处理完成，当前状态 - 暂停: {arm_controller.is_paused()}, 停止: {arm_controller.should_exit()}")

class ArmControl:
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.env = None  # 假设在实际运行中初始化
        
        # 先初始化节点
        rospy.init_node('kuavo_arm_control', anonymous=True)
        # 节点初始化后再设置信号处理器
        signal.signal(signal.SIGUSR1, signal_handler)
        signal.signal(signal.SIGUSR2, signal_handler)
        
        # 此时可以安全使用 rospy 日志
        rospy.loginfo("ArmControl 初始化完成")

    """读取bag包中指定话题的消息并转换为字典"""
    def _read_topic_messages(self, bag_path, topic_names: list = None) -> dict:
        """
        读取bag包中指定话题的消息并转换为字典
        :param bag_path: bag文件路径
        :param topic_names: 话题名称列表
        :return: 消息字典，key为话题名称，value为该话题的消息列表
        """
        messages_dict = {}
        try:
            bag = rosbag.Bag(bag_path)
            for topic, msg, t in bag.read_messages(topics=topic_names):
                if topic not in messages_dict:
                    messages_dict[topic] = []
                messages_dict[topic].append(msg)
            bag.close()
            return messages_dict
        except Exception as e:
            rospy.logerr(f"Failed to read messages from bag: {e}")
            return {}

    """获取当前关节角度(rad)"""
    def _get_current_joint_angles(self) -> List[float]:
        """获取当前关节角度(rad)"""
        # 实际项目中需替换为真实的关节角度获取逻辑
        return self.env.robot_state.arm_joint_state().position if self.env else [0.0]*14

    """关节角度插值计算"""
    def _arm_interpolate_joint(self, start: List[float], end: List[float], steps: int) -> List[List[float]]:
        """生成从start到end的插值关节角度"""
        interpolated = []
        for i in range(steps + 1):
            ratio = i / steps
            angles = [start[j] + ratio * (end[j] - start[j]) for j in range(len(start))]
            interpolated.append(angles)
        return interpolated

    """发布关节轨迹"""
    def _pub_arm_traj(self, joint_angles: List[float]):
        """发布关节角度到控制话题（根据实际项目的消息类型调整）"""
        # 假设使用JointState消息，实际需与kuavo的接收格式匹配
        from sensor_msgs.msg import JointState
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.position = joint_angles
        # 假设控制话题为/kuavo/arm_joint_commands
        arm_pub = rospy.Publisher('/kuavo/arm_joint_commands', JointState, queue_size=10)
        arm_pub.publish(msg)

    """检查控制信号"""
    def _check_control_signals(self) -> bool:
        """检查暂停/停止信号"""
        while arm_controller.is_paused():
            rospy.loginfo("机械臂控制器初始化成功")
            time.sleep(0.1)
            if arm_controller.should_exit():
                rospy.loginfo("🛑 机械臂运动被停止")
                return False
        
        if arm_controller.should_exit():
            rospy.loginfo("🛑 收到停止信号，退出机械臂运动")
            return False
            
        return True

    """移动到目标关节角度"""
    def _move_to_joint_angles(self, target_angles: List[float], steps: int = 100) -> None:
        """
        移动到目标关节角度
        Args:
            target_angles: 目标关节角度列表（弧度）
            steps: 插值步数
        """
        current_angles = self._get_current_joint_angles()
        rospy.loginfo(f"当前关节角度: {current_angles}")
        arm_inter = self._arm_interpolate_joint(
            current_angles, target_angles, steps=steps
        )
        
        for joint_angles in arm_inter:
            if not self._check_control_signals():
                rospy.loginfo("🛑 关节角度插值被停止")
                return
            rospy.loginfo(f"机械臂关节角度: {joint_angles}")
            self._pub_arm_traj(joint_angles)
            time.sleep(0.1)

    """新增：发布特定关节角度任务"""
    def set_joint_angles(self) -> None:
        """发布指定的目标关节角度（度转弧度）"""
        # 目标关节角度（度）
        target_degrees = [0, 0, 0, 0, -90, 0, 0, 80, -30, 0, -130, 45, 0, 0]
        # 转换为弧度
        target_radians = [math.radians(angle) for angle in target_degrees]
        rospy.loginfo(f"目标关节角度（度）: {target_degrees}")
        rospy.loginfo(f"目标关节角度（弧度）: {target_radians}")
        
        # 移动到目标角度（100步插值平滑移动）
        self._move_to_joint_angles(target_radians, steps=100)
        rospy.loginfo("已完成目标关节角度移动")

    """执行运行"""
    def run(self) -> None:
        """执行运行"""
        from kuavo_deploy.examples.eval.eval_kuavo import kuavo_eval
        kuavo_eval(config_path=self.config_path, env=self.env)

    # 其他任务方法（go, go_run, here_run, back_to_zero）保持不变
    def go(self) -> None:
        rospy.loginfo("执行go任务（示例）")
        # 实际逻辑根据项目补充

    def go_run(self) -> None:
        rospy.loginfo("执行go_run任务（示例）")
        # 实际逻辑根据项目补充

    def here_run(self) -> None:
        rospy.loginfo("执行here_run任务（示例）")
        # 实际逻辑根据项目补充

    def back_to_zero(self) -> None:
        rospy.loginfo("执行back_to_zero任务（示例）")
        # 实际逻辑根据项目补充

"""解析命令行参数"""
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Kuavo机器人控制示例程序",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python script.py --task go --config /path/to/custom_config.yaml"                   # 先插值到bag第一帧的位置，再回放bag包前往工作位置
  python script.py --task set_joint_angles --config /path/to/custom_config.yaml"    # 移动到指定关节角度
  python script.py --task run --config /path/to/custom_config.yaml"                  # 从当前位置直接运行模型
  python script.py --task go_run --config /path/to/custom_config.yaml"               # 到达工作位置直接运行模型
  python script.py --task here_run --config /path/to/custom_config.yaml"             # 插值至bag的最后一帧状态开始运行
  python script.py --task back_to_zero --config /path/to/custom_config.yaml"         # 中断模型推理后，倒放bag包回到0位

任务说明:
  go          - 先插值到bag第一帧的位置，再回放bag包前往工作位置
  run         - 从当前位置直接运行模型
  go_run      - 到达工作位置直接运行模型
  here_run    - 插值至bag的最后一帧状态开始运行
  back_to_zero - 中断模型推理后，倒放bag包回到0位
  set_joint_angles - 移动到指定的关节角度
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
    args = parse_args()
    config_path = Path(args.config)
    
    if args.verbose:
        log_robot.set_level(rospy.DEBUG)
    
    try:
        arm_control = ArmControl(config_path)
        rospy.loginfo("机械臂控制器初始化成功")
    except Exception as e:
        log_robot.error(f"机械臂控制器初始化失败: {e}")
        return
    
    if args.dry_run:
        rospy.loginfo("=== 干运行模式 ===")
        rospy.loginfo(f"将要执行任务: {args.task}")
        return
    
    # 任务映射
    task_map = {
        "go": arm_control.go,
        "run": arm_control.run,
        "go_run": arm_control.go_run,
        "here_run": arm_control.here_run,
        "back_to_zero": arm_control.back_to_zero,
        "set_joint_angles": arm_control.set_joint_angles  # 新增任务映射
    }
    
    try:
        rospy.loginfo(f"开始执行任务: {args.task}")
        task_map[args.task]()
        rospy.loginfo(f"任务 {args.task} 执行完成")
    except KeyboardInterrupt:
        rospy.loginfo("用户中断操作")
    except Exception as e:
        traceback.print_exc()
        log_robot.error(f"任务执行错误: {e}")

if __name__ == "__main__":
    main()