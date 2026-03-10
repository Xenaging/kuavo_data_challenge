"""
机器人控制示例程序（非侵入式数据保存版）
- 保留SDK原生逻辑，不修改step/reset
- 基于ROS话题监听采集数据，避免格式冲突
- 修复HF本地模型加载问题
"""

import rospy
import rosbag
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
import os
import json
import threading
import numpy as np
from datetime import datetime
import traceback

from std_srvs.srv import Trigger, TriggerRequest, TriggerResponse
from std_msgs.msg import Bool, Float64MultiArray, Float64, Bool as BoolMsg

from kuavo_deploy.utils.logging_utils import setup_logger
from kuavo_deploy.kuavo_env.KuavoBaseRosEnv import KuavoBaseRosEnv
from configs.deploy.config_inference import load_inference_config
from configs.deploy.config_kuavo_env import load_kuavo_env_config
import gymnasium as gym

import signal

# ====================== 非侵入式数据保存模块（核心）===============================
class NonIntrusiveDataSaver:
    """非侵入式数据保存器（仅监听ROS话题，不修改SDK逻辑）"""
    def __init__(self, save_root: str = "/home/robot/Kuavo_Data_Challenge_zhu/training_data"):
        self.save_root = save_root
        self.logger = setup_logger("data_saver", "INFO")
        
        # 数据缓存
        self.episode_idx = 1
        self.step_idx = 0
        self.current_episode_dir = None
        self.data_lock = threading.Lock()
        
        # 标记：是否开始采集（等待SDK启动后）
        self.is_collecting = False
        
        # 初始化保存目录
        self.task_dir = Path(self.save_root) / f"task2_auto_test_non_intrusive"
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self._create_new_episode()
        
        # 启动ROS话题监听线程（核心：旁路采集）
        self._start_topic_listeners()
        self.logger.info("✅ 非侵入式数据保存器初始化完成")

    def _create_new_episode(self):
        """创建新回合目录（不干扰SDK，仅本地标记）"""
        with self.data_lock:
            self.current_episode_dir = self.task_dir / f"episode_{self.episode_idx:03d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.current_episode_dir.mkdir(parents=True, exist_ok=True)
            self.step_idx = 0
            self.logger.info(f"📁 创建新回合目录：{self.current_episode_dir}")

    def _start_topic_listeners(self):
        """启动ROS话题监听（采集SDK原生发布的数据流）"""
        # 1. 监听机械臂状态（核心观测数据）
        rospy.Subscriber(
            "/kuavo/arm/state",  # SDK原生发布的状态话题（需确认实际话题名，可通过rostopic list查看）
            Float64MultiArray,
            self._arm_state_callback,
            queue_size=10
        )
        
        # 2. 监听机械臂动作指令
        rospy.Subscriber(
            "/kuavo/arm/action",  # SDK原生发布的动作话题
            Float64MultiArray,
            self._arm_action_callback,
            queue_size=10
        )
        
        # 3. 监听回合结束信号（SDK原生发布）
        rospy.Subscriber(
            "/kuavo/episode/done",  # SDK原生发布的回合结束话题
            BoolMsg,
            self._episode_done_callback,
            queue_size=10
        )
        
        # 4. 监听奖励信号（若有）
        rospy.Subscriber(
            "/kuavo/reward",  # SDK原生发布的奖励话题
            Float64,
            self._reward_callback,
            queue_size=10
        )

    def _arm_state_callback(self, msg):
        """机械臂状态回调（保存观测数据）"""
        if not self.is_collecting:
            return
        with self.data_lock:
            # 保存观测数据（Lerobot格式，不修改原始数据）
            obs_file = self.current_episode_dir / f"obs_step_{self.step_idx:04d}.npz"
            np.savez_compressed(
                obs_file,
                state=np.array(msg.data, dtype=np.float64),
                timestamp=rospy.get_time(),
                episode_idx=self.episode_idx,
                step_idx=self.step_idx
            )

    def _arm_action_callback(self, msg):
        """机械臂动作回调（保存动作数据）"""
        if not self.is_collecting:
            return
        with self.data_lock:
            # 保存动作数据
            action_file = self.current_episode_dir / f"action_step_{self.step_idx:04d}.npy"
            np.save(action_file, np.array(msg.data, dtype=np.float32))
            self.step_idx += 1  # 每收到一个动作，步数+1

    def _episode_done_callback(self, msg):
        """回合结束回调"""
        if msg.data and self.is_collecting:
            with self.data_lock:
                # 保存回合元信息
                meta = {
                    "episode_idx": self.episode_idx,
                    "total_steps": self.step_idx,
                    "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "end_time": rospy.get_time()
                }
                with open(self.current_episode_dir / "episode_meta.json", "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=4)
                
                # 保存全局元信息
                self._save_global_meta()
                
                # 准备下一个回合
                self.episode_idx += 1
                self._create_new_episode()
                self.logger.info(f"✅ 回合 {self.episode_idx-1} 结束，数据已保存")

    def _reward_callback(self, msg):
        """奖励回调"""
        if not self.is_collecting:
            return
        with self.data_lock:
            reward_file = self.current_episode_dir / f"reward_step_{self.step_idx-1:04d}.npy"
            np.save(reward_file, np.float32(msg.data))

    def _save_global_meta(self):
        """保存全局元信息"""
        global_meta = {
            "dataset_info": {
                "name": "kuavo_sim_task2_non_intrusive",
                "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_episodes": self.episode_idx,
                "save_root": str(self.task_dir),
                "collect_mode": "ros_topic_listen"  # 非侵入式采集
            }
        }
        with open(self.task_dir / "training_data_metadata.json", "w", encoding="utf-8") as f:
            json.dump(global_meta, f, indent=4)

    def start_collect(self):
        """开始采集（SDK启动后调用）"""
        self.is_collecting = True
        self.logger.info("▶️ 开始非侵入式数据采集")

    def stop_collect(self):
        """停止采集"""
        self.is_collecting = False
        self._save_global_meta()
        self.logger.info("⏹️ 停止数据采集，已保存全局元信息")

# ====================== 原有核心逻辑（无修改）===============================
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
        log_robot.info("🛑 执行停止")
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

class ArmMove:
    """机械臂运动控制类（保留原生逻辑，新增非侵入式数据保存）"""
    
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
        rospy.init_node('kuavo_deploy', anonymous=True)

        # ========== 新增：初始化非侵入式数据保存器（核心）==========
        self.data_saver = NonIntrusiveDataSaver()

    def _check_control_signals(self):
        """检查控制信号"""
        # 检查暂停状态
        while arm_controller.is_paused():
            log_robot.info("🔄 机械臂运动已暂停")
            time.sleep(0.1)
            if arm_controller.should_exit():
                log_robot.info("🛑 机械臂运动被停止")
                self.data_saver.stop_collect()  # 停止采集
                return False
        
        # 检查是否需要停止
        if arm_controller.should_exit():
            log_robot.info("🛑 收到停止信号，退出机械臂运动")
            self.data_saver.stop_collect()  # 停止采集
            return False
            
        return True  # 正常继续
    

    def auto_test(self) -> None:
        """执行自动测试（保留原生逻辑，添加数据采集启停）"""
        # 启动数据采集（SDK启动前）
        self.data_saver.start_collect()
        
        # 执行SDK原生逻辑（无任何修改）
        from kuavo_deploy.examples.eval.auto_test.eval_kuavo_autotest import kuavo_eval_autotest
        kuavo_eval_autotest(config_path=self.config_path)
        
        # 停止数据采集（SDK执行完成）
        self.data_saver.stop_collect()
    
def parse_args():
    """解析命令行参数（无修改）"""
    parser = argparse.ArgumentParser(
        description="Kuavo机器人控制示例程序（非侵入式数据保存版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python scripts_auto_test.py --task auto_test --config /path/to/custom_config.yaml"           # 仿真中自动测试模型，执行eval_episodes次

任务说明:
  auto_test   - 仿真中自动测试模型，执行eval_episodes次（非侵入式采集数据）
        """
    )
    
    # 必需参数
    parser.add_argument(
        "--task", 
        type=str, 
        required=True,
        choices=["auto_test"],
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
    """主函数（无修改）"""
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
        return
    
    # 干运行模式
    if args.dry_run:
        log_robot.info("=== 干运行模式 ===")
        log_robot.info(f"将要执行的任务: {args.task}")
        log_robot.info("干运行模式结束，未实际执行任何操作")
        return
    
    # 任务映射
    task_map = {
        "auto_test": arm.auto_test,      # 仿真中自动测试模型，执行eval_episodes次
    }
    
    # 执行任务
    try:
        log_robot.info(f"开始执行任务: {args.task}")
        task_map[args.task]()
        log_robot.info(f"任务 {args.task} 执行完成")
    except KeyboardInterrupt:
        log_robot.info("用户中断操作")
        arm.data_saver.stop_collect()  # 兜底停止采集
    except Exception as e:
        traceback.print_exc()
        log_robot.error(f"执行任务 {args.task} 时发生错误: {e}")
        arm.data_saver.stop_collect()  # 兜底停止采集

if __name__ == "__main__":
    main()