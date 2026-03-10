#!/usr/bin/env python3
"""
适配Kuavo仿真环境的lerobot轨迹存储脚本
集成到auto_test流程中，捕获模型推理的轨迹并保存
"""
import sys
import os
import json
import numpy as np
import rospy
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

# 添加Kuavo SDK路径（适配你的环境）
sys.path.append("/home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge")
sys.path.append("/root/kuavo_ws/src/data_challenge_simulator/examples/deploy")

# ===================== 配置项（对齐你的环境）=====================
@dataclass
class DataConfig:
    """训练数据存储配置（适配Kuavo仿真）"""
    # 基础配置（对齐你的路径）
    save_root: str = "/home/robot/Kuavo_Data_Challenge_zhu/training_data"
    config_path: str = "/home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge/configs/deploy/kuavo_sim_env.yaml"
    task_id: int = 2  # 对应你选择的任务编号（1-4）
    max_episodes: int = 8  # 对应auto_test的eval_episodes
    max_steps_per_episode: int = 500  # 仿真每回合最大步数
    # 数据保存开关
    save_images: bool = True
    save_depth: bool = True
    save_reward: bool = True
    save_done: bool = True
    # 数据校验
    enable_check: bool = True

# ===================== 核心数据存储类（适配Kuavo SDK）=====================
class KuavoLerobotDataSaver:
    def __init__(self, config: DataConfig):
        self.config = config
        self._init_ros()
        self._init_kuavo_env()
        self._init_save_dir()
        self._init_logger()
        
        # 数据统计
        self.total_episodes = 0
        self.total_steps = 0
        self.episode_step = 0
        # 当前回合保存目录
        self.current_episode_dir = None

    def _init_ros(self):
        """初始化ROS（复用仿真环境的ROS节点）"""
        if not rospy.core.is_initialized():
            rospy.init_node(f"kuavo_lerobot_data_saver_task{self.config.task_id}", anonymous=True)
        self.rate = rospy.Rate(10)  # 匹配仿真环境的控制频率

    def _init_kuavo_env(self):
        """加载Kuavo仿真环境（对齐你的SDK版本）"""
        try:
            from kuavo_deploy.kuavo_env.KuavoBaseRosEnv import KuavoBaseRosEnv
            from kuavo_humanoid_sdk.kuavo.core.model_utils import load_model  # 适配SDK 1.2.2
            # 加载仿真环境（使用你的配置文件）
            self.env = KuavoBaseRosEnv(config_path=self.config.config_path)
            self.action_space = self.env.action_space
            self.observation_space = self.env.observation_space
            # 加载训练好的模型（对齐auto_test的模型路径）
            self.model = load_model(self.config.config_path)
            self.logger.info("✅ Kuavo仿真环境+模型加载成功（SDK 1.2.2）")
        except Exception as e:
            self.logger.error(f"❌ 环境/模型加载失败：{str(e)}")
            raise e

    def _init_save_dir(self):
        """初始化保存目录（断点续存）"""
        self.task_dir = Path(self.config.save_root) / f"task{self.config.task_id}_auto_test"
        self.task_dir.mkdir(parents=True, exist_ok=True)
        # 检查断点
        self.episode_dirs = sorted([d for d in self.task_dir.iterdir() if d.name.startswith("episode_")])
        if self.episode_dirs:
            self.total_episodes = len(self.episode_dirs)
            self.logger.info(f"🔧 检测到断点，已采集 {self.total_episodes} 回合")
        else:
            self.logger.info("🔧 首次采集，创建新目录")

    def _init_logger(self):
        """初始化日志（保存到训练数据目录）"""
        import logging
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] [%(levelname)s] %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(self.task_dir / "auto_test_data_saver.log", encoding="utf-8")
            ]
        )
        self.logger = logging.getLogger("kuavo_lerobot_data_saver")

    def _create_episode_dir(self) -> Path:
        """创建当前回合目录（适配auto_test的回合数）"""
        episode_dir = self.task_dir / f"episode_{self.total_episodes + 1:03d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"📁 创建回合目录：{episode_dir}")
        return episode_dir

    def _check_data_format(self, obs: Dict, action: np.ndarray) -> bool:
        """校验Kuavo仿真的观测/动作格式（对齐lerobot）"""
        if not self.config.enable_check:
            return True
        # 动作校验（Kuavo机械臂通常是7维：6维位姿+1维夹爪）
        if action.shape != self.action_space.shape:
            self.logger.error(f"❌ 动作维度错误：期望 {self.action_space.shape}，实际 {action.shape}")
            return False
        # 观测校验（必须包含state字段）
        if "observation.state" not in obs:
            self.logger.error(f"❌ 观测缺少state字段")
            return False
        return True

    def save_step_data(self, step_idx: int, obs: Dict, action: np.ndarray, reward: float = 0.0, done: bool = False):
        """保存单步数据（lerobot格式）"""
        if not self.current_episode_dir:
            self.logger.error("❌ 未初始化回合目录，跳过保存")
            return
        # 格式校验
        if not self._check_data_format(obs, action):
            self.logger.error(f"❌ 第{self.total_episodes+1}回合第{step_idx}步数据错误，跳过")
            return
        # 1. 保存观测（npz压缩）
        obs_file = self.current_episode_dir / f"obs_step_{step_idx:04d}.npz"
        obs_data = {
            "state": obs["observation.state"].astype(np.float64),
            "timestamp": np.float64(rospy.get_time()),
            "episode_idx": np.int32(self.total_episodes + 1),
            "step_idx": np.int32(step_idx)
        }
        # 保存图像（如果有）
        if self.config.save_images and "observation.images.camera0" in obs:
            obs_data["camera0"] = obs["observation.images.camera0"].astype(np.uint8)
        # 保存深度图
        if self.config.save_depth and "observation.depth_camera0" in obs:
            obs_data["depth_camera0"] = obs["observation.depth_camera0"].astype(np.float32)
        np.savez_compressed(obs_file, **obs_data)
        # 2. 保存动作
        action_file = self.current_episode_dir / f"action_step_{step_idx:04d}.npy"
        np.save(action_file, action.astype(np.float32))
        # 3. 保存奖励/done
        if self.config.save_reward:
            np.save(self.current_episode_dir / f"reward_step_{step_idx:04d}.npy", np.float32(reward))
        if self.config.save_done:
            np.save(self.current_episode_dir / f"done_step_{step_idx:04d}.npy", np.bool_(done))
        self.total_steps += 1
        self.logger.debug(f"✅ 保存第{self.total_episodes+1}回合第{step_idx}步数据")

    def save_episode_meta(self, total_steps: int):
        """保存回合元信息"""
        if not self.current_episode_dir:
            return
        episode_meta = {
            "episode_idx": self.total_episodes + 1,
            "total_steps": total_steps,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "task_id": self.config.task_id,
            "config_path": self.config.config_path,
            "model_path": self.env.model_path  # 记录使用的模型
        }
        with open(self.current_episode_dir / "episode_meta.json", "w", encoding="utf-8") as f:
            json.dump(episode_meta, f, indent=4)

    def save_global_meta(self):
        """保存全局元信息"""
        global_meta = {
            "dataset_info": {
                "name": f"kuavo_sim_task{self.config.task_id}_auto_test",
                "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_episodes": self.total_episodes,
                "total_steps": self.total_steps,
                "task_id": self.config.task_id,
                "save_root": str(self.task_dir),
                "max_episodes": self.config.max_episodes,
                "max_steps_per_episode": self.config.max_steps_per_episode
            },
            "kuavo_env_info": {
                "action_dim": int(self.action_space.shape[0]),
                "action_low": self.action_space.low.tolist(),
                "action_high": self.action_space.high.tolist(),
                "observation_state_dim": int(self.observation_space["observation.state"].shape[0]),
                "sdk_version": "1.2.2",
                "simulator_version": "mujoco"
            },
            "lerobot_format_spec": {
                "obs_file": "obs_step_xxxx.npz (state + images + depth + timestamp)",
                "action_file": "action_step_xxxx.npy (7维机械臂动作)",
                "reward_file": "reward_step_xxxx.npy (仿真奖励)",
                "done_file": "done_step_xxxx.npy (回合结束标记)"
            }
        }
        with open(self.task_dir / "training_data_metadata.json", "w", encoding="utf-8") as f:
            json.dump(global_meta, f, indent=4)
        self.logger.info(f"📄 保存全局元信息：{self.task_dir / 'training_data_metadata.json'}")

    def run_auto_test_with_save(self):
        """
        核心：替代原有auto_test逻辑，执行模型推理+轨迹保存
        对齐你选择的script_auto_test.py的auto_test流程
        """
        self.logger.info(f"🚀 启动Kuavo仿真auto_test + lerobot轨迹保存（任务{self.config.task_id}，{self.config.max_episodes}回合）")
        
        while self.total_episodes < self.config.max_episodes:
            # 1. 初始化当前回合
            self.total_episodes += 1
            self.current_episode_dir = self._create_episode_dir()
            self.episode_step = 0
            done = False
            
            # 2. 重置仿真环境（对齐auto_test的reset逻辑）
            try:
                obs, info = self.env.reset()
                self.logger.info(f"🔄 第{self.total_episodes}回合环境重置完成")
            except Exception as e:
                self.logger.error(f"❌ 回合{self.total_episodes}重置失败：{str(e)}")
                continue
            
            # 3. 模型推理+步进+数据保存
            while self.episode_step < self.config.max_steps_per_episode and not done:
                try:
                    # 核心：调用模型推理动作（对齐auto_test的推理逻辑）
                    action = self.model.inference(obs)  # Kuavo SDK的推理接口
                    # 环境步进（执行动作，获取新观测/奖励/done）
                    obs, reward, done, truncated, info = self.env.step(action)
                    # 保存单步数据
                    self.save_step_data(self.episode_step, obs, action, reward, done)
                    # 步数+1
                    self.episode_step += 1
                    self.rate.sleep()
                    
                except rospy.ROSInterruptException:
                    self.logger.warning("⚠️  ROS中断，停止采集")
                    done = True
                except Exception as e:
                    self.logger.error(f"❌ 第{self.total_episodes}回合第{self.episode_step}步失败：{str(e)}")
                    break
            
            # 4. 保存回合元信息
            self.save_episode_meta(self.episode_step)
            self.logger.info(f"✅ 第{self.total_episodes}回合完成，共{self.episode_step}步")
        
        # 5. 保存全局元信息
        self.save_global_meta()
        self.logger.info(f"🎉 所有回合采集完成！数据目录：{self.task_dir}")

# ===================== 执行入口（替换原有auto_test）=====================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Kuavo仿真auto_test + lerobot轨迹保存")
    parser.add_argument("--task_id", type=int, default=2, choices=[1,2,3,4], help="任务编号")
    parser.add_argument("--max_episodes", type=int, default=8, help="auto_test回合数")
    parser.add_argument("--max_steps", type=int, default=500, help="每回合最大步数")
    parser.add_argument("--config", type=str, default="/home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge/configs/deploy/kuavo_sim_env.yaml", help="配置文件路径")
    args = parser.parse_args()
    
    # 初始化配置
    config = DataConfig(
        task_id=args.task_id,
        max_episodes=args.max_episodes,
        max_steps_per_episode=args.max_steps,
        config_path=args.config
    )
    
    # 启动采集
    try:
        saver = KuavoLerobotDataSaver(config)
        saver.run_auto_test_with_save()
    except Exception as e:
        print(f"❌ 采集失败：{str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
