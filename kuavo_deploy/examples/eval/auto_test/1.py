#!/usr/bin/env python3
# rl_trainer.py

import rospy
from std_srvs.srv import Trigger, TriggerRequest, TriggerResponse
import time
import threading
import traceback
import numpy as np
import sys
import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random

# 添加必要的导入
current_dir = os.path.dirname(os.path.abspath(__file__))
data_challenge_simulator_dir = os.path.dirname(current_dir)
if data_challenge_simulator_dir not in sys.path:
    sys.path.insert(0, data_challenge_simulator_dir)

try:
    from kuavo_humanoid_sdk import KuavoRobot

    KUAVO_AVAILABLE = True
except ImportError:
    print("⚠️ 无法导入 KuavoRobot，使用模拟模式")
    KUAVO_AVAILABLE = False


class ActorCritic(nn.Module):
    """Actor-Critic网络"""

    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorCritic, self).__init__()

        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(1, action_dim))
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        features = self.shared_net(state)
        action_mean = self.actor_mean(features)
        action_log_std = self.actor_log_std.expand_as(action_mean)
        value = self.critic(features)
        return action_mean, action_log_std, value


class PPO:
    """PPO强化学习算法"""

    def __init__(self, state_dim, action_dim, config):
        self.config = config
        self.device = torch.device(config.device)

        self.policy_net = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.learning_rate)

        self.gamma = config.gamma
        self.gae_lambda = config.gae_lambda
        self.ppo_epochs = config.ppo_epochs
        self.clip_epsilon = config.clip_epsilon
        self.entropy_coef = config.entropy_coef
        self.value_coef = config.value_coef

        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def select_action(self, state):
        """选择动作"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action_mean, action_log_std, value = self.policy_net(state_tensor)
            action_std = torch.exp(action_log_std)
            action_dist = torch.distributions.Normal(action_mean, action_std)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action).sum(dim=-1)

            return action.cpu().numpy()[0], value.cpu().numpy()[0], log_prob.cpu().numpy()[0]

    def store_transition(self, state, action, reward, value, log_prob, done):
        """存储转移经验"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def compute_returns_and_advantages(self):
        """计算回报和优势函数"""
        rewards = np.array(self.rewards)
        values = np.array(self.values)
        dones = np.array(self.dones)

        advantages = []
        returns = []
        gae = 0

        next_value = 0
        if len(self.states) > 0:
            state_tensor = torch.FloatTensor(self.states[-1]).unsqueeze(0).to(self.device)
            with torch.no_grad():
                _, _, next_value_tensor = self.policy_net(state_tensor)
                next_value = next_value_tensor.cpu().numpy()[0, 0]

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_values = next_value
            else:
                next_non_terminal = 1.0 - dones[t]
                next_values = values[t + 1]

            delta = rewards[t] + self.gamma * next_values * next_non_terminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])

        return (torch.FloatTensor(np.array(returns)).to(self.device),
                torch.FloatTensor(np.array(advantages)).to(self.device))

    def update(self):
        """更新策略"""
        if len(self.states) < 1:
            return

        returns, advantages = self.compute_returns_and_advantages()
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.FloatTensor(np.array(self.actions)).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(self.log_probs)).to(self.device)
        old_values = torch.FloatTensor(np.array(self.values)).to(self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.ppo_epochs):
            action_mean, action_log_std, values = self.policy_net(states)
            action_std = torch.exp(action_log_std)
            action_dist = torch.distributions.Normal(action_mean, action_std)

            new_log_probs = action_dist.log_prob(actions).sum(dim=-1)
            entropy = action_dist.entropy().sum(dim=-1)

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = F.mse_loss(values.squeeze(), returns)
            entropy_loss = -entropy.mean()

            total_loss = (policy_loss +
                          self.value_coef * value_loss +
                          self.entropy_coef * entropy_loss)

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

        self.clear_buffer()

    def clear_buffer(self):
        """清空经验缓冲区"""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()

    def save_model(self, path):
        """保存模型"""
        torch.save({
            'policy_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"💾 模型已保存: {path}")

    def load_model(self, path):
        """加载模型"""
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.policy_net.load_state_dict(checkpoint['policy_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"✅ 模型已加载: {path}")


class RLConfig:
    """强化学习配置"""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.learning_rate = 3e-4
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.ppo_epochs = 4
        self.clip_epsilon = 0.2
        self.entropy_coef = 0.01
        self.value_coef = 0.5
        self.max_grad_norm = 0.5
        self.max_episode_steps = 200


class RLSimulatorTrainer:
    def __init__(self,env):
        rospy.init_node('rl_simulator_trainer', anonymous=True)

        # 提供 init 服务
        self.init_service = rospy.Service('/simulator/init', Trigger, self._handle_init)
        self.start_service = rospy.ServiceProxy('/simulator/start', Trigger)
        self.reset_service = rospy.ServiceProxy('/simulator/reset', Trigger)

        # 等待标志和控制变量
        self.init_done = threading.Event()
        self.is_running = True
        self.episode_count = 0

        # 强化学习相关
        self.config = RLConfig()
        self.state_dim = 14  # 机械臂14个关节位置
        self.action_dim = 14  # 机械臂14个关节的增量

        self.ppo = PPO(self.state_dim, self.action_dim, self.config)
        self.robot = None

        # 训练统计
        self.episode_rewards = []
        self.best_reward = -float('inf')

        # 初始关节位置（弧度）
        self.initial_joints = [
            math.radians(-10), math.radians(15), math.radians(25), math.radians(-95),
            math.radians(-180), math.radians(25), math.radians(-20),
            math.radians(50), math.radians(0), math.radians(0), math.radians(-140),
            math.radians(90), math.radians(0), math.radians(0)
        ]

        self.current_joints = self.initial_joints.copy()
        self.env=env

        print("🚀 RL Simulator Trainer 节点已启动")
        print("✅ /simulator/init 服务已注册")
        print("🤖 强化学习训练模式")

    def _handle_init(self, req):
        """处理 init 服务请求"""
        print("🎯 收到 /simulator/init 服务调用")
        print("✅ 仿真环境初始化完成")
        self.init_done.set()
        return TriggerResponse(success=True, message="Simulator initialized successfully")

    def send_start_signal(self):
        """发送start信号启动传送带"""
        try:
            print("🚀 发送 /simulator/start 信号启动传送带...")
            response = self.start_service(TriggerRequest())
            if response.success:
                print("✅ 传送带启动成功!")
                return True
        except rospy.ServiceException as e:
            print(f"❌ 启动信号发送失败: {e}")
        return False

    def send_reset_signal(self):
        """发送reset信号重置环境"""
        try:
            print("🔄 发送 /simulator/reset 信号重置环境...")
            response = self.reset_service(TriggerRequest())
            if response.success:
                print("✅ 环境重置成功!")
                return True
        except rospy.ServiceException as e:
            print(f"❌ 重置信号发送失败: {e}")
        return False

    def init_robot_control(self):
        """初始化机器人控制"""
        try:
            if KUAVO_AVAILABLE:
                self.robot = KuavoRobot()
                print("✅ KuavoRobot初始化成功")
                return True
            else:
                print("⚠️ 使用模拟模式")
                return True
        except Exception as e:
            print(f"❌ 机器人控制器初始化失败: {e}")
            return False

    def wait_for_environment_ready(self):
        """等待环境准备就绪 - 保持原来的逻辑"""
        print("⏳ 等待任务脚本调用 /simulator/init 服务...")

        # 等待init服务被调用
        self.init_done.clear()
        if not self.init_done.wait(timeout=20.0):
            print("❌ 等待环境初始化超时")
            return False

        print("✅ 环境初始化完成")
        time.sleep(2.0)  # 等待环境稳定

        # 启动传送带
        if not self.send_start_signal():
            return False

        print("✅ 环境准备就绪，开始训练")
        return True

    def get_state(self):
        """获取环境状态 - 返回当前关节位置"""
        return np.array(self.current_joints)

    def compute_reward(self):
        """计算奖励函数 - 基于关节运动和任务完成情况"""
        reward = 0

        # 基础运动奖励
        joint_movement = np.std(self.current_joints)
        reward += joint_movement * 10

        # 关节限制惩罚
        joint_penalty = np.sum(np.maximum(np.abs(self.current_joints) - math.radians(150), 0))
        reward -= joint_penalty * 5

        return reward

    def apply_action(self, action):
        """应用动作到机械臂"""
        try:
            # 动作是关节角度的增量
            action_scale = 0.05  # 小幅度增量
            joint_deltas = action * action_scale

            # 更新关节位置
            new_joints = np.array(self.current_joints) + joint_deltas

            # 限制关节范围
            joint_limits = math.radians(150)
            new_joints = np.clip(new_joints, -joint_limits, joint_limits)

            # 更新当前关节位置
            self.current_joints = new_joints.tolist()

            # 真正控制机械臂运动
            if KUAVO_AVAILABLE and self.robot:
                self.robot.control_arm_joint_positions(self.current_joints)

            return True

        except Exception as e:
            print(f"⚠️ 应用动作失败: {e}")
            return False

    def train_episode(self):
        """训练一个episode - 保持原来的流水线逻辑"""
        print(f"\n🎯 开始第 {self.episode_count + 1} 个训练episode")

        # 重置环境
        if not self.send_reset_signal():
            print("❌ 环境重置失败")
            return 0

        # 等待环境准备就绪
        if not self.wait_for_environment_ready():
            print("❌ 环境准备失败")
            return 0

        # 重置机械臂到初始位置
        self.current_joints = self.initial_joints.copy()
        if KUAVO_AVAILABLE and self.robot:
            self.robot.control_arm_joint_positions(self.initial_joints)
            time.sleep(1.0)

        episode_reward = 0
        step = 0
        done = False

        # 获取初始状态
        state = self.get_state()

        print(f"🏁 Episode {self.episode_count + 1} 开始训练")

        # 主训练循环
        while not done and step < self.config.max_episode_steps and not rospy.is_shutdown():
            try:
                # 1. 强化学习选择动作
                action, value, log_prob = self.ppo.select_action(state)

                # 2. 应用动作到机械臂
                # if not self.apply_action(action):
                #     break
                numpy_observation, reward, terminated, truncated, info = env.step(action)
                print(numpy_observation["images"].shape)


                # 3. 获取新状态
                next_state = self.get_state()

                # 4. 计算奖励
                reward = self.compute_reward()
                episode_reward += reward

                # 5. 检查是否完成
                done = (step >= self.config.max_episode_steps - 1)

                # 6. 存储经验
                self.ppo.store_transition(state, action, reward, value, log_prob, done)

                state = next_state
                step += 1

                # 控制频率
                time.sleep(0.1)

                # 打印进度
                if step % 20 == 0:
                    print(f"  Step {step}: 奖励={reward:.2f}, 累计={episode_reward:.2f}")

            except Exception as e:
                print(f"⚠️ 训练步骤出错: {e}")
                break

        print(f"🏁 Episode {self.episode_count + 1} 结束，步数: {step}, 总奖励: {episode_reward:.2f}")

        # 7. 更新策略
        if len(self.ppo.states) > 0:
            print("🔄 更新策略...")
            self.ppo.update()
            print("✅ 策略更新完成")

        return episode_reward

    def run_training(self):
        """运行训练循环"""
        try:
            # 初始化机器人控制
            if not self.init_robot_control():
                print("❌ 机器人控制初始化失败")
                return

            print("🤖 开始强化学习训练...")
            print("⏰ 按 Ctrl+C 停止训练")

            while self.is_running and not rospy.is_shutdown():
                # 训练一个episode
                episode_reward = self.train_episode()

                if episode_reward > -100:
                    self.episode_count += 1
                    self.episode_rewards.append(episode_reward)

                    # 更新最佳奖励
                    if episode_reward > self.best_reward:
                        self.best_reward = episode_reward
                        model_path = f"best_model_episode_{self.episode_count}.pth"
                        self.ppo.save_model(model_path)
                        print(f"🏆 新的最佳奖励: {episode_reward:.2f}")

                    # 打印统计
                    recent_rewards = self.episode_rewards[-10:] if len(
                        self.episode_rewards) >= 10 else self.episode_rewards
                    avg_reward = np.mean(recent_rewards) if recent_rewards else 0
                    print(
                        f"📊 Episode {self.episode_count}: 奖励={episode_reward:.2f}, 平均={avg_reward:.2f}, 最佳={self.best_reward:.2f}")

                # 准备下一轮
                print("⏳ 准备下一轮训练...")
                time.sleep(2.0)

        except KeyboardInterrupt:
            print("\n👋 用户中断训练")
        except Exception as e:
            print(f"❌ 训练出错: {e}")
        finally:
            self.is_running = False
            self.ppo.save_model("final_model.pth")
            print("💾 最终模型已保存")
            print("👋 训练结束")

    def run(self):
        """主运行函数"""
        training_thread = threading.Thread(target=self.run_training, daemon=True)
        training_thread.start()

        print("🔄 训练节点运行中...")
        rospy.spin()


if __name__ == "__main__":
    import gymnasium as gym
    from pathlib import Path
    config_path = Path("/media/ks/Lenovo/phd_learning/kuavo_data_challenge/configs/deploy/kuavo_sim_env.yaml")
    env = gym.make(
        "Kuavo-Real",
        max_episode_steps=150,
        config_path=config_path,
    )
    trainer = RLSimulatorTrainer(env)
    trainer.run()