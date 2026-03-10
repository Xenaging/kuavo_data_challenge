#!/usr/bin/env python3
"""
修复数据集：删除有时间戳问题的 episode 69
"""
import os
from pathlib import Path

# 数据集路径
dataset_path = Path("./lerobot/kuavo_lift_small_task_2/data")

if dataset_path.exists():
    # 查找问题的 episode 文件
    problem_episodes = [69, 70]  # episode 69 和 70 有时间戳同步问题
    
    for ep_num in problem_episodes:
        episode_dir = dataset_path / f"episode_{ep_num:06d}"
        if episode_dir.exists():
            print(f"删除有问题的 episode {ep_num}: {episode_dir}")
            import shutil
            shutil.rmtree(episode_dir)
            print(f"✓ 已删除")
        else:
            print(f"✗ Episode {ep_num} 目录不存在: {episode_dir}")
else:
    print(f"✗ 数据集路径不存在: {dataset_path}")
    print("提示：确保在正确的工作目录运行此脚本")
