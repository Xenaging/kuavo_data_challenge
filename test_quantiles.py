#!/usr/bin/env python3
"""
简单测试脚本，验证 QUANTILES 归一化配置是否正确加载
"""
import sys
sys.path.insert(0, "./third_party/lerobot/src")

from hydra import initialize_config_dir, compose
from lerobot.configs.types import NormalizationMode
import os

config_dir = os.path.abspath("configs/policy")

# Load the config
with initialize_config_dir(version_base=None, config_dir=config_dir):
    cfg = compose(config_name="act_config.yaml")
    
    # Check normalization_mapping
    if "normalization_mapping" in cfg.policy:
        norm_mapping = cfg.policy.normalization_mapping
        print("✓ 找到 normalization_mapping 配置")
        print(f"  VISUAL: {norm_mapping.VISUAL}")
        print(f"  STATE: {norm_mapping.STATE}")
        print(f"  ACTION: {norm_mapping.ACTION}")
        
        # Try converting strings to enum
        for key in ["VISUAL", "STATE", "ACTION"]:
            value = norm_mapping[key]
            if isinstance(value, str):
                print(f"  {key} 是字符串，尝试转换...")
                enum_val = NormalizationMode(value)
                print(f"    ✓ 成功转换为 {enum_val}")
            else:
                print(f"  {key} 已是枚举类型: {value}")
    else:
        print("✗ 未找到 normalization_mapping 配置")
        print(f"  可用配置: {list(cfg.policy.keys())}")
