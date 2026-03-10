# QUANTILES 归一化 - 快速启用指南

## 当前状态 ✅

**QUANTILES 归一化已完全配置和激活**

## 如何使用

### 方式 1: 使用 YAML 配置（推荐）

在 `configs/policy/act_config.yaml` 中已配置：
```yaml
policy:
    normalization_mapping:
        VISUAL: QUANTILES
        STATE: QUANTILES
        ACTION: QUANTILES
```

直接运行训练：
```bash
python kuavo_train/train_policy.py \
  --config-path=../configs/policy/ \
  --config-name=act_config.yaml \
  task=act_task2 \
  method=act \
  root=/path/to/lerobot \
  training.batch_size=16 \
  policy_name=act
```

### 方式 2: 命令行覆盖

```bash
python kuavo_train/train_policy.py \
  --config-path=../configs/policy/ \
  --config-name=act_config.yaml \
  task=act_task2 \
  method=act \
  root=/path/to/lerobot \
  training.batch_size=16 \
  policy_name=act \
  policy.normalization_mapping.VISUAL=QUANTILES \
  policy.normalization_mapping.STATE=QUANTILES \
  policy.normalization_mapping.ACTION=QUANTILES
```

### 方式 3: 如果想切换回 MEAN_STD

编辑 `configs/policy/act_config.yaml`：
```yaml
policy:
    normalization_mapping:
        VISUAL: MEAN_STD
        STATE: MEAN_STD
        ACTION: MEAN_STD
```

或使用命令行：
```bash
python kuavo_train/train_policy.py ... \
  policy.normalization_mapping.VISUAL=MEAN_STD \
  policy.normalization_mapping.STATE=MEAN_STD \
  policy.normalization_mapping.ACTION=MEAN_STD
```

## 技术细节

### 从 MEAN_STD 迁移到 QUANTILES

| 特性 | MEAN_STD | QUANTILES |
|------|----------|-----------|
| 计算 | `(x - mean) / std` | `(x - q_low) / (q_high - q_low)` |
| 数据范围 | 理论无限 | 映射到 [0, 1] |
| 异常值敏感性 | 高 | 低 ✓ |
| 需要数据统计 | mean, std | q_low, q_high |
| Fallback 逻辑 | 无 | mean ± 2*std ✓ |

### Fallback 机制

如果数据集中没有 q_low/q_high：
- 自动从 mean/std 计算: `q_low = μ - 2σ, q_high = μ + 2σ`
- 无需修改数据集统计文件
- 适用于现有数据集

## 验证配置

运行以下命令检查配置是否生效：

```bash
python kuavo_train/train_policy.py \
  --config-path=../configs/policy/ \
  --config-name=act_config.yaml \
  task=act_task2 \
  method=act \
  root=/path/to/lerobot \
  training.batch_size=16 \
  policy_name=act 2>&1 | grep -E "normalization_mapping|QUANTILES"
```

输出应该包含：
```
normalization_mapping={'VISUAL': 'QUANTILES', 'STATE': 'QUANTILES', 'ACTION': 'QUANTILES'}
```

## 常见问题

### Q: 如何确认模型在使用 QUANTILES？

A: 查看训练日志中的 `normalization_mapping` 输出，或检查：
- `configs/policy/act_config.yaml` 的配置
- 模型保存后的权重文件中的统计数据

### Q: QUANTILES 和 MEAN_STD 哪个更好？

A: 
- **QUANTILES** 更鲁棒，对异常值不敏感 ✓
- **MEAN_STD** 更简单，计算更快
- 选择取决于数据分布特征

### Q: 如果数据集没有 q_low/q_high 怎么办？

A: 不用担心！代码会自动从 mean/std 推导：
```python
q_low = mean - 2 * std   # 覆盖 ~95% 数据
q_high = mean + 2 * std
```

### Q: 能混合使用不同的归一化模式吗？

A: 可以！例如，仅对视觉输入用 QUANTILES：
```yaml
policy:
    normalization_mapping:
        VISUAL: QUANTILES   # 图像用 QUANTILES
        STATE: MEAN_STD     # 状态用 MEAN_STD
        ACTION: MEAN_STD    # 动作用 MEAN_STD
```

## 修改的文件清单

- ✅ `configs/policy/act_config.yaml` - 添加 normalization_mapping
- ✅ `third_party/lerobot/src/lerobot/policies/act/configuration_act.py` - 修改默认值
- ✅ `third_party/lerobot/src/lerobot/policies/normalize.py` - 实现逻辑
- ✅ `lerobot_patches/custom_patches.py` - 同步本地补丁

## 支持的归一化模式

```python
from lerobot.configs.types import NormalizationMode

NormalizationMode.IDENTITY    # 不做归一化
NormalizationMode.MEAN_STD    # (x - mean) / std
NormalizationMode.MIN_MAX     # 映射到 [-1, 1]
NormalizationMode.QUANTILES   # 基于分位数 ✓ 新增
```

## 下一步

1. 运行训练验证配置工作
2. 比较 QUANTILES 和 MEAN_STD 的训练效果
3. 如需优化，可计算实际的分位数值并更新数据统计
