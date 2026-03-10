# QUANTILES 归一化配置说明

## 概述
已成功将模型训练中的数据归一化方式从 **MEAN_STD** 改为 **QUANTILES** 模式。

## 修改的文件

### 1. `configs/policy/act_config.yaml`
**作用**: 训练配置文件

**修改内容**:
```yaml
# 新增 normalization_mapping 配置
policy:
    normalization_mapping:
        VISUAL: QUANTILES      # 视觉输入（图像）使用 QUANTILES
        STATE: QUANTILES       # 状态输入使用 QUANTILES  
        ACTION: QUANTILES      # 动作输出使用 QUANTILES
```

### 2. `third_party/lerobot/src/lerobot/policies/act/configuration_act.py`
**作用**: ACT 模型默认配置

**修改内容**: 修改 `ACTConfig` 的默认 `normalization_mapping`:
```python
normalization_mapping: dict[str, NormalizationMode] = field(
    default_factory=lambda: {
        "VISUAL": NormalizationMode.QUANTILES,
        "STATE": NormalizationMode.QUANTILES,
        "ACTION": NormalizationMode.QUANTILES,
    }
)
```

### 3. `third_party/lerobot/src/lerobot/policies/normalize.py`
**作用**: 实现具体的归一化逻辑

**修改内容**:

#### a) `create_stats_buffers()` 函数
- 添加字符串到枚举的转换（处理 YAML 加载的字符串值）
- 添加 QUANTILES 缓冲区初始化
- 添加从 mean/std 推导 q_low/q_high 的 fallback 机制

```python
# 字符串转枚举
if isinstance(norm_mode, str):
    norm_mode = NormalizationMode(norm_mode)

# QUANTILES 缓冲区创建
elif norm_mode is NormalizationMode.QUANTILES:
    q_low = torch.ones(shape, dtype=torch.float32) * torch.inf
    q_high = torch.ones(shape, dtype=torch.float32) * torch.inf
    buffer = nn.ParameterDict({
        "q_low": nn.Parameter(q_low, requires_grad=False),
        "q_high": nn.Parameter(q_high, requires_grad=False),
    })

# Fallback 逻辑：从 mean/std 计算 q_low/q_high
elif norm_mode is NormalizationMode.QUANTILES:
    if "q_low" in stats[key] and "q_high" in stats[key]:
        buffer["q_low"].data = torch.from_numpy(stats[key]["q_low"]).to(dtype=torch.float32)
        buffer["q_high"].data = torch.from_numpy(stats[key]["q_high"]).to(dtype=torch.float32)
    else:
        # 使用 mean ± 2*std 作为分位数边界（覆盖约95%的数据）
        mean = torch.from_numpy(stats[key]["mean"]).to(dtype=torch.float32)
        std = torch.from_numpy(stats[key]["std"]).to(dtype=torch.float32)
        buffer["q_low"].data = mean - 2 * std
        buffer["q_high"].data = mean + 2 * std
```

#### b) `Normalize.forward()` 方法
- 添加字符串到枚举的转换
- 实现 QUANTILES 的正向归一化逻辑

```python
# 字符串转枚举
if isinstance(norm_mode, str):
    norm_mode = NormalizationMode(norm_mode)

# QUANTILES 正向归一化
elif norm_mode is NormalizationMode.QUANTILES:
    q_low = buffer["q_low"]
    q_high = buffer["q_high"]
    # 归一化到 [0, 1]，再映射到 [-1, 1]
    batch[key] = (batch[key] - q_low) / (q_high - q_low + 1e-8)
    batch[key] = torch.clamp(batch[key], 0, 1) * 2 - 1
```

#### c) `Unnormalize.forward()` 方法
- 实现 QUANTILES 的反向归一化逻辑

```python
elif norm_mode is NormalizationMode.QUANTILES:
    q_low = buffer["q_low"]
    q_high = buffer["q_high"]
    # 从 [-1, 1] 恢复到原始范围
    batch[key] = (batch[key] + 1) / 2  # 从 [-1, 1] 到 [0, 1]
    batch[key] = batch[key] * (q_high - q_low) + q_low
```

### 4. `lerobot_patches/custom_patches.py`
**作用**: 本地补丁文件，覆盖 lerobot 库函数

**修改内容**: 同步所有修改到 `custom_patches.py` 中的 `create_stats_buffers` 函数
- 添加字符串到枚举的转换
- 添加 QUANTILES 缓冲区支持
- 添加 numpy 和 torch 数据的 QUANTILES 支持
- 添加 fallback 逻辑

## 工作原理

### QUANTILES 归一化步骤

1. **数据加载**: 从数据统计中读取 q_low 和 q_high 值
   - 如果数据中有 q_low/q_high，直接使用
   - 否则，使用 fallback: `q_low = mean - 2*std`, `q_high = mean + 2*std`

2. **正向归一化** (训练时):
   ```
   normalized = (data - q_low) / (q_high - q_low)  # 映射到 [0, 1]
   normalized = clamp(normalized, 0, 1) * 2 - 1   # 映射到 [-1, 1]
   ```

3. **反向归一化** (推理时):
   ```
   original = (normalized + 1) / 2                  # 从 [-1, 1] 到 [0, 1]
   original = original * (q_high - q_low) + q_low  # 恢复到原始范围
   ```

### Fallback 机制

数据集通常只包含 mean 和 std 统计信息，没有 q_low/q_high。为此实现了 fallback：

$$q_{low} = \mu - 2\sigma$$
$$q_{high} = \mu + 2\sigma$$

这基于正态分布，大约覆盖 95% 的数据范围，是合理的分位数估计。

## 优势

相比 MEAN_STD 归一化：
- **QUANTILES**: 基于分位数，对异常值更鲁棒
- **MEAN_STD**: 受极端值影响较大

QUANTILES 特别适合处理有分布长尾的数据。

## 验证

运行训练命令查看模型配置：
```bash
python kuavo_train/train_policy.py \
  --config-path=/path/to/configs/policy/ \
  --config-name=act_config.yaml \
  task=your_task \
  method=act \
  root=/path/to/lerobot \
  training.batch_size=16 \
  policy_name=act
```

在输出中应该看到：
```
normalization_mapping={'VISUAL': 'QUANTILES', 'STATE': 'QUANTILES', 'ACTION': 'QUANTILES'}
```

## 故障排除

如果遇到 `AssertionError` 或缓冲区不存在的错误：

1. **确认已修改 custom_patches.py**：检查本地补丁文件已更新
2. **检查 YAML 配置**：确保 `act_config.yaml` 中的 normalization_mapping 配置正确
3. **重新启动 Python 环境**：确保模块重新加载

## 相关代码位置

- 归一化模式定义: `third_party/lerobot/src/lerobot/configs/types.py` - `NormalizationMode` 枚举
- 默认配置: `third_party/lerobot/src/lerobot/policies/act/configuration_act.py` - `ACTConfig` 类
- 实现逻辑: `third_party/lerobot/src/lerobot/policies/normalize.py`
- 训练配置: `configs/policy/act_config.yaml`
