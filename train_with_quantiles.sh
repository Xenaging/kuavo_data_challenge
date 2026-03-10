#!/bin/bash
# 使用 QUANTILES 归一化训练 ACT 模型

cd /home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge

echo "=========================================="
echo "开始训练 (使用 QUANTILES 归一化)"
echo "=========================================="
echo ""

python kuavo_train/train_policy.py \
  --config-path=/home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge/configs/policy/ \
  --config-name=act_config.yaml \
  task=act_task2 \
  method=act \
  root=/home/robot/Kuavo_Data_Challenge_zhu/kuavo_data_challenge/lerobot \
  training.batch_size=8 \
  training.num_workers=4 \
  training.max_epoch=100 \
  policy_name=act

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
