#!/usr/bin/env python3
import rospy
from std_msgs.msg import Float64MultiArray

def manual_joint_control():
    # 初始化节点
    rospy.init_node('kuavo_manual_control', anonymous=True)
    
    # 关节控制话题（根据实际话题名修改）
    joint_pub = rospy.Publisher(
        '/kuavo/arm/joint_positions',  # 机器人关节控制话题
        Float64MultiArray,             # 消息类型（浮点数组）
        queue_size=10
    )
    
    rospy.loginfo("手动关节控制节点已启动，按 Ctrl+C 退出")
    
    # 示例：预设一组关节角度（14个值，单位：度）
    # 可根据需求修改，或通过输入获取
    joint_angles = [
        0, 0, 0, 0, -90, 0, 0,    # 前7个关节
        80, -30, 0, -130, 45, 0, 0  # 后7个关节
    ]
    
    # 循环发布（确保机器人接收到指令）
    rate = rospy.Rate(10)  # 10Hz
    while not rospy.is_shutdown():
        # 构建消息
        msg = Float64MultiArray()
        msg.data = joint_angles
        joint_pub.publish(msg)
        rospy.loginfo(f"发布关节角度: {joint_angles}")
        rate.sleep()

if __name__ == '__main__':
    try:
        manual_joint_control()
    except rospy.ROSInterruptException:
        pass
