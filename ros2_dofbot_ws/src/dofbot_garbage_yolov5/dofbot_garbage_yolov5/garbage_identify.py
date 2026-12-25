
# -*- coding: utf-8 -*-
"""
garbage_identify.py

DOFBOT 智能机械臂垃圾识别与分拣主程序

设备：
    Atlas 200I DK A2
    DOFBOT 机械臂
    ROS 2

功能：
    1. 初始化昇腾NPU模型
    2. 获取摄像头图像并识别垃圾
    3. 获取垃圾类别及位置坐标
    4. 调用ROS 2逆运动学服务
    5. 控制机械臂完成垃圾分拣

注意：
    默认simulate=True，不会驱动真实机械臂。
    图像到机械臂的坐标换算需进行实机标定。
"""

import os
import sys
from pathlib import Path
from time import sleep

import cv2 as cv
import numpy as np
import rclpy

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from dofbot_info.srv import Kinemarics

from ais_bench.infer.interface import InferSession

from .garbage_grap import garbage_grap_move
from .npu_utils import (
    get_labels_from_txt,
    infer_image
)


# ============================================================
# 1. 定义全局变量
# ============================================================

# YOLOv5模型参数
cfg = {
    "conf_thres": 0.7,
    "iou_thres": 0.7,
    "input_shape": (640, 640),
    "input_dtype": "float16",
    "add_batch_dim": False,
    "output_format": "auto"
}

# 当前文件所在目录
FILE = Path(__file__).resolve()
ROOT = FILE.parent

# 模型目录
model_folder = ROOT / "model"

# OM模型文件
model_path = model_folder / "yolov5s_bs1.om"

# 类别名称文件
label_path = model_folder / "coco_names.txt"

# 配置文件目录
cfg_folder = ROOT / "config"

# 机械臂位置偏移文件
offset_cfg_path = cfg_folder / "offset.txt"

# 模型预热次数
WARMUP_INDEX = 5

# 摄像头图像尺寸
IMG_WIDTH = 640
IMG_HEIGHT = 480


# ============================================================
# 2. 定义垃圾识别与分拣控制类
# ============================================================

class garbage_identify:

    def __init__(self, simulate=True):
        """
        初始化方法。

        功能：
            初始化昇腾模型
            初始化机械臂
            初始化ROS 2节点
            创建逆运动学服务客户端
            创建摄像头图像发布器
            读取机械臂偏移参数
        """

        # 初始化图像
        self.frame = None

        # 模拟模式
        self.simulate = simulate

        # 机械臂识别初始姿态
        self.xy = [90, 130]

        # 模型预热计数器
        self.garbage_index = 0

        # 保存识别结果
        self.msg = {}

        # ----------------------------------------------------
        # 初始化模型
        # ----------------------------------------------------

        if not model_path.is_file():
            raise FileNotFoundError(
                "找不到模型文件: {}".format(model_path)
            )

        if not label_path.is_file():
            raise FileNotFoundError(
                "找不到类别文件: {}".format(label_path)
            )

        # 加载昇腾OM模型
        self.model = InferSession(
            0,
            str(model_path)
        )

        # 读取类别名称
        self.labels_dict = get_labels_from_txt(
            str(label_path)
        )

        print("YOLOv5模型加载完成")
        print("垃圾类别:", self.labels_dict)

        # ----------------------------------------------------
        # 初始化机械臂
        # ----------------------------------------------------

        self.grap_move = garbage_grap_move(
            simulate=simulate
        )

        # 复用机械臂实例
        self.arm = self.grap_move.arm

        # ----------------------------------------------------
        # 初始化ROS 2节点
        # ----------------------------------------------------

        if not rclpy.ok():
            rclpy.init(args=sys.argv)

        self.node = rclpy.create_node(
            "dofbot_garbage"
        )

        # 创建逆运动学服务客户端
        self.client = self.node.create_client(
            Kinemarics,
            "trial_service"
        )

        # 创建摄像头图像发布器
        self.image_pub = self.node.create_publisher(
            Image,
            "cam_data",
            10
        )

        # OpenCV图像转换接口
        self.bridge = CvBridge()

        # ----------------------------------------------------
        # 读取机械臂抓取误差补偿
        # ----------------------------------------------------

        self.offset = 0.0
        self.x_offset = 0.0

        if not offset_cfg_path.is_file():
            raise FileNotFoundError(
                "找不到偏移文件: {}".format(
                    offset_cfg_path
                )
            )

        with open(
            offset_cfg_path,
            "r",
            encoding="utf-8"
        ) as f:

            values = [
                line.strip()
                for line in f
                if line.strip()
            ]

        if len(values) < 2:
            raise ValueError(
                "offset.txt必须包含两个浮点数"
            )

        # 沿用参考程序的读取顺序
        self.offset = float(values[0])
        self.x_offset = float(values[1])

        print("Y方向补偿:", self.offset)
        print("X方向补偿:", self.x_offset)

        print("垃圾识别分拣系统初始化完成")

    # ========================================================
    # 3. 获取垃圾类别及位置坐标
    # ========================================================

    def get_pos(self):
        """
        对摄像头图像执行YOLOv5推理。

        返回：
            msg:
                {
                    "Blue": (x, y),
                    "Red": (x, y)
                }

        注意：
            坐标计算公式沿用参考程序，
            需要实际相机标定。
        """

        if self.frame is None:
            return {}

        # 复制原始图像
        img = self.frame.copy()

        # 调用NPU推理函数
        pred, names, drawed_res = infer_image(
            img,
            self.model,
            self.labels_dict,
            cfg
        )

        # 更新识别图像
        self.frame = drawed_res

        msg = {}

        # 对检测结果进行处理
        if len(pred) > 0:

            cv.putText(
                self.frame,
                "Detection Finished",
                (30, 50),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            # 同一类别只保留置信度最高的检测框
            selected = {}

            for det in pred:

                x1, y1, x2, y2 = det[:4]
                conf = float(det[4])
                cls = int(det[5])

                if cls not in names:
                    continue

                name = names[cls]

                if name not in selected:
                    selected[name] = det

                elif conf > float(selected[name][4]):
                    selected[name] = det

            # 计算物体中心坐标
            for name, det in selected.items():

                x1, y1, x2, y2 = det[:4]

                point_x = int(
                    (x1 + x2) / 2
                )

                point_y = int(
                    (y1 + y2) / 2
                )

                cv.circle(
                    self.frame,
                    (point_x, point_y),
                    5,
                    (0, 0, 255),
                    -1
                )

                # 沿用参考代码中的坐标换算公式
                # 仅适用于对应的相机摆放和标定场景

                a = round(
                    (point_x - 320) / 4000,
                    5
                )

                b = round(
                    ((480 - point_y) / 3000)
                    * 0.8 + 0.19,
                    5
                )

                msg[name] = (a, b)

        # ----------------------------------------------------
        # 发布识别后的图像
        # ----------------------------------------------------

        image_msg = self.bridge.cv2_to_imgmsg(
            self.frame,
            encoding="bgr8"
        )

        self.image_pub.publish(
            image_msg
        )

        return msg

    # ========================================================
    # 4. 垃圾检测主方法
    # ========================================================

    def garbage_run(self, image):
        """
        执行垃圾检测识别。

        参数：
            image: 摄像头获取的BGR图像

        返回：
            frame: 检测后的图像
            msg: 垃圾类别和位置坐标字典
        """

        if image is None:
            return None, {}

        # 调整输入图像尺寸
        self.frame = cv.resize(
            image,
            (IMG_WIDTH, IMG_HEIGHT)
        )

        msg = {}

        # ----------------------------------------------------
        # 模型预热
        # ----------------------------------------------------

        if self.garbage_index < WARMUP_INDEX:

            cv.putText(
                self.frame,
                "Model Loading...",
                (190, 50),
                cv.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            self.garbage_index += 1

            return self.frame, msg

        # ----------------------------------------------------
        # 执行垃圾识别
        # ----------------------------------------------------

        try:

            msg = self.get_pos()

            print("检测结果:", msg)

        except Exception as e:

            print(
                "垃圾检测失败:",
                str(e)
            )

        self.msg = msg

        return self.frame, msg

    # ========================================================
    # 5. ROS 2逆运动学服务
    # ========================================================

    def server_joint(self, posxy):
        """
        请求ROS 2逆运动学服务。

        参数：
            posxy: 目标物体位置(x, y)

        返回：
            joints: 机械臂关节角度
        """

        if posxy is None or len(posxy) != 2:
            print("物体坐标不正确")
            return None

        print("目标坐标:", posxy)

        # ----------------------------------------------------
        # 等待逆运动学服务
        # ----------------------------------------------------

        if not self.client.wait_for_service(
            timeout_sec=3.0
        ):

            print(
                "逆运动学服务trial_service未启动"
            )

            return None

        # ----------------------------------------------------
        # 创建服务请求
        # ----------------------------------------------------

        request = Kinemarics.Request()

        # X方向补偿
        request.tar_x = float(
            posxy[0] + self.x_offset
        )

        # Y方向补偿
        request.tar_y = float(
            posxy[1] + self.offset
        )

        # 请求逆运动学
        request.kin_name = "ik"

        # ----------------------------------------------------
        # 发送服务请求
        # ----------------------------------------------------

        try:

            future = self.client.call_async(
                request
            )

            rclpy.spin_until_future_complete(
                self.node,
                future,
                timeout_sec=5.0
            )

            if not future.done():
                print("逆运动学服务请求超时")
                return None

            response = future.result()

            if response is None:
                print("逆运动学服务没有返回结果")
                return None

            # ------------------------------------------------
            # 获取机械臂关节角度
            # ------------------------------------------------

            joints = [
                float(response.joint1),
                float(response.joint2),
                float(response.joint3),
                float(response.joint4),
                float(response.joint5)
            ]

            # ------------------------------------------------
            # 关节角度修正
            # ------------------------------------------------

            if joints[2] < 0:

                joints[1] += joints[2] / 2

                joints[3] += joints[2] * 3 / 4

                joints[2] = 0

            # garbage_grap.py需要六个关节角度
            # 第六个为夹爪初始角度
            joints.append(30.0)

            # 检查计算结果是否合法
            self.grap_move._check_joints(
                joints
            )

            print(
                "逆运动学求解结果:",
                joints
            )

            return joints

        except Exception as e:

            print(
                "逆运动学计算失败:",
                str(e)
            )

            return None

    # ========================================================
    # 6. 控制机械臂垃圾分拣
    # ========================================================

    def garbage_grap(self, msg, xy=None):
        """
        控制机械臂抓取并投放垃圾。

        参数：
            msg:
                垃圾类别和坐标字典
                {
                    "Blue": (x, y),
                    "Green": (x, y)
                }

            xy:
                机械臂返回初始位置时
                第一、第二关节的角度
        """

        # 修改机械臂初始位置
        if xy is not None:

            if len(xy) != 2:
                raise ValueError(
                    "xy必须包含两个关节角度"
                )

            self.xy = list(xy)

        if not msg:
            print("没有检测到可抓取垃圾")
            return False

        # ----------------------------------------------------
        # 蜂鸣器提示
        # ----------------------------------------------------

        if not self.simulate and self.arm is not None:

            self.arm.Arm_Buzzer_On(1)

            sleep(0.5)

        # ----------------------------------------------------
        # 根据物体Y坐标进行排序
        # ----------------------------------------------------

        new_msg = sorted(
            msg.items(),
            key=lambda item: item[1][1]
        )

        print("待分拣垃圾:", new_msg)

        success_count = 0

        # ----------------------------------------------------
        # 依次执行垃圾分拣
        # ----------------------------------------------------

        for name, posxy in new_msg:

            print(
                "开始处理垃圾:",
                name
            )

            # 1. 请求逆运动学
            joints = self.server_joint(
                posxy
            )

            if joints is None:

                print(
                    "{}无法获取有效关节角度".format(name)
                )

                continue

            # 2. 调用机械臂抓取程序
            try:

                result = self.grap_move.arm_run(
                    name,
                    joints
                )

                if result:
                    success_count += 1

            except Exception as e:

                print(
                    "{}抓取动作失败: {}".format(
                        name,
                        e
                    )
                )

                # 异常时停止后续分拣
                break

        # ----------------------------------------------------
        # 机械臂返回初始位置
        # ----------------------------------------------------

        joints_0 = [
            self.xy[0],
            self.xy[1],
            0,
            0,
            90,
            30
        ]

        print(
            "准备返回初始位置:",
            joints_0
        )

        # 需要先确认真实机械臂的安全返回路径
        if self.simulate:

            print(
                "[模拟] 返回初始位置:",
                joints_0
            )

        else:

            # 真实机械臂返回初始位置
            self.grap_move._write6(
                joints_0,
                1000
            )

        print(
            "分拣流程结束，已执行:",
            success_count
        )

        return success_count > 0

    # ========================================================
    # 7. 释放ROS资源
    # ========================================================

    def close(self):
        """
        关闭ROS节点并释放资源。
        """

        if hasattr(self, "node"):
            self.node.destroy_node()

        print("垃圾分拣程序已关闭")