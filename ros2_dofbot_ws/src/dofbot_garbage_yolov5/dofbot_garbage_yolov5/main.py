
# -*- coding: utf-8 -*-
"""
main.py

DOFBOT智能机械臂垃圾分拣主程序

设备：
    Atlas 200I DK A2
    DOFBOT机械臂
    ROS 2

功能：
    1. 初始化机械臂
    2. 读取相机标定参数
    3. 图像透视变换
    4. YOLOv5垃圾检测
    5. 获取垃圾类别及位置
    6. ROS 2逆运动学求解
    7. 机械臂垃圾抓取和投放
"""

import os
from pathlib import Path
from time import sleep

import cv2 as cv
import numpy as np

try:
    from .garbage_identify import garbage_identify
except ImportError:
    from garbage_identify import garbage_identify


# ============================================================
# 1. 全局变量
# ============================================================

FILE = Path(__file__).resolve()
ROOT = FILE.parent

# 配置目录
cfg_folder = ROOT / "config"

# 透视变换参数文件
dp_cfg_path = cfg_folder / "dp.bin"

# 机械臂初始位置文件
XYT_path = cfg_folder / "XYT_config.txt"

# 默认机械臂初始角度
xy = [90, 135]

# 摄像头参数
CAMERA_ID = 0

IMG_WIDTH = 640
IMG_HEIGHT = 480

# 模型检测稳定帧数
STABLE_FRAMES = 7

# 是否输出透视变换参数
DP_PRINT = False

# 是否开启模拟模式
# True：不驱动机械臂
# False：驱动真实机械臂，需要先完成标定
SIMULATE = False

# 默认禁用自动抓取
# 建议先通过s键人工确认单次抓取
AUTO_GRAB = False

# 机械臂初始位置
joints_0 = None
joints_1 = None


# ============================================================
# 2. 读取XYT_config.txt
# ============================================================

def read_XYT(rf_path):
    """
    读取机械臂初始位置参数。

    文件格式：
        x=90
        y=135

    返回：
        [x, y]
    """

    if not os.path.exists(rf_path):
        raise FileNotFoundError(
            "找不到XYT配置文件: {}".format(rf_path)
        )

    config = {}

    with open(
        rf_path,
        "r",
        encoding="utf-8"
    ) as rf:

        for line in rf:

            line = line.strip()

            if not line or line.startswith("#"):
                continue

            if "=" not in line:
                continue

            key, value = line.split("=", 1)

            config[key.strip()] = value.strip()

    if "x" not in config or "y" not in config:
        raise ValueError(
            "XYT_config.txt必须包含x和y"
        )

    result = [
        int(config["x"]),
        int(config["y"])
    ]

    return result


# ============================================================
# 3. 读取透视变换配置文件
# ============================================================

def read_dp(dp_path):
    """
    从dp.bin中读取4个透视变换顶点。

    dp.bin需要包含8个int32数据，
    对应4个(x,y)坐标。
    """

    if not os.path.exists(dp_path):
        print("未找到透视变换配置文件")
        return None

    try:

        dp = np.fromfile(
            str(dp_path),
            dtype=np.int32
        )

        if dp.size != 8:
            print(
                "dp.bin参数数量不正确，实际:",
                dp.size
            )

            return None

        dp = dp.reshape(4, 2)

        if DP_PRINT:
            print("透视变换参数:")
            print(dp)

        return dp

    except Exception as e:

        print(
            "读取dp.bin失败:",
            str(e)
        )

        return None


# ============================================================
# 4. 定义透视变换方法
# ============================================================

def Perspective_transform(dp, image):
    """
    将摄像头图像进行透视变换。

    参数：
        dp:
            包含4个顶点坐标的数组

        image:
            摄像头获取的BGR图像

    返回：
        Transform_img:
            640x480透视变换图像
    """

    if image is None:
        return None

    # 如果未提供有效标定点，返回原图
    if dp is None or len(dp) != 4:

        return cv.resize(
            image,
            (IMG_WIDTH, IMG_HEIGHT)
        )

    # --------------------------------------------------------
    # 将四个顶点按照位置排序
    # --------------------------------------------------------

    points = np.asarray(
        dp,
        dtype=np.float32
    )

    if points.shape != (4, 2):
        return image

    # 参考原始代码使用的四个角点
    # upper_left, lower_left,
    # lower_right, upper_right

    sums = points.sum(axis=1)
    differences = points[:, 0] - points[:, 1]

    upper_left = points[np.argmin(sums)]
    lower_right = points[np.argmax(sums)]

    upper_right = points[np.argmax(differences)]
    lower_left = points[np.argmin(differences)]

    pts1 = np.float32([
        upper_left,
        lower_left,
        lower_right,
        upper_right
    ])

    # 检查角点是否重复
    if len(np.unique(pts1, axis=0)) != 4:

        print("透视变换四个角点存在重复")

        return image

    # 期望透视变换后的四个顶点
    pts2 = np.float32([
        [0, 0],
        [0, IMG_HEIGHT],
        [IMG_WIDTH, IMG_HEIGHT],
        [IMG_WIDTH, 0]
    ])

    # --------------------------------------------------------
    # 计算透视变换矩阵
    # --------------------------------------------------------

    M = cv.getPerspectiveTransform(
        pts1,
        pts2
    )

    # --------------------------------------------------------
    # 执行透视变换
    # --------------------------------------------------------

    Transform_img = cv.warpPerspective(
        image,
        M,
        (IMG_WIDTH, IMG_HEIGHT)
    )

    return Transform_img


# ============================================================
# 5. 初始化机械臂
# ============================================================

def init_arm(target, xy_angles):
    """
    初始化机械臂到摄像头标定位置。

    参数：
        target:
            garbage_identify实例

        xy_angles:
            第一、第二关节的初始角度
    """

    global joints_0
    global joints_1

    # 初始位置
    joints_0 = [
        xy_angles[0],
        xy_angles[1],
        0,
        0,
        90,
        30
    ]

    # 过渡位置
    joints_1 = [
        xy_angles[0],
        xy_angles[1],
        50,
        50,
        90,
        30
    ]

    print("准备初始化机械臂")

    print("过渡位置:", joints_1)
    print("初始位置:", joints_0)

    # 机械臂运动接口
    controller = target.grap_move

    if SIMULATE:

        print("[模拟] 机械臂初始化")

        print("[模拟] 过渡位置:", joints_1)
        print("[模拟] 初始位置:", joints_0)

        return

    # --------------------------------------------------------
    # 真实机械臂初始化
    # --------------------------------------------------------

    # 注意：实际运行前应先确认过渡路径安全
    controller._write6(
        joints_1,
        1000
    )

    sleep(1)

    controller._write6(
        joints_0,
        1000
    )

    sleep(1)

    print("机械臂初始化完成")


# ============================================================
# 6. 主程序
# ============================================================

def main():

    global xy

    print("=" * 50)
    print("DOFBOT智能机械臂垃圾分拣系统")
    print("=" * 50)

    # --------------------------------------------------------
    # 第一步：读取机械臂初始化参数
    # --------------------------------------------------------

    try:

        xy = read_XYT(
            str(XYT_path)
        )

        print(
            "读取XYT配置成功:",
            xy
        )

    except Exception as e:

        print(
            "读取XYT配置失败:",
            str(e)
        )

        print("使用默认角度:", xy)

        if not SIMULATE:
            print(
                "真实模式要求有效的XYT配置，"
                "程序停止"
            )
            return

    # --------------------------------------------------------
    # 第二步：读取透视变换参数
    # --------------------------------------------------------

    dp = read_dp(
        dp_cfg_path
    )

    if dp is None:

        print(
            "没有有效dp.bin，将使用原始图像"
        )

        if not SIMULATE:
            print(
                "真实抓取需要完成相机透视标定"
            )
            return

    # --------------------------------------------------------
    # 第三步：初始化垃圾识别系统
    # --------------------------------------------------------

    target = None
    capture = None

    try:

        target = garbage_identify(
            simulate=SIMULATE
        )

        print("垃圾识别系统初始化成功")

        # ----------------------------------------------------
        # 第四步：初始化机械臂
        # ----------------------------------------------------

        init_arm(
            target,
            xy
        )

        # ----------------------------------------------------
        # 第五步：打开摄像头
        # ----------------------------------------------------

        capture = cv.VideoCapture(
            CAMERA_ID
        )

        if not capture.isOpened():

            print("摄像头打开失败")

            return

        capture.set(
            cv.CAP_PROP_FRAME_WIDTH,
            IMG_WIDTH
        )

        capture.set(
            cv.CAP_PROP_FRAME_HEIGHT,
            IMG_HEIGHT
        )

        print("摄像头打开成功")

        # ----------------------------------------------------
        # 第六步：定义运行状态
        # ----------------------------------------------------

        stable_count = 0

        last_name = None

        last_msg = {}

        # 同一类别在一次运行期间仅自动抓取一次
        grabbed_classes = set()

        print("开始检测垃圾")
        print("按q退出程序")
        print("按s手动触发一次抓取")

        # ----------------------------------------------------
        # 第七步：循环读取摄像头图像
        # ----------------------------------------------------

        while capture.isOpened():

            ret, image = capture.read()

            if not ret or image is None:

                print("摄像头读取图像失败")

                break

            # 统一图像尺寸
            image = cv.resize(
                image,
                (IMG_WIDTH, IMG_HEIGHT)
            )

            # ------------------------------------------------
            # 执行透视变换
            # ------------------------------------------------

            transform_image = Perspective_transform(
                dp,
                image
            )

            if transform_image is None:
                continue

            # ------------------------------------------------
            # 调用YOLOv5执行垃圾识别
            # ------------------------------------------------

            result_image, msg = target.garbage_run(
                transform_image
            )

            if result_image is None:
                continue

            # ------------------------------------------------
            # 检测结果稳定性判断
            # ------------------------------------------------

            if msg:

                # 优先选择Y坐标最小的目标
                # 与参考代码垃圾抓取排序保持一致
                sorted_msg = sorted(
                    msg.items(),
                    key=lambda item: item[1][1]
                )

                name, pos = sorted_msg[0]

                if name == last_name:

                    stable_count += 1

                else:

                    stable_count = 1

                    last_name = name

                last_msg = {
                    name: pos
                }

            else:

                stable_count = 0

                last_name = None

                last_msg = {}

            # ------------------------------------------------
            # 显示检测状态
            # ------------------------------------------------

            info_text = "Stable: {}/{}".format(
                stable_count,
                STABLE_FRAMES
            )

            cv.putText(
                result_image,
                info_text,
                (20, IMG_HEIGHT - 20),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # 显示识别结果
            cv.imshow(
                "DOFBOT Garbage Sorting",
                result_image
            )

            # ------------------------------------------------
            # 自动抓取
            # ------------------------------------------------

            if (
                AUTO_GRAB
                and stable_count >= STABLE_FRAMES
                and last_name not in grabbed_classes
                and last_msg
            ):

                print(
                    "检测到稳定垃圾目标:",
                    last_msg
                )

                if not SIMULATE:
                    print(
                        "自动抓取已启用，请确保已完成"
                        "相机和机械臂安全标定"
                    )

                result = target.garbage_grap(
                    last_msg,
                    xy
                )

                if result:

                    grabbed_classes.add(
                        last_name
                    )

                stable_count = 0
                last_name = None

            # ------------------------------------------------
            # 键盘控制
            # ------------------------------------------------

            key = cv.waitKey(1) & 0xFF

            # q退出
            if key == ord("q"):

                print("用户退出程序")

                break

            # s手动触发一次抓取
            elif key == ord("s"):

                if (
                    stable_count >= STABLE_FRAMES
                    and last_msg
                ):

                    print(
                        "手动执行垃圾分拣:",
                        last_msg
                    )

                    result = target.garbage_grap(
                        last_msg,
                        xy
                    )

                    if result:
                        grabbed_classes.add(
                            last_name
                        )

                    stable_count = 0
                    last_name = None

                else:

                    print(
                        "未获得稳定的垃圾检测结果"
                    )

    except KeyboardInterrupt:

        print("检测到Ctrl+C，准备退出")

    except Exception as e:

        print(
            "程序运行异常:",
            str(e)
        )

        raise

    finally:

        # ----------------------------------------------------
        # 释放摄像头资源
        # ----------------------------------------------------

        if capture is not None:

            capture.release()

        cv.destroyAllWindows()

        # ----------------------------------------------------
        # 释放ROS节点资源
        # ----------------------------------------------------

        if target is not None:

            target.close()

        print("垃圾分拣程序已退出")


# ============================================================
# 7. 程序入口
# ============================================================

if __name__ == "__main__":

    main()