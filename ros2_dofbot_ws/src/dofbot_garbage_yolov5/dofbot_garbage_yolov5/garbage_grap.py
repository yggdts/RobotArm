
# -*- coding: utf-8 -*-
"""
garbage_grap.py

DOFBOT智能机械臂垃圾分拣控制程序

设备：DOFBOT机械臂 + Atlas 200I DK A2
功能：
1. 初始化机械臂
2. 移动至垃圾位置
3. 夹取垃圾
4. 抬起垃圾
5. 移动至指定垃圾桶
6. 释放垃圾
7. 返回抬起位置

默认模拟运行，确认机械臂安全后可启用真实控制。
"""

from time import sleep
import threading
import math


class garbage_grap_move:

    def __init__(self, simulate=True):
        """
        初始化机械臂。

        simulate=True：模拟动作，不控制真实机械臂
        simulate=False：调用Arm_Lib控制真实机械臂
        """

        # 机械臂是否可执行新任务
        self.move_status = True

        # 防止多个ROS回调同时控制机械臂
        self._move_lock = threading.Lock()

        # 控制模式
        self.simulate = simulate

        # 机械臂实例
        self.arm = None

        if not self.simulate:
            try:
                import Arm_Lib

                self.arm = Arm_Lib.Arm_Device()

                print("DOFBOT机械臂连接成功")

            except Exception as e:
                raise RuntimeError(
                    "DOFBOT机械臂初始化失败: {}".format(e)
                ) from e
        else:
            print("当前为机械臂模拟模式")

        # 夹爪夹紧角度
        self.grap_joint = 130

        # 夹爪打开角度
        self.open_joint = 30

        # 抓取前完全松开角度
        self.release_joint = 0

        # 第五关节固定角度
        self.wrist_joint = 265

        # 机械臂中间抬起位置
        self.joints_uu = [
            90, 80, 50, 50, 265, self.grap_joint
        ]

        # 垃圾类别对应的垃圾桶位置
        # 以下角度来自上传的参考代码
        #self.garbage_positions = {

            # 有害垃圾：红色
        #    "Red": [
        #        45, 50, 20, 60, 265, self.grap_joint
        #    ],

            # 可回收垃圾：蓝色
        #    "Blue": [
        #        27, 75, 0, 50, 265, self.grap_joint
        #   ],

        #    # 厨余垃圾：绿色
        #    "Green": [
        #        147, 75, 0, 50, 265, self.grap_joint
        #    ],

            # 其他垃圾：黄色类别
        #    "Yellow": [
        #       133, 50, 20, 60, 265, self.grap_joint
        #    ]
        #}
        
        # 四种垃圾对应的机械臂投放位置
        # 角度来自实际机械臂调试结果

        self.garbage_positions = {

            # 红色：有害垃圾
            "Red": [
                45, 50, 20, 60, 265, 130
            ],

            # 蓝色：可回收垃圾
            "Blue": [
                35, 75, 0, 45, 265, 130
            ],

            # 绿色：厨余垃圾
            "Green": [
                147, 75, 0, 50, 265, 130
            ],

            # 黄色/灰色：其他垃圾
            "Yellow": [
                132, 55, 20, 50, 265, 130
            ]
        }

        print("垃圾分拣机械臂初始化完成")

    # ======================================================
    # 检查关节角度
    # ======================================================

    def _check_joints(self, joints):
        """
        检查关节角度格式。

        实际关节行程需根据DOFBOT硬件标定。
        """

        if len(joints) != 6:
            raise ValueError(
                "机械臂关节角度必须包含6个数值"
            )

        for index, angle in enumerate(joints):

            if not isinstance(angle, (int, float)):
                raise ValueError(
                    "第{}个关节角度不是数值".format(index + 1)
                )

            if not math.isfinite(angle):
                raise ValueError(
                    "第{}个关节角度不是有限数值".format(
                        index + 1
                    )
                )

            # 按参考代码使用的舵机角度范围检查。
            # 这不是机械臂碰撞安全范围。
            if index == 4:
                min_angle = 0
                max_angle = 270
            else:
                min_angle = 0
                max_angle = 180

            if not min_angle <= angle <= max_angle:
                raise ValueError(
                    "第{}个关节角度{}超出允许范围".format(
                        index + 1, angle
                    )
                )

    # ======================================================
    # 机械臂六关节运动
    # ======================================================

    def _write6(self, joints, move_time=1000):
        """
        控制六个关节同时运动。
        """

        self._check_joints(joints)

        joints = [
            int(angle) for angle in joints
        ]

        if self.simulate:
            print(
                "[模拟] 六关节运动:",
                joints
            )

        else:
            self.arm.Arm_serial_servo_write6_array(
                joints,
                int(move_time)
            )

        sleep(move_time / 1000.0)

    # ======================================================
    # 单个舵机运动
    # ======================================================

    def _write_servo(self, servo_id, angle, move_time=500):
        """
        控制单个机械臂舵机。
        """

        if servo_id not in range(1, 7):
            raise ValueError("舵机编号必须在1~6之间")

        max_angle = 270 if servo_id == 5 else 180

        if not 0 <= angle <= max_angle:
            raise ValueError("舵机角度超出范围")

        if self.simulate:
            print(
                "[模拟] 舵机{}移动到{}度".format(
                    servo_id, angle
                )
            )

        else:
            self.arm.Arm_serial_servo_write(
                servo_id,
                int(angle),
                int(move_time)
            )

        sleep(move_time / 1000.0)

    # ======================================================
    # 垃圾抓取及投放动作
    # ======================================================

    def move(self, joints, joints_down):
        """
        控制机械臂完成一次垃圾抓取和投放。

        参数：
            joints:
                物体抓取位置的关节角度

            joints_down:
                对应垃圾桶投放位置的关节角度
        """

        self._check_joints(joints)
        self._check_joints(joints_down)

        # 抓取动作中的中间抬起位置
        joints_uu = list(self.joints_uu)

        # 垃圾桶上方的抬起位置
        joints_up = [
            joints_down[0],
            80,
            50,
            50,
            265,
            self.open_joint
        ]

        print("开始执行垃圾分拣动作")

        # --------------------------------------------------
        # 1. 机械臂抬起
        # --------------------------------------------------

        print("步骤1：机械臂移动到抬起位置")

        self._write6(
            joints_uu,
            1000
        )

        # --------------------------------------------------
        # 2. 松开夹爪
        # --------------------------------------------------

        print("步骤2：打开机械臂夹爪")

        self._write_servo(
            6,
            self.release_joint,
            500
        )

        # --------------------------------------------------
        # 3. 移动到垃圾位置
        # --------------------------------------------------

        print("步骤3：机械臂移动到垃圾位置")

        self._write6(
            joints,
            500
        )

        # --------------------------------------------------
        # 4. 抓取垃圾
        # --------------------------------------------------

        print("步骤4：夹紧夹爪，抓取垃圾")

        self._write_servo(
            6,
            self.grap_joint,
            500
        )

        # --------------------------------------------------
        # 5. 抬起垃圾
        # --------------------------------------------------

        print("步骤5：抬起垃圾")

        self._write6(
            joints_uu,
            1000
        )

        # --------------------------------------------------
        # 6. 旋转到对应垃圾桶方向
        # --------------------------------------------------

        print("步骤6：旋转到对应垃圾桶方向")

        self._write_servo(
            1,
            joints_down[0],
            500
        )

        # --------------------------------------------------
        # 7. 移动到垃圾桶投放位置
        # --------------------------------------------------

        print("步骤7：移动到垃圾桶位置")

        self._write6(
            joints_down,
            1000
        )

        # --------------------------------------------------
        # 8. 松开夹爪，释放垃圾
        # --------------------------------------------------

        print("步骤8：释放垃圾")

        self._write_servo(
            6,
            self.open_joint,
            500
        )

        # --------------------------------------------------
        # 9. 机械臂抬起
        # --------------------------------------------------

        print("步骤9：机械臂返回抬起位置")

        self._write6(
            joints_up,
            1000
        )

        print("本次垃圾投放动作完成")

        return True

    # ======================================================
    # 根据垃圾类别执行分拣
    # ======================================================

    def arm_run(self, name, joints):
        """
        根据识别到的垃圾类别执行机械臂移动。

        参数：
            name:
                垃圾类别名称
                Red、Blue、Green、Yellow

            joints:
                逆运动学计算得到的抓取关节角度

        返回：
            True：动作执行流程完成
            False：类别未知或机械臂正忙
        """

        # 检查垃圾类别
        if name not in self.garbage_positions:

            print(
                "无法识别垃圾类别:",
                name
            )

            return False

        # 不允许同时执行多个动作
        if not self._move_lock.acquire(blocking=False):

            print("机械臂正在分拣其他垃圾")

            return False

        self.move_status = False

        try:

            # 复制关节角度
            joints = list(joints)

            self._check_joints(joints)

            print(
                "识别到垃圾类别:",
                name
            )

            # 根据参考代码微调抓取位置
            joints[1] = joints[1] + 0

            if name == "Yellow":
                joints[3] = joints[3] + 0

            # 固定第五关节
            joints[4] = self.wrist_joint

            # 抓取前夹爪角度
            joints[5] = self.open_joint

            self._check_joints(joints)

            # 获取目标垃圾桶关节角度
            joints_down = list(
                self.garbage_positions[name]
            )

            print(
                "目标抓取角度:",
                joints
            )

            print(
                "目标垃圾桶角度:",
                joints_down
            )

            # 执行完整垃圾分拣动作
            result = self.move(
                joints,
                joints_down
            )

            if result:
                print(
                    "{}类别垃圾分拣动作执行完成".format(
                        name
                    )
                )

            return result

        finally:

            # 恢复机械臂空闲状态
            self.move_status = True
            self._move_lock.release()


# ============================================================
# 主程序测试
# ============================================================

if __name__ == "__main__":

    # True：模拟运行
    # False：控制真实机械臂，需先完成安全标定
    arm = garbage_grap_move(
        simulate=True
    )

    # 示例抓取关节角度
    # 实际运行需要由逆运动学计算得出
    test_joints = [
        90, 80, 50, 50, 265, 30
    ]

    # 测试蓝色垃圾分拣
    arm.arm_run(
        "Blue",
        test_joints
    )