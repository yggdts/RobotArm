# RobotArm UI 增量更新包

本包基于你上传的 RobotArm_Core_Code.zip 中的 smart_main.py 制作。
只覆盖 smart_main.py 并新增 dashboard.html；不覆盖机械臂驱动、模型、标定、ROS 服务及语音模型。
建议先在原设备确认源文件版本一致，并备份；如果设备上的 smart_main.py 与上传版本不同，应先比较差异再覆盖。

## 1. Atlas 安装（Linux / Bash）
将本 ZIP 放到 Atlas 的 /home/HwHiAiUser/RobotArm/ 目录。不要用本 ZIP 替换整个 RobotArm 目录。
在 Atlas 终端运行：

    cd /home/HwHiAiUser/RobotArm
    PKG=ros2_dofbot_ws/src/dofbot_garbage_yolov5/dofbot_garbage_yolov5
    cp -a "$PKG/smart_main.py" "$PKG/smart_main.py.before_ui.$(date +%Y%m%d-%H%M%S)"
    if [ -f "$PKG/dashboard.html" ]; then cp -a "$PKG/dashboard.html" "$PKG/dashboard.html.before_ui.$(date +%Y%m%d-%H%M%S)"; fi
    unzip -o RobotArm_UI_Update.zip 'ros2_dofbot_ws/*' -d .

请确保原工程的下列资源仍然存在：
- $PKG/config/dp.bin（32 bytes，必须是本机标定结果）
- $PKG/config/XYT_config.txt
- $PKG/config/offset.txt
- $PKG/model/yolov5s_bs1.om
- speech_recognition/offline_encoder.om
- speech_recognition/vocab.txt
- 已安装 ROS 2 Humble、项目 ROS 工作空间、Arm_Lib、ais_bench、OpenCV、语音依赖。
- 如果从头编译，还需保留原 ROS resource/dofbot_garbage_yolov5 文件。

## 2. 启动预览
先停止原先的 smart_main 实例，避免相机或端口冲突。根据原项目 setenv.sh：

    cd /home/HwHiAiUser/RobotArm
    conda activate ros-arm-env
    source ros2_dofbot_ws/setenv.sh
    export PYTHONPATH="$PWD/ros2_dofbot_ws/src/dofbot_garbage_yolov5:${PYTHONPATH:-}"
    export ROBOTARM_ROOT="$PWD"
    read -rsp "Control token (at least 16 characters): " DOFBOT_API_TOKEN; echo
    export DOFBOT_API_TOKEN
    python -m dofbot_garbage_yolov5.smart_main --headless --no-mic

令牌由你自己设定，至少 16 个字符，不要上传或公开。若 conda 环境、安装目录与设备实际情况不同，沿用原有可运行的启动方法。
预览仍需要 Atlas、视觉 OM 模型、相机、标定文件和 ROS Python 依赖；不是无硬件 UI 模拟。
预览不会调用真实舵机。原有预览分拣只做检测和记录，不会发送实际抓取动作。

## 3. Windows 网页连接
在 Windows PowerShell 中另开一个窗口，将 IP 改为 Atlas 实际 IP：

    $AtlasIP = "请替换为实际IP"
    ssh -N -L 8765:127.0.0.1:8765 "HwHiAiUser@$AtlasIP"

保持 SSH 窗口打开，浏览器访问 http://127.0.0.1:8765/
输入刚才设置的控制令牌并点击连接。
无需 npm、Vue、Flask 或额外前端服务。后端默认只监听 Atlas 的 127.0.0.1。

## 4. 语音与真实机械臂测试
首先确认预览模式、识别画面及接口正常。停止预览程序（Ctrl+C），根据实际麦克风设备执行 arecord -l，移除 --no-mic 并指定正确设备。例如：

    python -m dofbot_garbage_yolov5.smart_main --headless --mic-device plughw:0,0

网页中点击“启用语音指令”后，使用“启动”“红色分类”等明确短语。语音默认关闭；任务执行期间不会监听。
语音仅接受固定白名单，不使用原先宽松的关键词回退；“暂停”“停止”“停止分类”仅在监听时暂停新任务。
如果要测试真实分拣，需要在另一个已加载 ROS 环境的 Atlas 终端确认逆运动学服务：

    ros2 service list
    ros2 service type /trial_service

如果尚未启动，请沿用原工程的服务启动方法。源码 CMakeLists.txt 中定义的可执行文件是 dofbot_server，可尝试：

    ros2 run dofbot_moveit dofbot_server

此命令是否需额外 URDF/MoveIt 参数依实际部署；需现场确认 /trial_service 存在且正常。
只有在工作区域清空、相机标定有效、硬件限位及物理停止手段可用、现场有人监护的条件下，才停止预览并启动：

    python -m dofbot_garbage_yolov5.smart_main --headless --real --mic-device plughw:0,0

建议先在机械臂静止、安全姿态下单独测试空夹爪（先打开，再夹紧，再打开），再测试单个颜色的分拣。
夹紧和打开沿用原驱动角度 130/30 度，并且只控制第 6 舵机。请先确认实际硬件的角度和夹爪行程。
不要把手伸入夹爪或运动范围。软件“暂停新任务”不是急停，不会中断已开始的底层动作；断开浏览器也不会中断当前动作。
本版本不新增全关节复位按钮，因为安全复位路径未验证。原有分拣内部返回姿态保持不变。
同色多个方块仍沿用原检测字典，每轮不能保证全部分拣；运动期间相机可能保留上一帧。
连接状态代表 API 和驱动初始化，不代表舵机反馈已验证。动作返回不等于抓取成功。

## 5. 验证范围
已通过 Python 和 JavaScript 语法检查、本地 HTTP API、令牌拒绝、夹紧/释放模拟驱动、任务互斥、暂停/恢复和语音开关测试。
未执行 Atlas 真机、ROS 服务、NPU、摄像头、麦克风和舵机联调，也未进行浏览器视觉验收。
如启动报错，请提供完整终端输出（注意不要暴露控制令牌），无需再次上传整个项目。
