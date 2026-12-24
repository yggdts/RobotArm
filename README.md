# RobotArm — 基于 Atlas 的智能语音与视觉垃圾分类系统

## 1. 项目简介

本项目以 Atlas 开发板和 DOFBOT 机械臂为硬件平台，结合 YOLOv5 颜色目标识别、WeNet 语音识别、ROS 2 运动学服务及 Web 控制界面，实现红、蓝、绿、黄四类目标的识别与自动分拣。

支持预览模式和真实模式、网页控制、语音指令、实时摄像头、任务暂停与恢复及运行日志。独立夹爪控制是否可用取决于实际部署的后端版本。

本文以已联调的设备环境为基准，不是从空白系统安装 Ascend SDK 的教程。ROS 2 发行版、运动学节点启动命令、虚拟环境激活路径及 Windows 网页所在目录需按现场实际配置确认。

## 2. 系统架构

```mermaid
flowchart TD
    B["Windows 浏览器 dashboard.html :8080"] <-->|HTTP + Token| T["Windows SSH 本地转发 :8765"]
    T <-->|SSH| A["Atlas 127.0.0.1:8765"]
    A <--> S["smart_main.py / REST API / 任务调度"]
    C["USB 摄像头"] --> Y["YOLOv5 / Ascend ACL"]
    Y --> S
    M["USB 麦克风"] --> W["WeNet ASR"]
    W --> S
    S --> R["ROS 2 运动学服务"]
    R --> D["DOFBOT 驱动及机械臂"]
```

| 项目 | 配置 |
|---|---|
| Windows 网页地址 | `http://127.0.0.1:8080/dashboard.html` |
| 浏览器 API 地址 | `http://127.0.0.1:8765` |
| Atlas API 监听 | `127.0.0.1:8765` |
| SSH 转发方向 | Windows 本地 8765 → Atlas 回环地址 8765 |
| CORS 允许来源 | `http://127.0.0.1:8080` |
| API 鉴权头 | `X-Control-Token` |
| 音频设备（已联调配置） | `plughw:0,0` |
| 音量触发阈值 | `200` |
| 环境噪声倍率 | `1.3` |

## 3. 目录与运行环境

以下为已知 Atlas 路径与建议整理方式；其他文件以实际项目为准。

```text
RobotArm/
├── README.md
├── .gitignore
├── dashboard.html                 # 建议将 Windows 最新版网页放在仓库根目录
├── speech_recognition/
│   ├── voice_controller.py
│   ├── wenet_asr.py
│   ├── intent_parser.py
│   ├── mic_recorder.py
│   └── live_mic.py
└── ros2_dofbot_ws/
    └── src/
        └── dofbot_garbage_yolov5/
            └── dofbot_garbage_yolov5/
                ├── smart_main.py
                ├── garbage_identify.py
                ├── garbage_grap.py
                ├── config/
                └── model/
                    └── yolov5s_bs1.om   # 本地部署，默认不提交 Git
```

Atlas 项目根目录：`/home/HwHiAiUser/RobotArm`。

### 硬件

- Atlas 开发板、DOFBOT 机械臂及适配电源。
- USB 摄像头、USB 麦克风。
- 红、蓝、绿、黄方块及已标定的分拣区域。
- Windows 控制电脑，与 Atlas 网络可达。

### 软件

- Atlas：已配置的 `ros-arm-env` Python 环境、ROS 2、Ascend ACL/适配驱动、YOLOv5 OM 模型、WeNet 模型、ALSA、机械臂驱动。
- Windows：Python 3、MobaXterm 或 OpenSSH、现代浏览器、Git（用于版本管理）。

不要为解决单一识别问题随意升级 Atlas 的 TensorFlow、Ascend 或 ROS 2 环境。依赖版本应从原设备记录，不能用未经验证的版本替代。

### 首次部署或变更源码

保留已有标定文件、机械臂驱动和模型。在 Atlas 使用已配置的终端检查：

```bash
cd /home/HwHiAiUser/RobotArm/ros2_dofbot_ws
python3 --version
echo "$ROS_DISTRO"
python3 -c 'import importlib.util; s=importlib.util.find_spec("dofbot_garbage_yolov5.smart_main"); print(s.origin if s else "NOT FOUND")'
arecord -l
```

确认模块实际指向新版 `smart_main.py`；如果仍指向旧的安装副本，按原有 ROS 工作空间构建方式更新。使用 colcon 的环境可在确认依赖完整后执行：

```bash
colcon build --symlink-install
source install/setup.bash
```

如使用已有构建方案，应优先沿用，避免覆盖设备环境。ROS 2 基础环境及 `ros-arm-env` 需先按原配置加载。

## 4. 标准运行流程

建议保持四个独立终端：Atlas ROS 2 服务、Atlas Python 后端、Windows SSH 隧道、Windows Web 服务器。

### 4.1 Atlas：启动 ROS 2 运动学服务（终端 A）

在 MobaXterm 中建立 Atlas SSH 会话，使用原项目已验证的 ROS 2 运动学节点启动命令。

**待补充项：** 当前文档尚未获得真实节点的包名、可执行文件名和 ROS 发行版，不能编造具体启动命令。可在原运行终端用 `history` 找到原命令，并在此处补录（注意不要复制含密码或令牌的历史记录）。

在另一已加载相同 ROS 环境的终端检查：

```bash
ros2 node list
ros2 service list -t
```

确认运动学服务已运行且无异常。保持终端 A 开启。

### 4.2 Atlas：配置 Python 后端（终端 B）

使用原来已经激活 `ros-arm-env`、加载 ROS 2 与工作空间的 MobaXterm 终端。

```bash
cd /home/HwHiAiUser/RobotArm/ros2_dofbot_ws
arecord -l
```

确认麦克风的 card 和 device 编号。如果不是 0、0，下面启动命令中的 `plughw:0,0` 应替换为实际地址。

在 Bash 中设置控制令牌（使用自行生成的高强度随机令牌，输入不回显）：

```bash
read -rsp 'Atlas API token: ' DOFBOT_API_TOKEN
echo
export DOFBOT_API_TOKEN
```

不要使用空令牌；不要将真实令牌写入 README、HTML 或 Git 仓库。若重新设置令牌，网页需同步输入新值。

#### 预览模式（首次运行与功能联调推荐）

```bash
python3 -u -m dofbot_garbage_yolov5.smart_main \
  --mic-device plughw:0,0 \
  --api-host 127.0.0.1 \
  --api-port 8765 \
  --cors-origin http://127.0.0.1:8080 \
  --api-token "$DOFBOT_API_TOKEN" \
  --mic-threshold 200 \
  --mic-noise-ratio 1.3
```

预期出现（节选）：

```text
DOFBOT | PREVIEW
Voice: disabled until enabled in web UI; exact phrases only
[ARM] PREVIEW: startup poses logged; no servo commands
[API] Listening at http://127.0.0.1:8765/api/status
Microphone started: plughw:0,0
[SYSTEM] READY
```

不要添加 `--no-mic`，否则语音功能无法使用。预览模式不发送真实抓取动作。

#### 真实模式

仅在预览测试通过、语音误触发检查通过、I2C 通信异常已解决、运动学和标定正确、工作区无人且有现场监护及可靠安全停止手段时启用。

确认当前任务结束后，在终端 B 按 `Ctrl+C` 停止原后端，再执行：

```bash
python3 -u -m dofbot_garbage_yolov5.smart_main \
  --real \
  --mic-device plughw:0,0 \
  --api-host 127.0.0.1 \
  --api-port 8765 \
  --cors-origin http://127.0.0.1:8080 \
  --api-token "$DOFBOT_API_TOKEN" \
  --mic-threshold 200 \
  --mic-noise-ratio 1.3
```

真实模式可能在初始化时产生运动。不要在机械臂通电可动时进入运动范围；暂停新任务和关闭语音均不是硬件急停。保持终端 B 开启。

### 4.3 Windows：建立 SSH 隧道（终端 C）

使用 MobaXterm 的 Tunneling 功能建立本地端口转发：

| 配置项 | 值 |
|---|---|
| 类型 | Local port forwarding |
| 本地端口 | 8765 |
| 本地绑定地址（若可设置） | 127.0.0.1 |
| SSH server | Atlas 实际 IP |
| SSH login | 实际 SSH 登录用户名 |
| SSH port | 22（如果现场使用其他端口，按实际值） |
| Remote server | 127.0.0.1 |
| Remote port | 8765 |

保存并启动隧道。也可以改用 Windows PowerShell 内的 OpenSSH（二选一，不能同时占用同一端口）：

```powershell
$AtlasIP = Read-Host "Atlas IP"
$AtlasUser = Read-Host "SSH username"
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 "$AtlasUser@$AtlasIP"
```

保持该窗口运行；不要把本地控制端口绑定到 `0.0.0.0`。Atlas IP 和 SSH 登录账号需使用实际值。

新开 PowerShell 检查：

```powershell
Test-NetConnection 127.0.0.1 -Port 8765
```

TCP 成功只说明本地端口可连接，仍需进行 API 鉴权测试。

### 4.4 Windows：启动网页服务器（终端 D）

将最新版 `dashboard.html` 保存在 Windows 的项目目录。打开 PowerShell：

```powershell
$WebDir = Read-Host "请输入 dashboard.html 所在的文件夹完整路径"
Set-Location -LiteralPath $WebDir
Get-Item .\dashboard.html
python -m http.server 8080 --bind 127.0.0.1
```

若 Windows 使用 Python Launcher，可将最后一行改为：

```powershell
py -3 -m http.server 8080 --bind 127.0.0.1
```

保持终端 D 运行。浏览器访问：

```text
http://127.0.0.1:8080/dashboard.html
```

不要直接双击 HTML 以 `file://` 打开，也不要将浏览器地址换成 `localhost`，否则可能与已配置的 CORS 来源不一致。

### 4.5 网页连接 Atlas 后端

1. 打开网页的后端连接设置。
2. API 地址填 `http://127.0.0.1:8765`（不附加 `/api/status`）。
3. 输入终端 B 设置的控制令牌。
4. 点击连接，确认 API 已连接、运行模式正确、实时摄像头能够显示。
5. 如果刚更新过网页，按 `Ctrl+F5` 强制刷新。

### 4.6 验证 HTTP 通信

在 Windows 新开 PowerShell：

```powershell
$token = Read-Host "请输入 Atlas API token" -AsSecureString
$headers = @{"X-Control-Token" = ([System.Net.NetworkCredential]::new("", $token)).Password}
Invoke-RestMethod -Uri "http://127.0.0.1:8765/api/status" -Headers $headers -TimeoutSec 10 | ConvertTo-Json -Depth 10
Invoke-RestMethod -Uri "http://127.0.0.1:8765/api/voice" -Headers $headers -TimeoutSec 10 | ConvertTo-Json -Depth 10
Remove-Variable token,headers
```

新版后端已知具有状态查询、语音记录查询及语音开关功能；未取得当前完整源码，语音开关请求体与其他 API 的精确契约需对照 `smart_main.py` 和 `dashboard.html` 补充。

## 5. 功能测试与使用

### 5.1 视觉与网页分拣

在预览模式下放置单个方块，检查摄像头识别颜色及目标位置，点击对应颜色分拣按钮。

预期日志（示例）：

```text
[COMMAND] SORT_BLUE via web
[TASK] Round started
[VISION] Targets found: Blue
[VISION] Stable target: Blue
[GRASP] Blue: preview_only
[TASK] Round finished: Blue: preview
```

`Accepted` 只表示任务已接收，不代表真实抓取已完成。`No matching blocks` 表示当前任务未找到匹配目标。

### 5.2 语音控制

每次重启新版后端后，语音指令默认关闭。进入网页「语音识别」页面，点击「启用语音指令」，对着 Atlas 的 USB 麦克风说话，而不是 Windows 麦克风。

| 功能 | 推荐说出的语音 | 对应指令 |
|---|---|---|
| 全部分类 | 全部分类 | `SORT_ALL` |
| 红色分类 | 红色 | `SORT_RED` |
| 蓝色分类 | 蓝色 | `SORT_BLUE` |
| 绿色分类 | 绿色 | `SORT_GREEN` |
| 黄色分类 | 黄色 | `SORT_YELLOW` |

上述为最新版 UI 展示口令。蓝色语音触发此前已验证；其他颜色及全部分类仍应逐项实机验证。使用严格匹配口令，避免随意增加词语。暂停新任务使用网页按钮，不支持语音暂停。

预期日志（蓝色示例）：

```text
[MIC] Voice detected
[MIC] Captured ...
Recognized text: 蓝色
[VOICE] SORT_BLUE: Accepted
[TASK] Round started
```

如摄像头未发现蓝色方块，可能出现 `No matching blocks`，不代表语音识别失败。关闭网页语音指令后，应验证新语音不会触发任务；它不保证停止已经执行的动作，也不一定物理断开麦克风。

### 5.3 验收清单

| 编号 | 测试项 | 通过标准 |
|---|---|---|
| T01 | API 鉴权 | 正确令牌可访问，错误令牌被拒绝 |
| T02 | 实时摄像头 | 页面正常刷新 |
| T03 | 四色视觉识别 | 颜色和目标坐标正确 |
| T04 | 预览模式网页分拣 | 任务调度正常，无真实运动 |
| T05 | 暂停与恢复 | 暂停期间拒绝新任务 |
| T06 | 麦克风采集 | 实际录音清晰 |
| T07 | 网页语音开关 | 开启可识别，关闭后不触发新任务 |
| T08 | 五种语音口令 | 分别产生对应 SORT 指令 |
| T09 | 误触发测试 | 无关语音、噪声、“不要启动”不触发任务 |
| T10 | 语音反馈 | 文本、指令、记录与实际一致 |
| T11 | 真实单色分拣 | 抓取、搬运、释放、回位正确 |
| T12 | 真实语音分拣 | 正确口令触发对应动作 |
| T13 | 全部分类 | 完成匹配目标的分拣 |
| T14 | 异常处理 | 断连、目标缺失或驱动异常得到合理处理 |

T11–T13 仅在安全条件满足且前置测试通过后进行。此表是验收标准，不表示所有项目已通过。

## 6. 常见问题

| 现象 | 检查方法 |
|---|---|
| 网页无法打开 | 确认终端 D 正在监听 8080 且目录正确 |
| API 未连接 | 检查 SSH 隧道、Atlas 后端及 8765 端口 |
| HTTP 401 | 检查控制令牌是否一致 |
| HTTP 404 | 检查接口路径及是否运行旧后端 |
| 浏览器 CORS 错误 | 核对浏览器来源与 `--cors-origin` 完全一致 |
| 语音按钮灰色 | 检查前后端是否均为支持语音开关的新版，并强制刷新 |
| 语音没有任何日志 | 检查是否在重启后重新启用网页语音 |
| 识别结果为空 | 检查真实录音质量、麦克风输入、WeNet 预处理和解码 |
| 识别有文字但未执行 | 检查严格口令匹配、暂停状态及目标 |
| 检测结果 `{}` | 视觉未检测到目标，不是语音日志 |
| `preview_only` | 正处于预览模式 |
| `I2C error` | 停止真实测试，检查供电、线缆及驱动；不要继续发送舵机指令 |
| 夹爪按钮灰色 | 当前后端可能未实现独立夹爪控制接口 |

### 麦克风独立测试

先关闭语音，待任务结束后停止后端，避免音频设备被占用：

```bash
arecord -l
arecord -D plughw:0,0 -f S16_LE -r 16000 -c 1 -d 5 -t wav /tmp/mic_test.wav
```

录音期间说出颜色口令，通过 MobaXterm SFTP 下载 `/tmp/mic_test.wav` 试听。后端自动录音路径（已知配置）：

```text
/home/HwHiAiUser/RobotArm/speech_recognition/live_command.wav
```

手动录音清晰、自动录音异常时优先检查触发和截断逻辑；两者清晰但识别为空时检查 WeNet。当前参数 200 / 1.3 是之前使用的联调配置，不保证适合其他设备。

## 7. 正常关闭系统

1. 在网页关闭语音，暂停接收新任务。
2. 等待当前任务安全结束；若运动异常，应使用现场安全停止手段。
3. 在 Atlas 后端终端 B 按 `Ctrl+C`。
4. 停止 Windows SSH 隧道、网页服务器。
5. 在不再需要机械臂服务时停止 ROS 2 节点，按设备操作规程安全断电。



## Atlas 后端运行说明

### 1. 运行环境

硬件：
- Atlas 200I DK A2
- DOFBOT 六自由度机械臂
- USB 摄像头
- USB 麦克风（语音模式使用）

软件：
- Python 3
- ROS 2
- Ascend CANN / ACL
- YOLOv5 OM 模型
- WeNet 离线语音识别

本项目的后端运行在 Atlas 开发板上，
Web 前端通过 HTTP API 与后端通信。

### 2. 激活运行环境

在 Atlas 终端中：

```bash
conda activate ros-arm-env

cd /home/HwHiAiUser/RobotArm/ros2_dofbot_ws

source install/setup.bash
```

如果 ROS 2 逆运动学服务尚未启动，
需要先启动提供 trial_service 的节点。

检查服务：

```bash
ros2 service list | grep trial_service
```

### 3. 设置 API Token

Web API 默认使用 8765 端口。

建议使用一个已经保存好的 Token：

```bash
export DOFBOT_API_TOKEN="$(cat /home/HwHiAiUser/RobotArm/config/api_token.txt)"
```

如果是首次配置，先生成 Token 并安全保存。
Token 长度至少为 16 个字符。

不要把真实 Token 提交到 GitHub。

### 4. 启动后端（预览模式）

```bash
python3 -u -m dofbot_garbage_yolov5.smart_main \
  --no-mic
```

不添加 --real 时，默认是预览模式，
不会执行真实机械臂抓取动作。

### 5. 启动真实机械臂（不启用语音）

```bash
python3 -u -m dofbot_garbage_yolov5.smart_main \
  --real \
  --no-mic
```

### 6. 启动真实机械臂（启用语音）

```bash
python3 -u -m dofbot_garbage_yolov5.smart_main \
  --real \
  --mic-threshold 400 \
  --mic-noise-ratio 1.3
```

在支持网页语音开关的后端版本中，
还需要通过前端主动启用语音识别。

### 7. API 连接

后端默认监听：

http://127.0.0.1:8765

状态接口：

GET /api/status

其他主要接口：
- GET /api/snapshot.jpg
- GET /api/voice
- GET /api/logs
- GET /api/records
- POST /api/command
- POST /api/pause
- POST /api/resume
- POST /api/voice

请求需要携带 X-Control-Token 请求头。

注意：127.0.0.1 是 Atlas 本机地址。
从电脑访问时，需要 SSH 端口转发，
或者在可信局域网内进行相应网络配置。

### 8. 关闭 Web API 的独立运行模式

如果不需要网页控制：

```bash
python3 -u -m dofbot_garbage_yolov5.smart_main \
  --real \
  --no-mic \
  --api-port 0
```

该模式不需要设置 API Token。

### 9. 键盘控制

| 按键 | 操作 |
|---|---|
| s | 分拣一个目标 |
| d / 1 | 分拣全部颜色 |
| 2 | 红色 |
| 3 | 蓝色 |
| 4 | 绿色 |
| 5 | 黄色 |
| x | 暂停接收后续任务 |
| r | 恢复接收任务 |
| q | 退出程序 |

### 10. 安全说明

--real 会允许真实机械臂运动，并可能执行
启动时的初始化动作。

运行前应确认机械臂标定、工作空间、
障碍物和运动路径符合实机要求。

软件中的暂停操作不能作为硬件急停。
必须确保物理急停可用。
```
