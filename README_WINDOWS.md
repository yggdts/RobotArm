# RobotArm 多页面版（Windows 无硬件模式）
先关闭上一版黑色终端（Ctrl+C），备份原 smart_main.py、dashboard.html、mock_backend.py，再将本包完整解压到 RobotArm 根目录，合并并替换同名文件。保留 simulation_frames 整个目录，不要只复制 HTML。原模型、标定、运动驱动不覆盖。
双击 START_WINDOWS.bat，或执行 python run_windows.py。无需 pip install。复制本次新生成令牌，在网页中连接。推荐 Ctrl+0 恢复浏览器 100% 缩放。
左侧六页：实时监控、机械臂控制、语音识别、分拣记录、运行日志、连接设置。首次进入默认实时监控。使用地址 hash 切换页面，不刷新、不丢失当前令牌。
模拟帧是预渲染 JPEG 状态帧，不是连续物理仿真。记录统计是近期动作记录，非设备实际抓取反馈。
可选浏览器麦克风可能因权限、浏览器、网络失败；not-allowed 请先检查站点权限、Windows 麦克风权限。文字模拟可离线使用。
后续 Atlas 部署参考 README_UI_UPDATE.md。原始 API 兼容性及扩展差异见 API_COMPATIBILITY.md。
如只保留原 Atlas 后端：Windows UI 可用 python run_windows.py --port 8766 启动，Atlas 的 SSH 隧道转发至本机 8765；原 Atlas 启动时设置 --cors-origin http://127.0.0.1:8766；在网页连接设置中填 http://127.0.0.1:8765 并输入 Atlas 令牌。此时旧后端没有夹爪及语音开关扩展，按钮会禁用；真实模式仍须现场安全确认。更新版 Atlas 则可直接使用同源页面。
