# API 兼容性核对

依据：原始 RobotArm_Core_Code.zip 中 smart_main.py、2026-11-27 聊天记录图片 2/4/5/6/8、上一版 Windows 更新包。
- GET /api/status：保留 status、real_mode、accepting、busy、detections、last_voice、last_result、gesture_enabled=false、logs、records；新增字段允许旧客户端忽略。
- GET /api/snapshot.jpg：模拟与 Atlas 均返回 image/jpeg。模拟画面为预渲染状态帧，不是摄像头。
- POST /api/command：原有 SORT_ONE / SORT_ALL / SORT_RED / SORT_BLUE / SORT_GREEN / SORT_YELLOW 不变；请求 {"intent":"SORT_RED"}；接受 202、拒绝 409。
- GET /api/logs：{"events":[...]}，日志页面直接调用。
- GET /api/records：{"records":[...]}，抓取记录页面直接调用。保留 time/round_id/intent/source/color/position/mode/outcome。
- POST /api/pause：停止接收新任务，不是硬件急停。
- POST /api/resume：原版无条件 200；更新版忙碌时 409，避免任务重入，属有意安全差异。
- POST /api/gesture：保留 501 禁用占位；不提供手势 UI，不进行识别。
- X-Control-Token：原有鉴权头；缺失/错误 401。
- 扩展：GRIP_CLOSE / GRIP_OPEN、POST /api/voice {"enabled":true/false}，需要更新版 Atlas 后端；POST /api/sim/reset 和 /api/sim/voice 仅 Windows 模拟。
- 原始 Atlas API 未提供 GET /，原设计为 PC 单独前端。更新版支持同源网页；也可通过连接设置使用原始 API（需设置 CORS），缺少扩展时禁用相应按钮。
- 真实识别默认网页开关关闭、固定短语白名单，不使用原意图解析回退，属有意行为差异；保留“启动”指令。
- 模拟数据坐标是像素，实际 Atlas 坐标按原始后端返回原样展示，不混同。
- 实际抓取成功、Atlas 摄像头和 WeNet 麦克风需现场验证。
