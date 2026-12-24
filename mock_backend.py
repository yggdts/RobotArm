# Hardware-free RobotArm simulator. Python standard library only.
import argparse
import json
import queue
import secrets
import threading
import time
import webbrowser
from pathlib import Path
from datetime import datetime
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "ros2_dofbot_ws/src/dofbot_garbage_yolov5/dofbot_garbage_yolov5/dashboard.html"
COLORS = {"Red":"#dd6964", "Blue":"#659ce1", "Green":"#63ba93", "Yellow":"#e5c465"}
NAMES = {"Red":"红色", "Blue":"蓝色", "Green":"绿色", "Yellow":"黄色"}
INTENTS = {"SORT_"+c.upper():c for c in COLORS}
VOICE = {"启动":"SORT_ALL","启动分类":"SORT_ALL","开始分类":"SORT_ALL","开始垃圾分类":"SORT_ALL","全部分类":"SORT_ALL"}
for c,n in NAMES.items():
    VOICE[n] = VOICE[n+"分类"] = "SORT_"+c.upper()
VALID = set(INTENTS) | {"SORT_ONE","SORT_ALL","GRIP_CLOSE","GRIP_OPEN"}
class Simulator:
    def __init__(self, log_dir):
        self.lock = threading.RLock()
        self.commands = queue.Queue(maxsize=1)
        self.logs, self.records = deque(maxlen=60), deque(maxlen=40)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.accepting, self.busy, self.voice_enabled = True, False, False
        self.last_voice, self.last_result = "", ""
        self.status, self.gripper = "READY", "open"
        self.objects = {c:[x,y] for c,(x,y) in zip(COLORS,[(120,325),(240,365),(405,325),(525,365)])}
        self.arm_x, self.arm_y = 320, 225
        self.held = None
        self.running = True
        self.log("SYSTEM","Windows 模拟器已启动；不访问任何真实硬件")
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()
    def append(self, filename, entry):
        with (self.log_dir / filename).open("a",encoding="utf-8") as f:
            f.write(json.dumps(entry,ensure_ascii=False)+"\n")
    def log(self,event,message):
        with self.lock:
            entry = {"time":datetime.now().astimezone().isoformat(timespec="seconds"),"event":event,"message":message,"mode":"SIMULATION"}
            self.logs.append(entry)
            self.append("events.jsonl",entry)
    def snapshot(self):
        with self.lock:
            return dict(status=self.status, real_mode=False, simulation=True, accepting=self.accepting,
                        busy=self.busy, queued=not self.commands.empty(), detections=dict(self.objects),
                        last_voice=self.last_voice,last_result=self.last_result, mic_state="AVAILABLE",
                        voice_enabled=self.voice_enabled, camera_available=True, driver_initialized=True,
                        gripper=self.gripper, gesture_enabled=False, capabilities={"gripper":True,"voice_switch":True}, logs=list(self.logs),records=list(self.records))
    def enqueue(self,intent,source="web"):
        with self.lock:
            if intent not in VALID:return False,"未知指令"
            if not self.accepting:return False,"任务已暂停"
            if self.busy or not self.commands.empty():return False,"已有任务执行或排队"
            self.commands.put_nowait((intent,source))
            self.log("COMMAND",f"{intent} / {source}")
            return True,"模拟任务已接收"
    def pause(self):
        with self.lock:
            self.accepting=False
            while not self.commands.empty():
                self.commands.get_nowait()
            if not self.busy:self.status="PAUSED"
            self.log("CONTROL","暂停新任务；当前已夹取目标完成释放后停止")
    def resume(self):
        with self.lock:
            if self.busy:return False,"等待当前任务返回"
            self.accepting=True
            self.status="READY"
            self.log("CONTROL","恢复接收任务")
            return True,"已恢复"
    def voice(self,enabled):
        with self.lock:
            self.voice_enabled=enabled
            self.log("VOICE","启用模拟语音" if enabled else "关闭模拟语音")
            return True,"语音设置已更新"
    def transcript(self,text):
        with self.lock:
            if not self.voice_enabled:return False,"请先启用语音指令"
            if self.busy or not self.commands.empty():return False,"等待当前任务结束"
            if not self.accepting:return False,"请先恢复任务"
            text=text.strip().rstrip("。！？.!?")
            self.last_voice=text
            self.log("VOICE",f"模拟识别：{text}")
            if text in ("暂停","停止","停止分类"):
                self.pause()
                return True,"已暂停"
            return self.enqueue(VOICE.get(text,""),"simulated_voice")
    def reset(self):
        with self.lock:
            if self.busy or not self.accepting or not self.commands.empty():return False,"请等待任务结束并恢复"
            self.objects={c:[x,y] for c,(x,y) in zip(COLORS,[(120,325),(240,365),(405,325),(525,365)])}
            self.gripper,self.held,self.arm_x,self.arm_y="open",None,320,225
            self.last_result="模拟场景已重置"
            self.log("SIM","重置四个目标；历史记录保留")
            return True,self.last_result
    def stage(self,status,x=None,y=None,gripper=None,held=None,delay=.45):
        with self.lock:
            self.status=status
            if x is not None:self.arm_x=x
            if y is not None:self.arm_y=y
            if gripper is not None:self.gripper=gripper
            self.held=held
        time.sleep(delay)
    def loop(self):
        while self.running:
            with self.lock:
                task=None
                if self.accepting and not self.commands.empty():
                    task=self.commands.get_nowait()
                    self.busy=True
            if task is None:
                time.sleep(.05)
                continue
            intent,source=task
            round_id=datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            try:
                if intent in ("GRIP_CLOSE","GRIP_OPEN"):
                    self.stage("MOVING GRIPPER",gripper="closed" if intent=="GRIP_CLOSE" else "open")
                    result="模拟夹爪夹紧" if intent=="GRIP_CLOSE" else "模拟夹爪释放"
                    self.log("MANUAL",result)
                else:
                    with self.lock:
                        targets=list(self.objects) if intent=="SORT_ALL" else list(self.objects)[:1] if intent=="SORT_ONE" else [INTENTS[intent]]
                    completed=0
                    for color in targets:
                        with self.lock:
                            if not self.accepting:break
                            pos=self.objects.get(color)
                            if pos is None:continue
                        x,y=pos
                        self.stage("SCANNING",delay=.3)
                        self.stage("APPROACHING",x,y-40,"open")
                        with self.lock:
                            if not self.accepting:break
                        self.stage("GRASPING",x,y-15,"closed",color)
                        self.stage("MOVING TO BIN",570,190,"closed",color,delay=.8)
                        self.stage("RELEASING",570,190,"open")
                        with self.lock:
                            self.objects.pop(color,None)
                            rec=dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),round_id=round_id,intent=intent,source=source,color=color,position=pos,outcome="simulated_completed",mode="SIMULATION")
                            self.records.append(rec)
                            self.append("grasps.jsonl",rec)
                            completed+=1
                            self.log("GRASP",NAMES[color]+"：模拟分拣完成")
                        self.stage("RETURNING",320,225,"open",delay=.3)
                    result=f"本次模拟分拣完成 {completed} 个目标"
                with self.lock:self.last_result=result
            except Exception as exc:
                with self.lock:
                    self.last_result="模拟异常："+str(exc)
                    self.accepting=False
            finally:
                with self.lock:
                    self.busy=False
                    self.status="READY" if self.accepting else "PAUSED"
    def image(self):
        with self.lock:
            mask=sum(1<<i for i,c in enumerate(COLORS) if c in self.objects)
            key=f"{mask}_{self.arm_x}_{self.arm_y}_{int(self.gripper=='closed')}_{self.held or 'none'}.jpg"
        return (ROOT / "simulation_frames" / key).read_bytes()

def make_server(sim,port,token,dashboard=DASHBOARD):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,code,body,kind="application/json; charset=utf-8"):
            if isinstance(body,dict):body=json.dumps(body,ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            try:self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass
        def auth(self):
            if not secrets.compare_digest(self.headers.get("X-Control-Token","").encode(),token.encode()):
                self.send(401,{"error":"控制令牌错误"})
                return False
            return True
        def do_GET(self):
            if self.path in ("/","/index.html"):
                try:self.send(200,Path(dashboard).read_bytes(),"text/html; charset=utf-8")
                except OSError:self.send(503,{"error":"dashboard.html 不存在"})
                return
            if not self.auth():return
            if self.path=="/api/status":self.send(200,sim.snapshot())
            elif self.path=="/api/snapshot.jpg":self.send(200,sim.image(),"image/jpeg")
            elif self.path=="/api/logs":self.send(200,{"events":sim.snapshot()["logs"]})
            elif self.path=="/api/records":self.send(200,{"records":sim.snapshot()["records"]})
            else:self.send(404,{"error":"接口不存在"})
        def do_POST(self):
            if not self.auth():return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<=length<=4096:raise ValueError()
                self.connection.settimeout(3)
                body=json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body,dict):raise ValueError()
            except (ValueError, OSError):
                self.send(400,{"error":"无效请求"});return
            if self.path=="/api/command":ok,msg=sim.enqueue(str(body.get("intent","")));code=202
            elif self.path=="/api/pause":sim.pause();ok,msg,code=True,"已暂停新任务",200
            elif self.path=="/api/resume":ok,msg=sim.resume();code=200
            elif self.path=="/api/gesture":self.send(501,{"ok":False,"message":"Gesture recognition not implemented"});return
            elif self.path=="/api/voice" and type(body.get("enabled")) is bool:ok,msg=sim.voice(body["enabled"]);code=200
            elif self.path=="/api/sim/reset":ok,msg=sim.reset();code=200
            elif self.path=="/api/sim/voice" and isinstance(body.get("transcript"),str) and len(body["transcript"])<=60:ok,msg=sim.transcript(body["transcript"]);code=202
            else:self.send(404,{"error":"未知接口或参数错误"});return
            self.send(code if ok else 409,{"ok":ok,"message":msg})
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)

def main():
    parser=argparse.ArgumentParser(description="RobotArm Windows simulation")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    if not DASHBOARD.is_file():raise SystemExit("找不到 dashboard.html，请将更新包完整解压至 RobotArm 目录。")
    token=secrets.token_urlsafe(18)
    sim=Simulator(ROOT/"simulation_logs")
    try:server=make_server(sim,args.port,token)
    except OSError as exc:raise SystemExit(f"端口无法使用：{exc}。可尝试 --port 8766")
    url=f"http://127.0.0.1:{server.server_port}/"
    print("\nRobotArm Windows 模拟模式（不连接任何硬件）")
    print("浏览器地址："+url)
    print("控制令牌："+token)
    print("复制令牌到网页，点击连接。关闭请按 Ctrl+C。\n",flush=True)
    if not args.no_browser:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        sim.running=False
        server.server_close()
if __name__=="__main__":main()
