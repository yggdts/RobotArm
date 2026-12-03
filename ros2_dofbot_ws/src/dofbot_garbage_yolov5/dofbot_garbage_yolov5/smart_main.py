# -*- coding: utf-8 -*-
"""DOFBOT sorting controller + local web dashboard.

PREVIEW by default. --real explicitly authorizes supervised real sorting
without per-grasp YES or a-key. x / API pause block *future* commands only;
they are NOT a hardware emergency stop. Keep a physical E-stop available.

Keys: s one, d all, 1 all, 2 red, 3 blue, 4 green, 5 yellow, x pause,
      r resume, q quit. Voice: exact "启动" starts SORT_ALL.
Web dashboard: / ; manual gripper commands use the same task dispatcher.
"""

import argparse
import gc
import inspect
import json
import secrets
from datetime import datetime
import math
import os
import queue
import select
import subprocess
import sys
import termios
import threading
import time
import tty
import wave
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(os.environ.get("ROBOTARM_ROOT", "/home/HwHiAiUser/RobotArm"))
PKG = Path(__file__).resolve().parent
SPEECH = ROOT / "speech_recognition"
WINDOW = "DOFBOT Smart Sorting"
COLORS = ("Blue", "Green", "Red", "Yellow")
MANUAL = {"GRIP_CLOSE", "GRIP_OPEN"}
KEY_INTENTS = {"1": "SORT_ALL", "2": "SORT_RED", "3": "SORT_BLUE",
               "4": "SORT_GREEN", "5": "SORT_YELLOW"}
INTENTS = {
    "SORT_BLUE": "Blue", "SORT_GREEN": "Green",
    "SORT_RED": "Red", "SORT_YELLOW": "Yellow",
}
if str(SPEECH) not in sys.path:
    sys.path.insert(0, str(SPEECH))


def read_calibration():
    xy_path = PKG / "config" / "XYT_config.txt"
    dp_path = PKG / "config" / "dp.bin"
    values = {}
    for line in xy_path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            values[k.strip()] = int(v.strip())
    dp = np.fromfile(str(dp_path), dtype=np.int32)
    if dp.size != 8:
        raise ValueError("Invalid dp.bin: expected eight int32 numbers")
    return [values["x"], values["y"]], dp.reshape(4, 2)


def rectify(dp, img):
    corners = [None] * 4
    for x, y in dp:
        if x < 320 and y < 240:
            corners[0] = [x, y]
        elif x < 320 and y > 240:
            corners[1] = [x, y]
        elif x > 320 and y > 240:
            corners[2] = [x, y]
        elif x > 320 and y < 240:
            corners[3] = [x, y]
    if any(p is None for p in corners):
        raise ValueError("Perspective calibration points invalid")
    dst = np.float32([[0, 0], [0, 480], [640, 480], [640, 0]])
    mat = cv.getPerspectiveTransform(np.float32(corners), dst)
    return cv.warpPerspective(img, mat, (640, 480))


class Console:
    def __init__(self):
        self.fd = None
        self.old = None

    def start(self):
        if sys.stdin.isatty():
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)

    def read(self):
        if self.fd is not None and select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).lower()
        return None

    def clear(self):
        if self.fd is not None:
            termios.tcflush(self.fd, termios.TCIFLUSH)

    def stop(self):
        if self.fd is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            self.fd = None


class Microphone:
    """Read S16 mono 16-kHz 100-ms chunks and queue complete utterances."""
    def __init__(self, device, threshold, ratio):
        self.device = device
        self.threshold = threshold
        self.ratio = ratio
        self.events = queue.Queue(maxsize=2)
        self.stop_flag = threading.Event()
        self.paused = threading.Event()
        self.thread = None
        self.proc = None
        self.error = None
        self.err_file = None

    def start(self):
        self.err_file = open("/tmp/dofbot_arecord.log", "w")
        cmd = ["arecord", "-q", "-D", self.device, "-f", "S16_LE",
               "-r", "16000", "-c", "1", "-t", "raw"]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=self.err_file, bufsize=0)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        print("Microphone started:", self.device, flush=True)

    def _run(self):
        pre = deque(maxlen=5)
        noise = deque(maxlen=30)
        recording = False
        samples = []
        silence = 0
        consecutive = 0
        try:
            while not self.stop_flag.is_set():
                data = bytearray()
                while len(data) < 3200 and not self.stop_flag.is_set():
                    chunk = self.proc.stdout.read(3200 - len(data))
                    if not chunk:
                        raise RuntimeError("arecord stopped; see /tmp/dofbot_arecord.log")
                    data.extend(chunk)
                if len(data) != 3200:
                    break
                raw = bytes(data)
                if self.paused.is_set():
                    pre.clear()
                    samples = []
                    recording = False
                    silence = 0
                    consecutive = 0
                    continue
                a = np.frombuffer(raw, np.int16).astype(np.float32)
                rms = math.sqrt(float(np.mean(a * a)))
                baseline = float(np.median(noise)) if noise else rms
                limit = max(float(self.threshold), baseline * self.ratio)
                if not recording:
                    if rms < limit:
                        noise.append(rms)
                    pre.append(raw)
                    consecutive = consecutive + 1 if rms >= limit else 0
                    if consecutive >= 2:
                        samples = list(pre)
                        recording = True
                        silence = 0
                        print("[MIC] Voice detected", flush=True)
                else:
                    samples.append(raw)
                    silence = silence + 1 if rms < limit else 0
                    if silence >= 8 or len(samples) >= 70:
                        audio = b"".join(samples)
                        duration = len(audio) / 32000.0
                        if duration >= 0.5:
                            try:
                                self.events.put_nowait(audio)
                                print("[MIC] Captured %.1fs" % duration, flush=True)
                            except queue.Full:
                                pass
                        pre.clear()
                        samples = []
                        recording = False
                        silence = 0
                        consecutive = 0
        except Exception as exc:
            if not self.stop_flag.is_set():
                self.error = str(exc)
                print("[MIC] ERROR:", self.error, flush=True)

    def pop(self):
        try:
            return self.events.get_nowait()
        except queue.Empty:
            return None

    def clear(self):
        while self.pop() is not None:
            pass

    def pause(self):
        self.paused.set()
        self.clear()

    def resume(self):
        self.clear()
        self.paused.clear()

    def save(self, data):
        path = SPEECH / "live_command.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(data)
        return path

    def stop(self):
        self.stop_flag.set()
        self.paused.set()
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            if self.proc.stdout:
                self.proc.stdout.close()
        if self.thread:
            self.thread.join(timeout=2)
        if self.err_file:
            self.err_file.close()


def recognize(wav_path):
    from voice_controller import VoiceController
    controller = None
    try:
        # This zero-argument constructor is verified by the user's tests.
        controller = VoiceController()
        result = controller.recognize_command(str(wav_path))
        if not isinstance(result, dict):
            return {}
        print("Recognized text:", result.get("text", ""), flush=True)
        print("Parsed intent:", result.get("intent", ""), flush=True)
        return result
    finally:
        del controller
        gc.collect()


class Runtime:
    def __init__(self, args):
        self.args = args
        self.commands = queue.Queue(maxsize=1)
        self.lock = threading.RLock()
        self.status = "STARTING"
        self.detections = {}
        self.last_voice = ""
        self.mic_state = "NOT_STARTED"
        self.voice_enabled = False
        self.voice_epoch = 0
        self.last_result = ""
        self.frame_jpg = b""
        self.busy = False
        self.accepting = True
        self.keep_running = True
        self.camera = None
        self.detector = None
        self.xy = None
        self.dp = None
        self.recent_logs = deque(maxlen=250)
        self.recent_records = deque(maxlen=100)
        self.records_dir = Path(args.records_dir)
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.records_dir / "events.jsonl"
        self.grasp_file = self.records_dir / "grasps.jsonl"
        self.log("SYSTEM", "Controller created", mode="REAL" if args.real else "PREVIEW")

    def log(self, event, message, **fields):
        entry = {"time": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "event": event, "message": str(message)}
        entry.update(fields)
        with self.lock:
            self.recent_logs.append(entry)
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print("[{}] {}".format(event, message), flush=True)

    def record_grasp(self, intent, source, color, position, outcome, round_id):
        # 'motion_returned' does not assert a confirmed physical grasp.
        entry = {
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "round_id": round_id, "intent": intent, "source": source,
            "color": color,
            "position": list(position) if position is not None else None,
            "mode": "REAL" if self.args.real else "PREVIEW",
            "outcome": outcome
        }
        with self.lock:
            self.recent_records.append(entry)
            with self.grasp_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.log("GRASP", "{}: {}".format(color, outcome), round_id=round_id)

    def pause_tasks(self):
        with self.lock:
            self.accepting = False
            self.voice_epoch += 1
            self.cancel_queue_only()
        self.log("CONTROL", "New tasks paused; running servo motion NOT interrupted")

    def resume_tasks(self):
        with self.lock:
            if self.busy:
                return False
            self.accepting = True
        self.log("CONTROL", "New tasks resumed")
        return True

    def cancel_queue_only(self):
        while True:
            try:
                self.commands.get_nowait()
            except queue.Empty:
                break

    def enqueue(self, intent, source):
        if intent not in ("SORT_ONE", "SORT_ALL", *INTENTS, *MANUAL):
            return False, "Invalid command"
        with self.lock:
            if not self.accepting:
                return False, "Paused"
            if self.busy:
                return False, "Busy"
            try:
                self.commands.put_nowait((intent, source))
            except queue.Full:
                return False, "Another task is queued"
        self.log("COMMAND", "{} via {}".format(intent, source))
        return True, "Accepted"

    def set_voice(self, enabled):
        with self.lock:
            if enabled and self.mic_state != "AVAILABLE":
                return False
            self.voice_enabled = bool(enabled)
            self.voice_epoch += 1
        self.log("VOICE", "Voice commands enabled" if enabled else "Voice commands disabled")
        return True

    def claim_task(self):
        with self.lock:
            if not self.accepting or self.busy:
                return None
            try:
                task = self.commands.get_nowait()
            except queue.Empty:
                return None
            self.busy = True
            return task

    def manual_task(self, intent, source):
        try:
            with self.lock:
                if not self.accepting:
                    self.last_result = "Paused before gripper command"
                    return
            self.set_status("MOVING GRIPPER")
            driver = self.detector.grap_move
            if not driver._move_lock.acquire(blocking=False):
                raise RuntimeError("Arm motion lock busy")
            try:
                angle = driver.grap_joint if intent == "GRIP_CLOSE" else driver.open_joint
                driver._write_servo(6, angle, 500)
            finally:
                driver._move_lock.release()
            self.last_result = ("Gripper command returned (physical result unverified)"
                                if self.args.real else "Gripper preview only")
            self.log("MANUAL", self.last_result, intent=intent, source=source)
        except Exception as exc:
            self.last_result = "ERROR: " + str(exc)
            self.log("ERROR", self.last_result)
            self.pause_tasks()
        finally:
            with self.lock:
                self.busy = False
                self.cancel_queue_only()
                self.status = "READY" if self.accepting else "PAUSED"

    def snapshot(self):
        with self.lock:
            return {
                "status": self.status, "real_mode": bool(self.args.real),
                "accepting": bool(self.accepting), "busy": bool(self.busy),
                "detections": dict(self.detections),
                "last_voice": self.last_voice, "last_result": self.last_result,
                "gesture_enabled": False,
                "capabilities": {"gripper": True, "voice_switch": True},
                "mic_state": self.mic_state, "voice_enabled": self.voice_enabled,
                "queued": not self.commands.empty(),
                "camera_available": bool(self.frame_jpg),
                "driver_initialized": bool(self.detector is not None and
                    (not self.args.real or getattr(self.detector, "arm", None) is not None)),
                "logs": list(self.recent_logs)[-60:],
                "records": list(self.recent_records)[-40:],
            }

    def set_status(self, status):
        with self.lock:
            self.status = status

    def open_vision(self):
        self.xy, self.dp = read_calibration()
        from .garbage_identify import garbage_identify
        params = inspect.signature(garbage_identify).parameters
        # Fail closed; unverified class must never accidentally move hardware.
        if "simulate" not in params:
            raise RuntimeError(
                "Installed garbage_identify does not expose simulate=. "
                "Keep the verified modified version; do not replace it with old upload.")
        self.detector = garbage_identify(simulate=not self.args.real)
        self.camera = cv.VideoCapture(self.args.camera)
        if not self.camera.isOpened():
            raise RuntimeError("Cannot open camera %s" % self.args.camera)
        if not self.args.headless:
            cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
        print("Camera opened", flush=True)

    def vision_tick(self, status="READY"):
        ok, frame = self.camera.read()
        if not ok or frame is None:
            raise RuntimeError("Camera read failed")
        frame = rectify(self.dp, cv.resize(frame, (640, 480)))
        image, detections = self.detector.garbage_run(frame)
        detections = detections or {}
        cv.putText(image, "Status: " + status, (15, 72),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        with self.lock:
            self.detections = {
                color: tuple(float(v) for v in pos)
                for color, pos in detections.items()
                if color in COLORS and len(pos) == 2
            }
            ok_jpg, jpg = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 75])
            if ok_jpg:
                self.frame_jpg = jpg.tobytes()
        if self.args.headless:
            return detections, None
        cv.imshow(WINDOW, image)
        k = cv.waitKey(1) & 255
        if k in [ord(x) for x in "sdqxr12345"]:
            return detections, chr(k)
        return detections, None

    def sample(self, intent, frames=15, min_hits=3, locked_color=None):
        hits = Counter()
        positions = {}
        for _ in range(frames):
            current, _ = self.vision_tick("SCANNING")
            for name, pos in current.items():
                if name not in COLORS:
                    continue
                if locked_color and name != locked_color:
                    continue
                hits[name] += 1
                positions[name] = tuple(pos)
        ordered = sorted(
            ((name, positions[name]) for name in positions if hits[name] >= min_hits),
            key=lambda item: item[1][1])
        if intent == "SORT_ONE":
            ordered = ordered[:1]
        return ordered

    def stable_position(self, color, timeout=16):
        recent = deque(maxlen=7)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            detections, _ = self.vision_tick("TARGET " + color)
            if color not in detections:
                recent.clear()
                continue
            p = np.asarray(detections[color], dtype=np.float64)
            if p.shape != (2,) or not np.all(np.isfinite(p)):
                recent.clear()
                continue
            if recent and np.linalg.norm(p - recent[-1]) > 0.003:
                recent.clear()
            recent.append(p)
            if len(recent) == 7:
                a = np.vstack(recent)
                if np.max(np.linalg.norm(a - np.mean(a, axis=0), axis=1)) < 0.003:
                    m = np.mean(a, axis=0)
                    return float(m[0]), float(m[1])
        return None

    def do_task(self, intent, source):
        with self.lock:
            self.busy = True
        self.set_status("SCANNING")
        round_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-%03d" % (time.monotonic_ns() % 1000)
        self.log("TASK", "Round started", round_id=round_id, intent=intent, source=source)
        results = []
        try:
            selected_color = INTENTS.get(intent)
            candidates = self.sample(intent, locked_color=selected_color)
            self.log("VISION", "Targets found: %s" % (candidates,))
            if not candidates:
                self.last_result = "No matching blocks"
                self.log("TASK", self.last_result, round_id=round_id)
                return
            for color, _ in candidates:
                with self.lock:
                    allowed = self.accepting
                if not allowed:
                    results.append("Paused before next object")
                    break
                p = self.stable_position(color)
                if p is None:
                    self.record_grasp(intent, source, color, None, "target_timeout", round_id)
                    results.append("%s: target timeout" % color)
                    continue
                self.log("VISION", "Stable target: {} {}".format(color, p))
                if self.args.real:
                    with self.lock:
                        allowed = self.accepting
                    if not allowed:
                        self.record_grasp(intent, source, color, p, "paused", round_id)
                        break
                    if not self.detector.client.wait_for_service(timeout_sec=3.0):
                        self.record_grasp(intent, source, color, p, "ik_service_missing", round_id)
                        results.append("%s: IK service missing" % color)
                        break
                    self.set_status("MOVING " + color)
                    self.record_grasp(intent, source, color, p, "motion_started", round_id)
                    try:
                        # Original garbage_grap can swallow internal exceptions.
                        # A return is not evidence that the object was actually grabbed.
                        returned = self.detector.garbage_grap({color: p}, self.xy)
                        outcome = "motion_returned_unverified" if returned else "motion_failed"
                        self.record_grasp(intent, source, color, p, outcome, round_id)
                        results.append("%s: %s" % (color, outcome))
                        if not returned:
                            self.pause_tasks()
                            break
                    except Exception as exc:
                        self.record_grasp(intent, source, color, p,
                                          "motion_error: " + str(exc), round_id)
                        results.append("%s: error" % color)
                        self.pause_tasks()
                        break
                else:
                    self.record_grasp(intent, source, color, p, "preview_only", round_id)
                    results.append("%s: preview" % color)
            self.last_result = "; ".join(results)
        except Exception as exc:
            self.last_result = "ERROR: " + str(exc)
            self.log("ERROR", self.last_result, round_id=round_id)
            self.pause_tasks()
        finally:
            self.log("TASK", "Round finished: " + self.last_result,
                     round_id=round_id)
            with self.lock:
                self.busy = False
                self.cancel_queue_only()
            self.set_status("READY" if self.accepting else "PAUSED")

    def close(self):
        if self.camera:
            self.camera.release()
        if not self.args.headless:
            cv.destroyAllWindows()
        if self.detector:
            if hasattr(self.detector, "close"):
                self.detector.close()
            else:
                try:
                    self.detector.node.destroy_node()
                    self.detector.node_pub.destroy_node()
                    import rclpy
                    if rclpy.ok():
                        rclpy.shutdown()
                except Exception as exc:
                    print("ROS cleanup warning:", exc)



def make_server(runtime, host, port, token, cors_origin=""):
    """Serve a same-origin dashboard and authenticated API.

    Use --api-host 127.0.0.1 with SSH forwarding for production.
    CORS is opt-in for development frontends on another origin.
    """
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def authorized(self):
            received = self.headers.get("X-Control-Token", "")
            return secrets.compare_digest(received.encode("utf-8"), token.encode("utf-8"))

        def origin_allowed(self):
            origin = self.headers.get("Origin", "")
            return bool(cors_origin) and origin == cors_origin

        def cors_headers(self):
            if self.origin_allowed():
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Headers",
                                 "X-Control-Token, Content-Type")
                self.send_header("Access-Control-Allow-Methods",
                                 "GET, POST, OPTIONS")

        def do_OPTIONS(self):
            if not self.origin_allowed():
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(204)
            self.cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def respond(self, code, content, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.cors_headers()
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def json(self, code, data):
            self.respond(code, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                try:
                    data = (PKG / "dashboard.html").read_bytes()
                except OSError:
                    self.json(503, {"error": "dashboard.html missing"})
                    return
                self.respond(200, data, "text/html; charset=utf-8")
                return
            if not self.authorized():
                self.json(401, {"error": "unauthorized"})
                return
            if self.path == "/api/status":
                self.json(200, runtime.snapshot())
            elif self.path == "/api/snapshot.jpg":
                with runtime.lock:
                    data = runtime.frame_jpg
                if not data:
                    self.json(503, {"error": "camera image unavailable"})
                else:
                    self.respond(200, data, "image/jpeg")
            elif self.path == "/api/logs":
                self.json(200, {"events": runtime.snapshot()["logs"]})
            elif self.path == "/api/records":
                self.json(200, {"records": runtime.snapshot()["records"]})
            else:
                self.json(404, {"error": "not found"})

        def do_POST(self):
            if not self.authorized():
                self.json(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 4096:
                    self.json(413, {"error": "request too large"})
                    return
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("JSON object required")
            except (ValueError, json.JSONDecodeError):
                self.json(400, {"error": "invalid JSON"})
                return
            if self.path == "/api/command":
                ok, msg = runtime.enqueue(str(data.get("intent", "")), "web")
                self.json(202 if ok else 409, {"ok": ok, "message": msg})
            elif self.path == "/api/pause":
                runtime.pause_tasks()
                self.json(200, {"ok": True, "message": "New tasks paused; NOT emergency stop"})
            elif self.path == "/api/resume":
                ok = runtime.resume_tasks()
                self.json(200 if ok else 409, {"ok": ok, "message": "Resumed" if ok else "Wait for current task to return"})
            elif self.path == "/api/gesture":
                self.json(501, {"ok": False, "message": "Gesture recognition not implemented"})
            elif self.path == "/api/voice":
                if type(data.get("enabled")) is not bool:
                    self.json(400, {"error": "enabled must be boolean"})
                    return
                ok = runtime.set_voice(data["enabled"])
                self.json(200 if ok else 409, {"ok": ok, "message": "Voice setting updated" if ok else "Microphone unavailable"})
            else:
                self.json(404, {"error": "not found"})

    server = ThreadingHTTPServer((host, port), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    runtime.log("API", "Listening at http://{}:{}/api/status".format(host, port))
    return server


def main():
    ap = argparse.ArgumentParser(description="DOFBOT backend: camera, voice, robot and HTTP API")
    ap.add_argument("--real", action="store_true",
                    help="Enable supervised real sorting directly, without a/YES")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--headless", action="store_true", help="No local OpenCV window")
    ap.add_argument("--no-mic", action="store_true")
    ap.add_argument("--mic-device", default="plughw:0,0")
    ap.add_argument("--mic-threshold", type=float, default=400)
    ap.add_argument("--mic-noise-ratio", type=float, default=1.3)
    ap.add_argument("--api-host", default="127.0.0.1",
                    help="Bind address. Use 0.0.0.0 only on trusted LAN.")
    ap.add_argument("--api-port", type=int, default=8765)
    ap.add_argument("--cors-origin", default="",
                    help="Exact allowed PC frontend origin, e.g. http://localhost:5173")
    ap.add_argument("--api-token", default=os.environ.get("DOFBOT_API_TOKEN", ""))
    ap.add_argument("--records-dir", default=str(ROOT / "logs"))
    args = ap.parse_args()
    if args.api_port and len(args.api_token) < 16:
        ap.error("Set DOFBOT_API_TOKEN (>=16 characters), or run --api-port 0")
    if args.api_host not in ("127.0.0.1", "localhost", "::1"):
        print("[SECURITY] LAN API uses plain HTTP. Use a trusted isolated network "
              "or SSH tunnel; never expose the port to the Internet.", flush=True)
    print("DOFBOT |", "REAL - supervised" if args.real else "PREVIEW", flush=True)
    print("Keys: s one; d/1 all; 2 red; 3 blue; 4 green; 5 yellow; x pause; r resume; q exit",
          flush=True)
    print("Voice commands disabled until enabled in dashboard", flush=True)

    runtime = Runtime(args)
    console = Console()
    mic = None
    server = None
    try:
        runtime.open_vision()
        if args.api_port:
            server = make_server(runtime, args.api_host, args.api_port,
                                 args.api_token, args.cors_origin)
        if not args.no_mic:
            mic = Microphone(args.mic_device, args.mic_threshold, args.mic_noise_ratio)
            try:
                mic.start()
                mic.pause()
                runtime.mic_state = "AVAILABLE"
            except Exception as exc:
                mic.stop()
                mic = None
                runtime.mic_state = "ERROR"
                runtime.log("MIC", str(exc))
        else:
            runtime.mic_state = "DISABLED"
        console.start()
        runtime.set_status("READY")
        runtime.log("SYSTEM", "READY")

        while runtime.keep_running:
            _, window_key = runtime.vision_tick("READY" if runtime.accepting else "PAUSED")
            terminal_key = console.read()
            key = window_key or terminal_key
            if key == "q":
                runtime.log("CONTROL", "Exit requested")
                break
            elif key == "x":
                runtime.pause_tasks()
            elif key == "r":
                runtime.resume_tasks()
            elif key in KEY_INTENTS:
                ok, msg = runtime.enqueue(KEY_INTENTS[key], "keyboard")
                runtime.log("KEY", "Key {}: {}".format(key, msg))
            elif key in ("s", "d"):
                intent = "SORT_ONE" if key == "s" else "SORT_ALL"
                ok, msg = runtime.enqueue(intent, "keyboard")
                runtime.log("KEY", "Key {}: {}".format(key, msg))

            if mic and mic.error:
                runtime.log("MIC", "Disabled: " + mic.error)
                mic.stop()
                mic = None
                runtime.mic_state = "ERROR"
                runtime.set_voice(False)

            if mic:
                with runtime.lock:
                    listen = runtime.voice_enabled and runtime.accepting and not runtime.busy and runtime.commands.empty()
                    voice_epoch = runtime.voice_epoch
                if listen and mic.paused.is_set():
                    mic.resume()
                elif not listen and not mic.paused.is_set():
                    mic.pause()

            if mic and listen:
                audio = mic.pop()
                if audio is not None:
                    mic.pause()
                    try:
                        recognized = recognize(mic.save(audio))
                        transcript = str(recognized.get("text", "")).replace(" ", "").strip()
                        runtime.last_voice = transcript
                        runtime.log("VOICE", "Heard: " + (transcript or "<empty>"))
                        voice_commands = {
                            "启动": "SORT_ALL", "启动分类": "SORT_ALL",
                            "开始分类": "SORT_ALL", "开始垃圾分类": "SORT_ALL",
                            "全部分类": "SORT_ALL",
                            "红色": "SORT_RED", "红色分类": "SORT_RED",
                            "蓝色": "SORT_BLUE", "蓝色分类": "SORT_BLUE",
                            "绿色": "SORT_GREEN", "绿色分类": "SORT_GREEN",
                            "黄色": "SORT_YELLOW", "黄色分类": "SORT_YELLOW",
                        }
                        intent = voice_commands.get(transcript)
                        with runtime.lock:
                            if runtime.voice_enabled and runtime.voice_epoch == voice_epoch and runtime.accepting:
                                if transcript in ("暂停", "停止", "停止分类"):
                                    runtime.pause_tasks()
                                elif intent:
                                    ok, msg = runtime.enqueue(intent, "voice")
                                    runtime.log("VOICE", intent + ": " + msg)
                                else:
                                    runtime.log("VOICE", "Ignored: " + transcript)
                            else:
                                runtime.log("VOICE", "Ignored: voice disabled or paused")
                    except Exception as exc:
                        runtime.log("ERROR", "Voice: " + str(exc))
                    finally:
                        mic.pause()

            task = runtime.claim_task()
            if task is None:
                continue
            intent, source = task
            if mic:
                mic.pause()
            console.clear()
            try:
                if intent in MANUAL:
                    runtime.manual_task(intent, source)
                else:
                    runtime.do_task(intent, source)
            finally:
                time.sleep(0.6)
                if mic:
                    mic.pause()
                console.clear()
                if not args.headless:
                    for _ in range(3):
                        cv.waitKey(1)
    except KeyboardInterrupt:
        runtime.log("SYSTEM", "Keyboard interrupt")
    except Exception as exc:
        runtime.log("ERROR", "Fatal: " + str(exc))
        raise
    finally:
        runtime.pause_tasks()
        console.stop()
        if mic:
            mic.stop()
        if server:
            server.shutdown()
            server.server_close()
        runtime.close()
        runtime.log("SYSTEM", "Stopped")


if __name__ == "__main__":
    main()
