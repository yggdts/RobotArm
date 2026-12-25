
# -*- coding: utf-8 -*-
"""
smart_main.py

DOFBOT Smart Garbage Sorting
Atlas 200I DK A2 + YOLOv5 + WeNet + ROS2

Keyboard:
    s = sort one visible block
    d = sort all currently visible blocks
    q = quit

Voice:
    Always listen while idle.
    Recognize sorting instructions with WeNet.

Features:
    - Camera window stays open
    - YOLO model stays initialized
    - Keyboard and voice controls coexist
    - One task processes only current blocks
    - Return to standby after each task
    - Voice RMS diagnostics

Safety:
    Default simulation mode.
    Real robot requires --real.
    Every real movement needs confirmation.
    No software key is an emergency stop.
"""

import sys
import os
import gc
import time
import math
import wave
import queue
import tty
import termios
import select
import inspect
import threading
import subprocess
import argparse

from pathlib import Path
from collections import deque

import cv2 as cv
import numpy as np


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(
    "/home/HwHiAiUser/RobotArm"
)

PACKAGE_DIR = Path(__file__).resolve().parent

SPEECH_DIR = ROOT / "speech_recognition"
CONFIG_DIR = PACKAGE_DIR / "config"

DP_PATH = CONFIG_DIR / "dp.bin"
XYT_PATH = CONFIG_DIR / "XYT_config.txt"

MIC_WAV = SPEECH_DIR / "live_command.wav"

CAMERA_ID = 0
IMAGE_SIZE = (640, 480)

WINDOW_NAME = "DOFBOT Smart Sorting"

STABLE_FRAMES = 7
POSITION_TOLERANCE = 0.003

INITIAL_SCAN_FRAMES = 15
INITIAL_MIN_HITS = 3

TARGET_TIMEOUT = 20.0

MIC_DEVICE = "plughw:0,0"
MIC_RATE = 16000
MIC_THRESHOLD = 600
MIC_NOISE_RATIO = 1.5

COLORS = (
    "Red",
    "Blue",
    "Green",
    "Yellow"
)

ALLOWED_INTENTS = {
    "SORT_ALL",
    "SORT_RED",
    "SORT_BLUE",
    "SORT_GREEN",
    "SORT_YELLOW"
}

if str(SPEECH_DIR) not in sys.path:
    sys.path.insert(0, str(SPEECH_DIR))

from intent_parser import parse_intent


# ============================================================
# 2. Camera calibration
# ============================================================

def load_calibration():

    values = {}

    with open(XYT_PATH, "r") as file:

        for line in file:

            if "=" not in line:
                continue

            key, value = line.split("=", 1)

            values[key.strip()] = int(
                value.strip()
            )

    xy = [
        values["x"],
        values["y"]
    ]

    dp = np.fromfile(
        str(DP_PATH),
        dtype=np.int32
    )

    if dp.size != 8:
        raise RuntimeError(
            "Invalid dp.bin calibration"
        )

    dp = dp.reshape(4, 2)

    print("Calibration xy:", xy)
    print("Calibration dp:", dp.tolist())

    return xy, dp


def perspective_transform(dp, image):

    corners = [None, None, None, None]

    for point in dp:

        x, y = point

        if x < 320 and y < 240:
            corners[0] = point

        elif x < 320 and y > 240:
            corners[1] = point

        elif x > 320 and y > 240:
            corners[2] = point

        elif x > 320 and y < 240:
            corners[3] = point

    if any(p is None for p in corners):
        raise RuntimeError(
            "Invalid perspective points"
        )

    src = np.float32(corners)

    dst = np.float32([
        [0, 0],
        [0, 480],
        [640, 480],
        [640, 0]
    ])

    matrix = cv.getPerspectiveTransform(
        src,
        dst
    )

    return cv.warpPerspective(
        image,
        matrix,
        IMAGE_SIZE
    )


# ============================================================
# 3. Keyboard
# ============================================================

class Keyboard:

    def __init__(self):

        self.fd = None
        self.old = None
        self.active = False

    def start(self):

        if self.active:
            return

        if not sys.stdin.isatty():
            print(
                "Terminal keyboard unavailable"
            )
            return

        self.fd = sys.stdin.fileno()

        self.old = termios.tcgetattr(
            self.fd
        )

        tty.setcbreak(self.fd)

        self.active = True

    def stop(self):

        if not self.active:
            return

        termios.tcsetattr(
            self.fd,
            termios.TCSADRAIN,
            self.old
        )

        self.active = False

    def read(self):

        if not self.active:
            return None

        ready, _, _ = select.select(
            [sys.stdin],
            [],
            [],
            0
        )

        if not ready:
            return None

        return sys.stdin.read(1).lower()


# ============================================================
# 4. Microphone listener
# ============================================================

class LiveMicrophone:

    def __init__(
        self,
        device=MIC_DEVICE,
        threshold=MIC_THRESHOLD,
        noise_ratio=MIC_NOISE_RATIO
    ):

        self.device = device

        self.threshold = float(threshold)
        self.noise_ratio = float(noise_ratio)

        self.rate = MIC_RATE

        # 100 ms of 16-bit mono audio.
        self.chunk_bytes = 3200

        self.events = queue.Queue(
            maxsize=2
        )

        self.stop_event = threading.Event()
        self.pause_event = threading.Event()

        self.process = None
        self.thread = None

        self.error = None

        self.stderr_file = None

        self.log_path = (
            "/tmp/dofbot_arecord_error.log"
        )

    def start(self):

        self.stderr_file = open(
            self.log_path,
            "w"
        )

        command = [
            "arecord",
            "-q",
            "-D", self.device,
            "-f", "S16_LE",
            "-r", str(self.rate),
            "-c", "1",
            "-t", "raw"
        ]

        try:

            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=self.stderr_file,
                bufsize=0
            )

        except Exception:

            self.stderr_file.close()
            self.stderr_file = None
            raise

        self.thread = threading.Thread(
            target=self._loop,
            daemon=True
        )

        self.thread.start()

        print("Microphone started:", self.device)

    def _read_chunk(self):

        data = bytearray()

        while len(data) < self.chunk_bytes:

            if self.stop_event.is_set():
                return None

            part = self.process.stdout.read(
                self.chunk_bytes - len(data)
            )

            if not part:
                return None

            data.extend(part)

        return bytes(data)

    def _loop(self):

        preroll = deque(maxlen=5)

        frames = []

        speaking = False
        start_count = 0
        silence_count = 0

        noise_values = deque(
            maxlen=30
        )

        noise_floor = 0.0

        last_debug = time.monotonic()

        try:

            while not self.stop_event.is_set():

                raw = self._read_chunk()

                if raw is None:

                    if not self.stop_event.is_set():

                        code = self.process.poll()

                        self.stderr_file.flush()

                        details = Path(
                            self.log_path
                        ).read_text(
                            errors="replace"
                        )

                        raise RuntimeError(
                            "arecord ended code={} {}"
                            .format(
                                code,
                                details[-800:]
                            )
                        )

                    break

                if self.pause_event.is_set():

                    frames = []
                    preroll.clear()

                    speaking = False
                    start_count = 0
                    silence_count = 0

                    continue

                samples = np.frombuffer(
                    raw,
                    dtype=np.int16
                ).astype(np.float32)

                rms = math.sqrt(
                    float(
                        np.mean(samples * samples)
                    )
                )

                if len(noise_values) < 10:

                    noise_values.append(rms)
                    continue

                if not speaking:

                    # Update ambient noise estimate only
                    # when the chunk looks like background.
                    if (
                        rms < max(
                            self.threshold,
                            noise_floor * 2.5
                        )
                        or noise_floor == 0
                    ):

                        noise_values.append(rms)

                    noise_floor = float(
                        np.median(noise_values)
                    )

                limit = max(
                    self.threshold,
                    noise_floor * self.noise_ratio
                )

                now = time.monotonic()

                if now - last_debug >= 5.0:

                    print(
                        "[MIC] rms={:.0f} "
                        "noise={:.0f} "
                        "threshold={:.0f}"
                        .format(
                            rms,
                            noise_floor,
                            limit
                        ),
                        flush=True
                    )

                    last_debug = now

                if not speaking:

                    preroll.append(raw)

                    if rms >= limit:
                        start_count += 1
                    else:
                        start_count = 0

                    if start_count >= 2:

                        speaking = True

                        frames = list(preroll)

                        silence_count = 0

                        print(
                            "[MIC] Voice detected",
                            flush=True
                        )

                else:

                    frames.append(raw)

                    if rms < limit:
                        silence_count += 1
                    else:
                        silence_count = 0

                    speech_ended = (
                        silence_count >= 8
                    )

                    too_long = (
                        len(frames) >= 70
                    )

                    if speech_ended or too_long:

                        audio = b"".join(frames)

                        seconds = (
                            len(audio) /
                            float(self.rate * 2)
                        )

                        if seconds >= 0.5:

                            try:

                                self.events.put_nowait(
                                    audio
                                )

                                print(
                                    "[MIC] Captured {:.1f}s"
                                    .format(seconds),
                                    flush=True
                                )

                            except queue.Full:
                                pass

                        frames = []
                        preroll.clear()

                        speaking = False
                        start_count = 0
                        silence_count = 0

        except Exception as exc:

            if not self.stop_event.is_set():

                self.error = str(exc)

                print(
                    "[MIC] Error:",
                    self.error,
                    flush=True
                )

    def pause(self):

        self.pause_event.set()
        self.clear_events()

    def resume(self):

        self.clear_events()
        self.pause_event.clear()

    def clear_events(self):

        while True:

            try:
                self.events.get_nowait()

            except queue.Empty:
                break

    def get_audio(self):

        try:
            return self.events.get_nowait()

        except queue.Empty:
            return None

    def save_wav(self, audio):

        MIC_WAV.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with wave.open(
            str(MIC_WAV),
            "wb"
        ) as file:

            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(self.rate)

            file.writeframes(audio)

        return str(MIC_WAV)

    def stop(self):

        self.stop_event.set()
        self.pause_event.set()

        if self.process is not None:

            if self.process.poll() is None:

                self.process.terminate()

                try:
                    self.process.wait(timeout=2)

                except subprocess.TimeoutExpired:

                    self.process.kill()
                    self.process.wait()

        if self.thread is not None:
            self.thread.join(timeout=2)

        if self.process is not None:

            if self.process.stdout is not None:
                self.process.stdout.close()

        if self.stderr_file is not None:
            self.stderr_file.close()

        print("Microphone stopped")


# ============================================================
# 5. WeNet recognition
# ============================================================

def recognize_voice(wav_path):

    from voice_controller import VoiceController

    voice = None

    try:

        voice = VoiceController(
            model_path=str(
                SPEECH_DIR / "offline_encoder.om"
            ),
            vocab_path=str(
                SPEECH_DIR / "vocab.txt"
            ),
            device_id=0
        )

        result = voice.recognize_command(
            str(wav_path)
        )

    finally:

        if voice is not None:
            del voice

        gc.collect()

    print("=" * 55)
    print("Voice text:", result.get("text"))
    print("Voice intent:", result.get("intent"))
    print("=" * 55)

    return result


# ============================================================
# 6. Sorting commands
# ============================================================

def make_command(intent, text=""):

    mapping = {
        "SORT_RED": "Red",
        "SORT_BLUE": "Blue",
        "SORT_GREEN": "Green",
        "SORT_YELLOW": "Yellow"
    }

    return {
        "intent": intent,
        "color": mapping.get(intent),
        "valid": intent in ALLOWED_INTENTS,
        "text": text
    }


def valid_command(command):

    return (
        isinstance(command, dict)
        and command.get("valid", False)
        and command.get("intent") in ALLOWED_INTENTS
    )


def select_targets(detections, command):

    if not valid_command(command):
        return {}

    if command["intent"] == "SORT_ALL":

        return {
            name: position
            for name, position in detections.items()
            if name in COLORS
        }

    color = command.get("color")

    if color in detections:

        return {
            color: detections[color]
        }

    return {}


# ============================================================
# 7. Stable target checker
# ============================================================

class TargetStabilizer:

    def __init__(self):
        self.reset()

    def reset(self):
        self.name = None
        self.anchor = None
        self.positions = []

    def update(self, name, position):

        pos = np.asarray(
            position,
            dtype=np.float64
        )

        if (
            pos.shape != (2,)
            or not np.all(np.isfinite(pos))
        ):
            self.reset()
            return False

        if name != self.name:

            self.name = name
            self.anchor = pos.copy()
            self.positions = [pos.copy()]

            return False

        if (
            np.linalg.norm(pos - self.anchor)
            > POSITION_TOLERANCE
        ):

            self.anchor = pos.copy()
            self.positions = [pos.copy()]

            return False

        self.positions.append(pos.copy())

        if len(self.positions) > STABLE_FRAMES:
            self.positions.pop(0)

        return (
            len(self.positions) >= STABLE_FRAMES
        )

    def position(self):

        if not self.positions:
            return None

        mean = np.mean(
            self.positions,
            axis=0
        )

        return (
            float(mean[0]),
            float(mean[1])
        )


# ============================================================
# 8. Persistent camera and detector
# ============================================================

class VisionSystem:

    def __init__(
        self,
        camera_id,
        real_mode
    ):

        self.camera_id = camera_id
        self.real_mode = real_mode

        self.camera = None
        self.detector = None

        self.xy = None
        self.dp = None

        self.last_image = None
        self.last_detections = {}

    def start(self):

        self.xy, self.dp = load_calibration()

        # Never import original main.py here.
        from .garbage_identify import garbage_identify

        parameters = inspect.signature(
            garbage_identify
        ).parameters

        if "simulate" not in parameters:

            raise RuntimeError(
                "The installed garbage_identify "
                "does not expose simulate mode. "
                "Use the verified newer version "
                "before running smart_main."
            )

        self.detector = garbage_identify(
            simulate=not self.real_mode
        )

        self.camera = cv.VideoCapture(
            self.camera_id
        )

        if not self.camera.isOpened():

            raise RuntimeError(
                "Cannot open camera"
            )

        self.camera.set(
            cv.CAP_PROP_FRAME_WIDTH,
            640
        )

        self.camera.set(
            cv.CAP_PROP_FRAME_HEIGHT,
            480
        )

        cv.namedWindow(
            WINDOW_NAME,
            cv.WINDOW_NORMAL
        )

        print("Camera window opened")

    def read(self):

        ok, frame = self.camera.read()

        if not ok or frame is None:
            raise RuntimeError(
                "Camera frame read failed"
            )

        frame = cv.resize(
            frame,
            IMAGE_SIZE
        )

        frame = perspective_transform(
            self.dp,
            frame
        )

        image, detections = self.detector.garbage_run(
            frame
        )

        if detections is None:
            detections = {}

        self.last_image = image
        self.last_detections = detections

        return image, detections

    def display(self, image, status="READY"):

        if image is None:
            return None

        output = image.copy()

        cv.putText(
            output,
            "Status: {}".format(status),
            (15, 80),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv.putText(
            output,
            "S: One  D: All  Q: Quit",
            (15, 450),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv.imshow(
            WINDOW_NAME,
            output
        )

        key = cv.waitKey(1) & 0xFF

        if key in (
            ord("s"),
            ord("d"),
            ord("q")
        ):
            return chr(key)

        return None

    def flush(self):

        for _ in range(5):
            self.camera.grab()

    def close(self):

        if self.camera is not None:
            self.camera.release()

        cv.destroyAllWindows()

        if self.detector is not None:

            if hasattr(self.detector, "close"):
                self.detector.close()

            else:

                try:
                    self.detector.node.destroy_node()
                    self.detector.node_pub.destroy_node()
                except Exception:
                    pass

                try:
                    import rclpy

                    if rclpy.ok():
                        rclpy.shutdown()

                except Exception:
                    pass

        print("Vision system closed")


# ============================================================
# 9. Scan current targets
# ============================================================

def scan_targets(vision, command):

    counts = {
        name: 0
        for name in COLORS
    }

    positions = {}

    for _ in range(INITIAL_SCAN_FRAMES):

        image, detections = vision.read()

        selected = select_targets(
            detections,
            command
        )

        for name, position in selected.items():

            counts[name] += 1
            positions[name] = position

        key = vision.display(
            image,
            "SCANNING"
        )

        if key == "q":
            return None

    targets = {
        name: positions[name]
        for name in COLORS
        if counts[name] >= INITIAL_MIN_HITS
        and name in positions
    }

    return targets


# ============================================================
# 10. Find stable target
# ============================================================

def find_target(vision, command, name):

    stabilizer = TargetStabilizer()

    start = time.monotonic()

    while (
        time.monotonic() - start
        < TARGET_TIMEOUT
    ):

        image, detections = vision.read()

        selected = select_targets(
            detections,
            command
        )

        if name in selected:

            stable = stabilizer.update(
                name,
                selected[name]
            )

        else:

            stabilizer.reset()
            stable = False

        key = vision.display(
            image,
            "TARGET " + name
        )

        if key == "q":
            return None

        if stable:
            return stabilizer.position()

    print("Target timeout:", name)
    return None


# ============================================================
# 11. Run one sorting round
# ============================================================

def run_sorting(
    vision,
    command,
    one_only,
    real_mode
):

    initial = scan_targets(
        vision,
        command
    )

    if initial is None:
        print("Task cancelled")
        return

    if not initial:

        print("No matching blocks")
        return

    ordered = sorted(
        initial.items(),
        key=lambda item: item[1][1]
    )

    if one_only:
        ordered = ordered[:1]

    completed = []

    print(
        "Current task:",
        [name for name, _ in ordered]
    )

    for name, _ in ordered:

        position = find_target(
            vision,
            command,
            name
        )

        if position is None:

            print("Target unavailable:", name)
            break

        print("Target:", name, position)

        if real_mode:

            if not vision.detector.client.wait_for_service(
                timeout_sec=3.0
            ):

                print("IK service unavailable")
                break

            answer = input(
                "Type YES to grasp {}: ".format(name)
            ).strip()

            if answer != "YES":

                print("Grasp cancelled")
                break

            vision.detector.garbage_grap(
                {name: position},
                vision.xy
            )

            print(
                "Motion function returned:",
                name
            )

        else:

            print(
                "PREVIEW ONLY - would sort:",
                name,
                position
            )

        completed.append(name)

        vision.flush()

    print("Round finished:", completed)
    print(
        "Motion completion does not "
        "prove physical grasp success."
    )


# ============================================================
# 12. Main control
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--real",
        action="store_true"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_ID
    )

    parser.add_argument(
        "--no-mic",
        action="store_true"
    )

    parser.add_argument(
        "--mic-threshold",
        type=int,
        default=MIC_THRESHOLD
    )

    parser.add_argument(
        "--mic-noise-ratio",
        type=float,
        default=MIC_NOISE_RATIO
    )

    args = parser.parse_args()

    if args.real:

        print("REAL ROBOT MODE")

        answer = input(
            "Type ENABLE_REAL to continue: "
        ).strip()

        if answer != "ENABLE_REAL":
            return

    keyboard = Keyboard()

    microphone = None

    vision = VisionSystem(
        args.camera,
        args.real
    )

    try:

        vision.start()

        if not args.no_mic:

            microphone = LiveMicrophone(
                threshold=args.mic_threshold,
                noise_ratio=args.mic_noise_ratio
            )

            try:

                microphone.start()

            except Exception as exc:

                print(
                    "Microphone unavailable:",
                    exc
                )

                microphone.stop()
                microphone = None

        keyboard.start()

        print("=" * 55)
        print("SMART SORTING READY")
        print("Camera window stays open")
        print("s = sort one block")
        print("d = sort all visible blocks")
        print("q = quit")
        print("Speak a sorting instruction anytime")
        print("=" * 55)

        while True:

            if microphone is not None:

                if microphone.error:

                    print(
                        "Microphone disabled:",
                        microphone.error
                    )

                    microphone.stop()
                    microphone = None

            image, detections = vision.read()

            window_key = vision.display(
                image,
                "READY"
            )

            terminal_key = keyboard.read()

            key = (
                window_key
                if window_key is not None
                else terminal_key
            )

            if key == "q":

                print("Exit requested")
                break

            command = None
            one_only = False
            from_voice = False

            if key == "s":

                command = make_command(
                    "SORT_ALL",
                    "keyboard s"
                )

                one_only = True

            elif key == "d":

                command = make_command(
                    "SORT_ALL",
                    "keyboard d"
                )

            elif microphone is not None:

                audio = microphone.get_audio()

                if audio is not None:

                    microphone.pause()

                    print(
                        "[VOICE] Audio received"
                    )

                    try:

                        wav_path = microphone.save_wav(
                            audio
                        )

                        command = recognize_voice(
                            wav_path
                        )

                        from_voice = True

                    except Exception as exc:

                        print(
                            "Voice recognition error:",
                            exc
                        )

                        microphone.resume()

            if command is None:
                continue

            if not valid_command(command):

                print(
                    "No valid sorting command"
                )

                if microphone is not None:
                    microphone.resume()

                continue

            if microphone is not None:
                microphone.pause()

            keyboard.stop()

            try:

                print("=" * 55)
                print(
                    "Selected command:",
                    command["intent"]
                )
                print("=" * 55)

                if from_voice and args.real:

                    answer = input(
                        "Confirm voice task (YES/no): "
                    ).strip()

                    if answer != "YES":

                        print(
                            "Voice task cancelled"
                        )

                        continue

                run_sorting(
                    vision,
                    command,
                    one_only,
                    args.real
                )

            except Exception as exc:

                print(
                    "Sorting error:",
                    exc
                )

            finally:

                keyboard.start()

                if microphone is not None:
                    microphone.resume()

                print()
                print(
                    "READY - waiting for voice "
                    "or keyboard command"
                )

    except KeyboardInterrupt:

        print("Keyboard interrupt")

    finally:

        keyboard.stop()

        if microphone is not None:
            microphone.stop()

        vision.close()

        print("Smart sorting stopped")


if __name__ == "__main__":
    main()