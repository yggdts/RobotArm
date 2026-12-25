
# -*- coding: utf-8 -*-
"""
smart_main.py

DOFBOT keyboard + live speech sorting.

Controls:
    s = sort one visible block
    d = sort all currently visible blocks
    q = exit

Voice:
    Automatically listen when idle.
    Recognize Chinese sorting commands with WeNet.
    Return to idle after every task.

Default mode:
    Preview only. No grasp command is sent.

Real mode:
    --real
    Requires confirmation before each grasp.

This file does NOT import the original main.py,
because that file starts robot motion and a
camera loop during import.
"""

import os
import sys
import gc
import time
import wave
import math
import queue
import select
import termios
import tty
import threading
import subprocess
import argparse
from pathlib import Path
from collections import deque

import cv2
import numpy as np


# ============================================================
# 1. Paths and settings
# ============================================================

ROOT = Path("/home/HwHiAiUser/RobotArm")
PACKAGE_DIR = Path(__file__).resolve().parent
SPEECH_DIR = ROOT / "speech_recognition"

CONFIG_DIR = PACKAGE_DIR / "config"
DP_PATH = CONFIG_DIR / "dp.bin"
XYT_PATH = CONFIG_DIR / "XYT_config.txt"

MIC_WAV = SPEECH_DIR / "live_command.wav"

CAMERA_ID = 0
IMAGE_SIZE = (640, 480)

STABLE_FRAMES = 7
POSITION_TOLERANCE = 0.003

INITIAL_SCAN_FRAMES = 15
INITIAL_MIN_HITS = 3
TARGET_TIMEOUT = 20.0

MIC_DEVICE = "plughw:0,0"
MIC_RATE = 16000
MIC_THRESHOLD = 900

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

if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from intent_parser import parse_intent


# ============================================================
# 2. Continuous microphone
# ============================================================

class LiveMicrophone:
    """
    Read raw PCM audio from arecord.

    Simple energy-based speech segmentation.

    The microphone runs on a background thread.
    It does not control the robot directly.
    """

    def __init__(
        self,
        device=MIC_DEVICE,
        threshold=MIC_THRESHOLD
    ):
        self.device = device
        self.threshold = float(threshold)

        self.rate = MIC_RATE
        self.chunk_bytes = 3200

        self.events = queue.Queue(maxsize=2)

        self.stop_event = threading.Event()
        self.pause_event = threading.Event()

        self.thread = None
        self.process = None

        self.error = None
        self.stderr_file = None

        self.log_path = (
            "/tmp/dofbot_arecord_error.log"
        )

    def start(self):
        self.stderr_file = open(
            self.log_path, "w"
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

        self.process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=self.stderr_file,
            bufsize=0
        )

        self.thread = threading.Thread(
            target=self._loop,
            daemon=True
        )
        self.thread.start()

        print("Microphone listener started")
        print("Device:", self.device)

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

        noise_samples = []
        noise_floor = 0.0

        try:
            while not self.stop_event.is_set():

                raw = self._read_chunk()

                if raw is None:
                    if not self.stop_event.is_set():
                        code = self.process.poll()
                        self.stderr_file.flush()

                        try:
                            details = Path(
                                self.log_path
                            ).read_text(
                                errors="replace"
                            )
                        except Exception:
                            details = ""

                        raise RuntimeError(
                            "arecord ended, code={} {}".format(
                                code, details[-1000:]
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
                    float(np.mean(samples * samples))
                )

                if len(noise_samples) < 10:
                    noise_samples.append(rms)

                    if len(noise_samples) == 10:
                        noise_floor = float(
                            np.median(noise_samples)
                        )
                        print(
                            "Microphone noise floor:",
                            round(noise_floor, 2)
                        )
                    continue

                limit = max(
                    self.threshold,
                    noise_floor * 3.0
                )

                if not speaking:
                    preroll.append(raw)

                    if rms >= limit:
                        start_count += 1
                    else:
                        start_count = 0

                    if start_count >= 3:
                        speaking = True
                        frames = list(preroll)
                        silence_count = 0
                        print("Voice activity detected")

                else:
                    frames.append(raw)

                    if rms < limit:
                        silence_count += 1
                    else:
                        silence_count = 0

                    end_of_speech = (
                        silence_count >= 8
                    )

                    max_duration = (
                        len(frames) >= 70
                    )

                    if end_of_speech or max_duration:
                        audio = b"".join(frames)

                        if len(audio) >= 16000:
                            try:
                                self.events.put_nowait(
                                    audio
                                )
                                print(
                                    "Speech segment captured"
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

    def get_audio(self):
        try:
            return self.events.get_nowait()
        except queue.Empty:
            return None

    def clear_events(self):
        while True:
            try:
                self.events.get_nowait()
            except queue.Empty:
                return

    def pause(self):
        self.pause_event.set()
        self.clear_events()

    def resume(self):
        self.clear_events()
        self.pause_event.clear()

    def save_wav(self, audio):
        MIC_WAV.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with wave.open(
            str(MIC_WAV), "wb"
        ) as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(self.rate)
            f.writeframes(audio)

        return str(MIC_WAV)

    def stop(self):
        self.stop_event.set()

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
            if self.process.stdout:
                self.process.stdout.close()

        if self.stderr_file is not None:
            self.stderr_file.close()

        print("Microphone listener stopped")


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
            raise RuntimeError(
                "Interactive terminal required"
            )

        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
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
        ready, _, _ = select.select(
            [sys.stdin], [], [], 0
        )

        if not ready:
            return None

        return sys.stdin.read(1).lower()


# ============================================================
# 4. Commands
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
            name: pos
            for name, pos in detections.items()
            if name in COLORS
        }

    color = command.get("color")

    if color in detections:
        return {color: detections[color]}

    return {}


# ============================================================
# 5. WeNet
# ============================================================

def recognize_audio(wav_path):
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

        command = voice.recognize_command(
            str(wav_path)
        )

    finally:
        if voice is not None:
            del voice
        gc.collect()

    print("Recognized:", command.get("text"))
    print("Intent:", command.get("intent"))

    return command


# ============================================================
# 6. Calibration
# ============================================================

def load_calibration():
    if not XYT_PATH.is_file():
        raise FileNotFoundError(str(XYT_PATH))

    values = {}

    with open(XYT_PATH, "r") as f:
        for line in f:
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = int(value.strip())

    xy = [
        values["x"],
        values["y"]
    ]

    if not DP_PATH.is_file():
        raise FileNotFoundError(str(DP_PATH))

    dp = np.fromfile(
        str(DP_PATH),
        dtype=np.int32
    )

    if dp.size != 8:
        raise RuntimeError(
            "Invalid dp.bin calibration"
        )

    return xy, dp.reshape(4, 2)


def perspective_transform(dp, image):
    upper_left = None
    lower_left = None
    lower_right = None
    upper_right = None

    for point in dp:
        x, y = point

        if x < 320 and y < 240:
            upper_left = point
        elif x < 320 and y > 240:
            lower_left = point
        elif x > 320 and y > 240:
            lower_right = point
        elif x > 320 and y < 240:
            upper_right = point

    corners = [
        upper_left,
        lower_left,
        lower_right,
        upper_right
    ]

    if any(p is None for p in corners):
        raise RuntimeError(
            "Invalid perspective calibration points"
        )

    src = np.float32(corners)

    dst = np.float32([
        [0, 0],
        [0, 480],
        [640, 480],
        [640, 0]
    ])

    matrix = cv2.getPerspectiveTransform(
        src, dst
    )

    return cv2.warpPerspective(
        image, matrix, IMAGE_SIZE
    )


# ============================================================
# 7. Camera and detection
# ============================================================

def get_frame(camera, detector, dp):
    ok, frame = camera.read()

    if not ok or frame is None:
        raise RuntimeError(
            "Camera read failed"
        )

    frame = cv2.resize(
        frame, IMAGE_SIZE
    )

    frame = perspective_transform(
        dp, frame
    )

    image, detections = detector.garbage_run(
        frame
    )

    return image, detections or {}


def scan_targets(camera, detector, dp, command):
    counts = {name: 0 for name in COLORS}
    positions = {}

    samples = 0
    reads = 0

    while (
        samples < INITIAL_SCAN_FRAMES
        and reads < INITIAL_SCAN_FRAMES + 15
    ):
        reads += 1

        image, detections = get_frame(
            camera, detector, dp
        )

        if detector.garbage_index < 5:
            continue

        chosen = select_targets(
            detections, command
        )

        for name, pos in chosen.items():
            counts[name] += 1
            positions[name] = pos

        samples += 1

        cv2.imshow(
            "Smart Sorting", image
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            return None

    targets = {
        name: positions[name]
        for name in COLORS
        if counts[name] >= INITIAL_MIN_HITS
        and name in positions
    }

    print("Current targets:", targets)
    return targets


def find_target(camera, detector, dp, command, name):
    samples = []
    anchor = None
    started = time.monotonic()

    while time.monotonic() - started < TARGET_TIMEOUT:
        image, detections = get_frame(
            camera, detector, dp
        )

        chosen = select_targets(
            detections, command
        )

        if name in chosen:
            pos = np.asarray(
                chosen[name],
                dtype=np.float64
            )

            if (
                pos.shape == (2,)
                and np.all(np.isfinite(pos))
            ):
                if (
                    anchor is None
                    or np.linalg.norm(pos - anchor)
                    > POSITION_TOLERANCE
                ):
                    anchor = pos.copy()
                    samples = [pos]
                else:
                    samples.append(pos)
                    samples = samples[-STABLE_FRAMES:]
            else:
                anchor = None
                samples = []
        else:
            anchor = None
            samples = []

        cv2.imshow(
            "Smart Sorting", image
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            return None

        if len(samples) >= STABLE_FRAMES:
            mean = np.mean(samples, axis=0)
            return (
                float(mean[0]),
                float(mean[1])
            )

    print("Target timeout:", name)
    return None


# ============================================================
# 8. Sorting task
# ============================================================

def run_sorting(command, one_only, real_mode):
    """
    One command = one sorting round.

    Only the blocks detected at the start
    of this round are processed.
    """

    detector = None
    camera = None

    completed = []

    try:
        xy, dp = load_calibration()

        # Lazy import:
        # Do not load the YOLO model until a
        # sorting task actually starts.
        from .garbage_identify import garbage_identify

        detector = garbage_identify()

        if real_mode:
            if not detector.client.wait_for_service(
                timeout_sec=3.0
            ):
                print("IK service unavailable")
                return

        camera = cv2.VideoCapture(CAMERA_ID)

        if not camera.isOpened():
            raise RuntimeError(
                "Cannot open camera"
            )

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH, 640
        )
        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT, 480
        )

        targets = scan_targets(
            camera, detector, dp, command
        )

        if targets is None:
            print("Task cancelled")
            return

        if not targets:
            print("No matching block")
            return

        ordered = sorted(
            targets.items(),
            key=lambda item: item[1][1]
        )

        if one_only:
            ordered = ordered[:1]

        for name, _ in ordered:
            position = find_target(
                camera, detector, dp,
                command, name
            )

            if position is None:
                print("Task stopped:", name)
                break

            print("Target:", name, position)

            if real_mode:
                answer = input(
                    "Type YES to grasp {}: ".format(name)
                ).strip()

                if answer != "YES":
                    print("Grasp cancelled")
                    break

                # Original garbage_grap may return None.
                # Do not treat None as proof of failure
                # or proof of success.
                detector.garbage_grap(
                    {name: position}, xy
                )

                print(
                    "Motion command returned:",
                    name
                )
            else:
                print(
                    "PREVIEW ONLY - would sort:",
                    name, position
                )

            completed.append(name)

        print("Round finished:", completed)
        print(
            "Note: motor command completion "
            "does not verify successful grasp."
        )

    finally:
        if camera is not None:
            camera.release()

        cv2.destroyAllWindows()

        if detector is not None:
            try:
                detector.node.destroy_node()
                detector.node_pub.destroy_node()
            except Exception:
                pass

            try:
                import rclpy
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:
                pass

        print("Back to standby")


# ============================================================
# 9. Main standby loop
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--real", action="store_true"
    )

    parser.add_argument(
        "--mic-threshold",
        type=int,
        default=MIC_THRESHOLD
    )

    parser.add_argument(
        "--no-mic",
        action="store_true",
        help="Keyboard-only troubleshooting"
    )

    args = parser.parse_args()

    if args.real:
        print("REAL ROBOT MODE")
        print("Check calibration and robot paths.")
        print("Use an independent emergency stop.")

        answer = input(
            "Type ENABLE_REAL to continue: "
        ).strip()

        if answer != "ENABLE_REAL":
            return

    mic = None
    keyboard = Keyboard()

    if not args.no_mic:
        mic = LiveMicrophone(
            threshold=args.mic_threshold
        )

        try:
            mic.start()
        except Exception as exc:
            print("Microphone unavailable:", exc)
            mic.stop()
            mic = None

    try:
        keyboard.start()

        print("=" * 55)
        print("SMART SORTING READY")
        print("s = sort one current block")
        print("d = sort all current blocks")
        print("q = quit")
        print("Voice is enabled when microphone works")
        print("=" * 55)

        while True:
            # Microphone faults should not
            # terminate keyboard control.
            if mic is not None and mic.error:
                print("Microphone disabled:", mic.error)
                mic.stop()
                mic = None

            key = keyboard.read()

            if key == "q":
                break

            command = None
            one_only = False
            from_voice = False

            if key == "s":
                command = make_command(
                    "SORT_ALL", "keyboard s"
                )
                one_only = True

            elif key == "d":
                command = make_command(
                    "SORT_ALL", "keyboard d"
                )

            elif mic is not None:
                audio = mic.get_audio()

                if audio is not None:
                    if mic:
                        mic.pause()

                    try:
                        wav_path = mic.save_wav(audio)
                        command = recognize_audio(
                            wav_path
                        )
                        from_voice = True
                    except Exception as exc:
                        print(
                            "Speech recognition error:",
                            exc
                        )
                    finally:
                        # Keep paused until task
                        # processing is finished.
                        pass

            if command is None:
                time.sleep(0.05)
                continue

            keyboard.stop()

            try:
                if not valid_command(command):
                    print("No valid sorting instruction")
                    continue

                print(
                    "Selected command:",
                    command["intent"]
                )

                # Never allow an unconfirmed
                # ASR result to move the robot.
                if from_voice and args.real:
                    answer = input(
                        "Confirm voice task (YES/no): "
                    ).strip()

                    if answer != "YES":
                        print("Voice task cancelled")
                        continue

                run_sorting(
                    command,
                    one_only=one_only,
                    real_mode=args.real
                )

            except Exception as exc:
                print("Task error:", exc)

            finally:
                if mic is not None:
                    mic.resume()

                keyboard.start()

                print()
                print(
                    "READY: waiting for next "
                    "voice or keyboard command"
                )

    except KeyboardInterrupt:
        print("Keyboard interrupted")

    finally:
        keyboard.stop()

        if mic is not None:
            mic.stop()

        print("Smart sorting stopped")


if __name__ == "__main__":
    main()