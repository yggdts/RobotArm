
# -*- coding: utf-8 -*-
"""
smart_main.py

DOFBOT Smart Sorting System
Atlas 200I DK A2 + YOLOv5 + WeNet + ROS 2

Keyboard:
    s: sort one visible block
    d: sort all currently visible blocks
    q: quit while idle

Voice:
    Speak a color to sort that color.
    Speak an all-sorting instruction to sort all.

After each task:
    Return to idle and wait for next command.

Fixes:
    - Keep camera window open
    - Prevent stale keyboard events cancelling tasks
    - Prevent microphone commands overlapping tasks
    - Keep YOLO detector initialized
    - Show clear sorting status

Default: simulation mode.
Real robot: --real and manual confirmation.
"""

import sys
import gc
import math
import time
import wave
import queue
import tty
import termios
import select
import threading
import subprocess
import argparse
import inspect

from pathlib import Path
from collections import deque

import cv2 as cv
import numpy as np


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path("/home/HwHiAiUser/RobotArm")
PACKAGE_DIR = Path(__file__).resolve().parent
SPEECH_DIR = ROOT / "speech_recognition"
CONFIG_DIR = PACKAGE_DIR / "config"

XYT_PATH = CONFIG_DIR / "XYT_config.txt"
DP_PATH = CONFIG_DIR / "dp.bin"

MIC_WAV = SPEECH_DIR / "live_command.wav"

CAMERA_ID = 0
IMAGE_SIZE = (640, 480)

WINDOW_NAME = "DOFBOT Smart Sorting"

INITIAL_SCAN_FRAMES = 15
INITIAL_MIN_HITS = 3

STABLE_FRAMES = 7
POSITION_TOLERANCE = 0.003

TARGET_TIMEOUT = 20.0

MIC_DEVICE = "plughw:0,0"
MIC_RATE = 16000

MIC_THRESHOLD = 600
MIC_NOISE_RATIO = 1.5

MIC_SILENCE_CHUNKS = 8
MIC_MAX_CHUNKS = 70

# Time after a task before collecting new voice events
MIC_RECOVERY_SECONDS = 1.0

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
# 2. Command helpers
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
        return {color: detections[color]}

    return {}


# ============================================================
# 3. Keyboard
# ============================================================

class Keyboard:

    def __init__(self):

        self.fd = None
        self.old_settings = None
        self.active = False

    def start(self):

        if self.active:
            return

        if not sys.stdin.isatty():
            print("Terminal keyboard unavailable")
            return

        self.fd = sys.stdin.fileno()

        self.old_settings = termios.tcgetattr(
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
            self.old_settings
        )

        self.active = False

    def clear(self):

        if self.fd is None:
            return

        if sys.stdin.isatty():
            termios.tcflush(
                self.fd,
                termios.TCIFLUSH
            )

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
# 4. Continuous microphone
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

        # 100 ms, mono, 16-bit PCM
        self.chunk_bytes = 3200

        self.events = queue.Queue(maxsize=2)

        self.stop_event = threading.Event()
        self.pause_event = threading.Event()

        self.process = None
        self.thread = None

        self.error = None
        self.stderr_file = None

        self.log_path = Path(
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
            target=self._capture_loop,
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

    def _capture_loop(self):

        preroll = deque(maxlen=5)
        frames = []

        speaking = False
        start_count = 0
        silence_count = 0

        noise_values = deque(maxlen=30)
        noise_floor = 0.0

        last_debug = time.monotonic()

        try:

            while not self.stop_event.is_set():

                raw = self._read_chunk()

                if raw is None:

                    if not self.stop_event.is_set():

                        code = self.process.poll()

                        if self.stderr_file is not None:
                            self.stderr_file.flush()

                        try:
                            details = self.log_path.read_text(
                                errors="replace"
                            )
                        except Exception:
                            details = ""

                        raise RuntimeError(
                            "arecord ended: {} {}".format(
                                code,
                                details[-800:]
                            )
                        )

                    break

                # Keep reading pipe, but do not create
                # voice events during robot operations.
                if self.pause_event.is_set():

                    preroll.clear()
                    frames = []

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

                if len(noise_values) < 10:

                    noise_values.append(rms)
                    continue

                if not speaking:

                    if (
                        noise_floor == 0
                        or rms < max(
                            self.threshold,
                            noise_floor * 2.5
                        )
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

                if now - last_debug > 5.0:

                    print(
                        "[MIC] rms={:.0f} noise={:.0f} "
                        "threshold={:.0f}".format(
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

                    ended = (
                        silence_count
                        >= MIC_SILENCE_CHUNKS
                    )

                    too_long = (
                        len(frames)
                        >= MIC_MAX_CHUNKS
                    )

                    if ended or too_long:

                        audio = b"".join(frames)

                        duration = (
                            len(audio) /
                            float(self.rate * 2)
                        )

                        if duration >= 0.5:

                            try:

                                self.events.put_nowait(
                                    audio
                                )

                                print(
                                    "[MIC] Captured {:.1f}s"
                                    .format(duration),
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
            str(MIC_WAV),
            "wb"
        ) as f:

            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(self.rate)

            f.writeframes(audio)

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
# 5. Voice recognition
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
# 6. Load calibration
# ============================================================

def load_calibration():

    if not XYT_PATH.is_file():
        raise FileNotFoundError(str(XYT_PATH))

    values = {}

    with open(XYT_PATH, "r") as f:

        for line in f:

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

    if not DP_PATH.is_file():
        raise FileNotFoundError(str(DP_PATH))

    dp = np.fromfile(
        str(DP_PATH),
        dtype=np.int32
    )

    if dp.size != 8:
        raise RuntimeError(
            "Invalid dp.bin"
        )

    dp = dp.reshape(4, 2)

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
# 7. Target stability
# ============================================================

class TargetStabilizer:

    def __init__(self):
        self.reset()

    def reset(self):

        self.name = None
        self.anchor = None
        self.samples = []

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
            self.samples = [pos.copy()]

            return False

        distance = np.linalg.norm(
            pos - self.anchor
        )

        if distance > POSITION_TOLERANCE:

            self.anchor = pos.copy()
            self.samples = [pos.copy()]

            return False

        self.samples.append(pos.copy())

        if len(self.samples) > STABLE_FRAMES:
            self.samples.pop(0)

        return (
            len(self.samples) >= STABLE_FRAMES
        )

    def position(self):

        if not self.samples:
            return None

        mean = np.mean(
            self.samples,
            axis=0
        )

        return (
            float(mean[0]),
            float(mean[1])
        )


# ============================================================
# 8. Vision system
# ============================================================

class VisionSystem:

    def __init__(
        self,
        camera_id=CAMERA_ID,
        real_mode=False
    ):

        self.camera_id = camera_id
        self.real_mode = real_mode

        self.camera = None
        self.detector = None

        self.xy = None
        self.dp = None

    def start(self):

        self.xy, self.dp = load_calibration()

        from .garbage_identify import garbage_identify

        params = inspect.signature(
            garbage_identify
        ).parameters

        # Prevent an unverified simulation path
        # from moving real hardware.
        if "simulate" not in params:

            raise RuntimeError(
                "garbage_identify has no "
                "simulate parameter. "
                "Use your verified working version."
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
            IMAGE_SIZE[0]
        )

        self.camera.set(
            cv.CAP_PROP_FRAME_HEIGHT,
            IMAGE_SIZE[1]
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
                "Camera read failed"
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

        return image, detections or {}

    def display(self, image, status):

        output = image.copy()

        cv.putText(
            output,
            "Status: " + status,
            (15, 75),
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
            0.55,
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

    def display_during_task(
        self,
        image,
        status
    ):
        """
        Keep the OpenCV window responsive.

        IMPORTANT:
        Ignore window keyboard events during
        an active sorting task.

        This prevents stale q/s/d keys from
        unexpectedly cancelling a voice task.
        """

        self.display(
            image,
            status
        )

        return None

    def flush_camera(self):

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
# 9. Initial scan
# ============================================================

def scan_targets(vision, command):

    counts = {
        color: 0
        for color in COLORS
    }

    positions = {}

    print("Scanning current blocks...")

    for _ in range(INITIAL_SCAN_FRAMES):

        image, detections = vision.read()

        selected = select_targets(
            detections,
            command
        )

        for name, position in selected.items():

            counts[name] += 1
            positions[name] = position

        vision.display_during_task(
            image,
            "SCANNING"
        )

    targets = {
        name: positions[name]
        for name in COLORS
        if counts[name] >= INITIAL_MIN_HITS
        and name in positions
    }

    print("Current targets:", targets)

    return targets


# ============================================================
# 10. Find stable target
# ============================================================

def find_target(vision, command, name):

    stabilizer = TargetStabilizer()

    start_time = time.monotonic()

    while (
        time.monotonic() - start_time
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

        vision.display_during_task(
            image,
            "TARGET " + name
        )

        if stable:

            position = stabilizer.position()

            print("Stable target:", name)
            print("Position:", position)

            return position

    print("Target timeout:", name)

    return None


# ============================================================
# 11. One sorting task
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

    if not initial:

        print("No matching blocks")
        return

    ordered = sorted(
        initial.items(),
        key=lambda item: item[1][1]
    )

    if one_only:
        ordered = ordered[:1]

    print(
        "Current task:",
        [name for name, _ in ordered]
    )

    completed = []
    failed = []

    for name, _ in ordered:

        position = find_target(
            vision,
            command,
            name
        )

        if position is None:

            failed.append(name)
            break

        if real_mode:

            if not vision.detector.client.wait_for_service(
                timeout_sec=3.0
            ):

                print("IK service unavailable")
                failed.append(name)
                break

            answer = input(
                "Type YES to grasp {}: ".format(
                    name
                )
            ).strip()

            if answer != "YES":

                print("Grasp cancelled")
                failed.append(name)
                break

            print("Executing real grasp:", name)

            # The existing garbage_grap function
            # may return None even after its motion
            # sequence completes.
            # None is not proof of success or failure.
            try:

                vision.detector.garbage_grap(
                    {name: position},
                    vision.xy
                )

            except Exception as exc:

                print("Robot action error:", exc)

                failed.append(name)
                break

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

        vision.flush_camera()

    print("=" * 55)
    print("SORTING ROUND FINISHED")
    print("Motion attempts completed:", completed)
    print("Failed or skipped:", failed)
    print("=" * 55)

    print(
        "Note: a returned motion function "
        "does not verify physical grasp."
    )


# ============================================================
# 12. Main program
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="DOFBOT Voice and Keyboard Sorting"
    )

    parser.add_argument(
        "--real",
        action="store_true",
        help="Enable supervised real robot motion"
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

    print("=" * 55)
    print("DOFBOT SMART SORTING")
    print("=" * 55)

    if args.real:

        print("WARNING: REAL ROBOT MODE")
        print("Check calibrated robot position.")
        print("Use a physical emergency stop.")
        print("Keep robot workspace clear.")

        answer = input(
            "Type ENABLE_REAL to continue: "
        ).strip()

        if answer != "ENABLE_REAL":

            print("Real mode cancelled")
            return

    keyboard = Keyboard()
    microphone = None

    vision = VisionSystem(
        camera_id=args.camera,
        real_mode=args.real
    )

    try:

        # Keep camera and YOLO alive throughout
        # the whole program.
        vision.start()

        # Start microphone only once.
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
        print("Press s: sort one current block")
        print("Press d: sort all current blocks")
        print("Press q: quit while idle")
        print("Speak red/blue/green/yellow commands")
        print("=" * 55)

        while True:

            if (
                microphone is not None
                and microphone.error is not None
            ):

                print(
                    "Microphone disabled:",
                    microphone.error
                )

                microphone.stop()
                microphone = None

            # ------------------------------------
            # Normal idle detection
            # ------------------------------------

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

            # ------------------------------------
            # Keyboard s: one block
            # ------------------------------------

            if key == "s":

                command = make_command(
                    "SORT_ALL",
                    "keyboard s"
                )

                one_only = True

            # ------------------------------------
            # Keyboard d: all current blocks
            # ------------------------------------

            elif key == "d":

                command = make_command(
                    "SORT_ALL",
                    "keyboard d"
                )

            # ------------------------------------
            # Voice command
            # ------------------------------------

            elif microphone is not None:

                audio = microphone.get_audio()

                if audio is not None:

                    microphone.pause()

                    print("[VOICE] Audio received")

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

            if command is None:
                continue

            # ------------------------------------
            # Reject unrecognized speech
            # ------------------------------------

            if not valid_command(command):

                print(
                    "No valid sorting command"
                )

                if microphone is not None:
                    microphone.resume()

                continue

            # ------------------------------------
            # Enter busy state
            # ------------------------------------

            if microphone is not None:
                microphone.pause()

            keyboard.stop()
            keyboard.clear()

            try:

                print("=" * 55)
                print(
                    "Selected command:",
                    command["intent"]
                )
                print("=" * 55)

                # A recognized color word alone
                # can be an instruction, but must
                # be confirmed in real mode.
                if from_voice and args.real:

                    answer = input(
                        "Confirm voice task "
                        "(type YES): "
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

                # --------------------------------
                # Reset all transient input
                # --------------------------------

                keyboard.clear()

                # Consume pending OpenCV key events.
                # These are NOT new task commands.
                for _ in range(5):
                    cv.waitKey(1)

                # Allow audio capture to drain
                # robot noise before listening again.
                time.sleep(
                    MIC_RECOVERY_SECONDS
                )

                if microphone is not None:
                    microphone.resume()

                keyboard.start()
                keyboard.clear()

                print()
                print("=" * 55)
                print("READY - next voice or keyboard command")
                print("=" * 55)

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