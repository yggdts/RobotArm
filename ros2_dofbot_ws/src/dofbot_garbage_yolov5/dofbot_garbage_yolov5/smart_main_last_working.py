
# -*- coding: utf-8 -*-
"""
smart_main.py

Atlas 200I DK A2 + YOLOv5 + WeNet + ROS 2 + DOFBOT

Idle controls:
    s - Sort one visible block
    d - Sort all currently visible blocks
    q - Quit

Voice:
    Always listening while idle.
    Chinese sorting commands are parsed by WeNet.

After a sorting round, return to idle automatically.

Safety:
    Default simulation mode.
    Real mode requires --real.
    Voice instructions need confirmation in real mode.
    Every real grasp needs confirmation.
    Do not rely on keyboard controls for emergency stop.
"""

import sys
import time
import gc
import queue
import select
import argparse
import termios
import tty
from pathlib import Path

import cv2 as cv
import numpy as np

from .garbage_identify import garbage_identify
from .main import (
    read_XYT,
    read_dp,
    Perspective_transform
)


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path("/home/HwHiAiUser/RobotArm")

PACKAGE_DIR = Path(__file__).resolve().parent

SPEECH_DIR = ROOT / "speech_recognition"
CONFIG_DIR = PACKAGE_DIR / "config"

XYT_PATH = CONFIG_DIR / "XYT_config.txt"
DP_PATH = CONFIG_DIR / "dp.bin"

CAMERA_ID = 0
IMAGE_SIZE = (640, 480)

INITIAL_SCAN_FRAMES = 15
INITIAL_MIN_HITS = 3

STABLE_FRAMES = 7
POSITION_TOLERANCE = 0.003

TARGET_TIMEOUT = 20.0
SETTLE_SECONDS = 1.0
FLUSH_FRAMES = 5

MIC_DEVICE = "plughw:0,0"

MIC_WAV = SPEECH_DIR / "live_command.wav"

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


# ============================================================
# 2. Import speech modules
# ============================================================

if str(SPEECH_DIR) not in sys.path:
    sys.path.insert(0, str(SPEECH_DIR))

from intent_parser import parse_intent
from live_mic import LiveMicrophone


# ============================================================
# 3. Terminal keyboard
# ============================================================

class Keyboard:

    def __init__(self):

        self.fd = None
        self.old_settings = None
        self.active = False

    def start(self):

        if not sys.stdin.isatty():
            raise RuntimeError(
                "Interactive terminal is required"
            )

        if self.active:
            return

        self.fd = sys.stdin.fileno()

        self.old_settings = termios.tcgetattr(
            self.fd
        )

        tty.setcbreak(
            self.fd
        )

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

    def get_key(self, timeout=0.1):

        ready, _, _ = select.select(
            [sys.stdin],
            [],
            [],
            timeout
        )

        if not ready:
            return None

        key = sys.stdin.read(1)

        return key.lower()


# ============================================================
# 4. Command construction
# ============================================================

def make_command(intent, text=""):

    color_lookup = {
        "SORT_RED": "Red",
        "SORT_BLUE": "Blue",
        "SORT_GREEN": "Green",
        "SORT_YELLOW": "Yellow"
    }

    return {
        "intent": intent,
        "color": color_lookup.get(intent),
        "valid": intent in ALLOWED_INTENTS,
        "text": text
    }


def is_sorting_command(command):

    return (
        isinstance(command, dict)
        and command.get("valid", False)
        and command.get("intent") in ALLOWED_INTENTS
    )


def filter_colors(detections, command):

    if not is_sorting_command(command):
        return {}

    if command["intent"] == "SORT_ALL":

        return {
            name: pos
            for name, pos in detections.items()
            if name in COLORS
        }

    color = command.get("color")

    if color in detections:

        return {
            color: detections[color]
        }

    return {}


# ============================================================
# 5. WeNet recognition
# ============================================================

def recognize_wav(wav_path):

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

    print("=" * 55)
    print("Voice text:", command.get("text"))
    print("Voice intent:", command.get("intent"))
    print("Voice valid:", command.get("valid"))
    print("=" * 55)

    return command


# ============================================================
# 6. Target stability
# ============================================================

class TargetStabilizer:

    def __init__(self):
        self.reset()

    def reset(self):

        self.name = None
        self.anchor = None
        self.positions = []

    @property
    def count(self):

        return len(self.positions)

    def update(self, name, position):

        position = np.asarray(
            position,
            dtype=np.float64
        )

        if position.shape != (2,):
            self.reset()
            return False

        if not np.all(np.isfinite(position)):
            self.reset()
            return False

        if self.name != name:

            self.name = name
            self.anchor = position.copy()
            self.positions = [position.copy()]

            return False

        distance = np.linalg.norm(
            position - self.anchor
        )

        if distance > POSITION_TOLERANCE:

            self.name = name
            self.anchor = position.copy()
            self.positions = [position.copy()]

            return False

        self.positions.append(position.copy())

        if len(self.positions) > STABLE_FRAMES:
            self.positions.pop(0)

        return len(self.positions) >= STABLE_FRAMES

    def get_position(self):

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
# 7. Camera and calibration
# ============================================================

def open_camera(camera_id):

    camera = cv.VideoCapture(camera_id)

    if not camera.isOpened():

        camera.release()

        raise RuntimeError(
            "Camera open failed"
        )

    camera.set(
        cv.CAP_PROP_FRAME_WIDTH,
        IMAGE_SIZE[0]
    )

    camera.set(
        cv.CAP_PROP_FRAME_HEIGHT,
        IMAGE_SIZE[1]
    )

    return camera


def flush_camera(camera):

    for _ in range(FLUSH_FRAMES):
        camera.grab()


def load_calibration(real_mode):

    if XYT_PATH.is_file():

        xy = read_XYT(
            str(XYT_PATH)
        )

    elif real_mode:

        raise FileNotFoundError(
            "Missing XYT_config.txt"
        )

    else:

        xy = [90, 126]

    dp = read_dp(
        str(DP_PATH)
    )

    if dp is None and real_mode:
        raise RuntimeError(
            "Real mode requires valid dp.bin"
        )

    print("Initial joint angles:", xy)

    return xy, dp


def read_detection(camera, detector, dp):

    ok, frame = camera.read()

    if not ok or frame is None:
        raise RuntimeError(
            "Camera frame read failed"
        )

    frame = cv.resize(
        frame,
        IMAGE_SIZE
    )

    if dp is not None:

        frame = Perspective_transform(
            dp,
            frame
        )

    image, detections = detector.garbage_run(
        frame
    )

    if detections is None:
        detections = {}

    return image, detections


# ============================================================
# 8. ROS service check
# ============================================================

def check_ik_service(detector):

    if not detector.client.wait_for_service(
        timeout_sec=3.0
    ):

        print("ERROR: /trial_service unavailable")
        return False

    print("IK service ready")

    return True


# ============================================================
# 9. Scan current visible targets
# ============================================================

def scan_initial_targets(
    camera,
    detector,
    dp,
    command
):

    counts = {
        color: 0
        for color in COLORS
    }

    positions = {}

    flush_camera(camera)

    valid_samples = 0

    max_reads = INITIAL_SCAN_FRAMES + 10

    print("Scanning visible blocks...")

    for _ in range(max_reads):

        image, detections = read_detection(
            camera,
            detector,
            dp
        )

        if detector.garbage_index < 5:
            continue

        selected = filter_colors(
            detections,
            command
        )

        for name, position in selected.items():

            counts[name] += 1
            positions[name] = position

        valid_samples += 1

        if image is not None:

            cv.putText(
                image,
                "Scanning...",
                (20, 80),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv.imshow(
                "Smart Garbage Sorting",
                image
            )

            if cv.waitKey(1) & 0xFF == ord("q"):

                print("Scan cancelled")
                return None

        if valid_samples >= INITIAL_SCAN_FRAMES:
            break

    targets = {
        name: positions[name]
        for name in COLORS
        if counts[name] >= INITIAL_MIN_HITS
        and name in positions
    }

    print("Current visible colors:", list(targets))

    return targets


# ============================================================
# 10. Stable coordinates for one target
# ============================================================

def find_stable_target(
    camera,
    detector,
    dp,
    command,
    name
):

    stabilizer = TargetStabilizer()

    start = time.monotonic()

    while True:

        image, detections = read_detection(
            camera,
            detector,
            dp
        )

        selected = filter_colors(
            detections,
            command
        )

        stable = False

        if name in selected:

            stable = stabilizer.update(
                name,
                selected[name]
            )

        else:

            stabilizer.reset()

        if image is not None:

            cv.putText(
                image,
                "Target: {}".format(name),
                (20, 80),
                cv.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv.imshow(
                "Smart Garbage Sorting",
                image
            )

        if cv.waitKey(1) & 0xFF == ord("q"):

            print("Task cancelled")
            return None

        if stable:
            return stabilizer.get_position()

        if (
            time.monotonic() - start
            > TARGET_TIMEOUT
        ):

            print("Target timeout:", name)
            return None


# ============================================================
# 11. Real robot confirmation
# ============================================================

def confirm_real_action(name, position):

    print("=" * 55)
    print("REAL GRASP CONFIRMATION")
    print("Color:", name)
    print("Position:", position)
    print("Check work area and robot path.")
    print("Type YES to execute this grasp.")
    print("=" * 55)

    answer = input(
        "Confirm (YES/no): "
    ).strip()

    return answer == "YES"


# ============================================================
# 12. Execute one grasp
# ============================================================

def execute_one(
    detector,
    name,
    position,
    xy,
    real_mode
):

    if real_mode:

        if not confirm_real_action(
            name,
            position
        ):

            print("Grasp cancelled")
            return False

    print("Sorting:", name)
    print("Position:", position)

    success = detector.garbage_grap(
        {name: position},
        xy
    )

    if success:

        print(
            "Motion sequence completed:",
            name
        )

    else:

        print(
            "Motion sequence failed:",
            name
        )

    return bool(success)


# ============================================================
# 13. One sorting round
# ============================================================

def run_sorting_task(
    command,
    one_only=False,
    real_mode=False,
    camera_id=CAMERA_ID
):
    """
    Scan current camera blocks.

    one_only=True:
        Sort one currently visible block.

    one_only=False:
        Sort all colors found in the initial scan.

    Never waits for missing colors.
    Returns when the current task is finished.
    """

    detector = None
    camera = None

    completed = []
    failed = []

    try:

        xy, dp = load_calibration(
            real_mode
        )

        detector = garbage_identify(
            simulate=not real_mode
        )

        if not check_ik_service(detector):
            return

        camera = open_camera(
            camera_id
        )

        initial = scan_initial_targets(
            camera,
            detector,
            dp,
            command
        )

        if initial is None:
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

        print(
            "Current task colors:",
            [name for name, _ in ordered]
        )

        for name, _ in ordered:

            position = find_stable_target(
                camera,
                detector,
                dp,
                command,
                name
            )

            if position is None:

                failed.append(name)
                break

            result = execute_one(
                detector,
                name,
                position,
                xy,
                real_mode
            )

            if not result:

                failed.append(name)
                break

            completed.append(name)

            time.sleep(
                SETTLE_SECONDS
            )

            flush_camera(camera)

        print("=" * 55)
        print("SORTING ROUND FINISHED")
        print("Completed motion sequences:", completed)
        print("Failed or cancelled:", failed)
        print("=" * 55)

    finally:

        if camera is not None:
            camera.release()

        cv.destroyAllWindows()

        if detector is not None:
            detector.close()

        print("Sorting resources released")


# ============================================================
# 14. Run command with terminal restored
# ============================================================

def run_task(
    command,
    keyboard,
    microphone,
    args,
    one_only=False,
    from_voice=False
):

    microphone.pause()
    keyboard.stop()

    try:

        if not is_sorting_command(command):

            print("Unsupported sorting command")
            return

        print("=" * 55)
        print("Command:", command.get("text"))
        print("Intent:", command["intent"])
        print("=" * 55)

        if from_voice and args.real:

            answer = input(
                "Execute recognized voice task? "
                "Type YES: "
            ).strip()

            if answer != "YES":

                print("Voice task cancelled")
                return

        run_sorting_task(
            command,
            one_only=one_only,
            real_mode=args.real,
            camera_id=args.camera
        )

    finally:

        microphone.resume()
        keyboard.start()

        print()
        print("READY: s=one, d=all, q=quit")
        print("Voice listening resumed")


# ============================================================
# 15. Main idle loop
# ============================================================

def run_idle_loop(args):

    keyboard = Keyboard()

    microphone = LiveMicrophone(
        device=MIC_DEVICE,
        sample_rate=16000,
        threshold=args.mic_threshold,
        silence_seconds=0.8,
        max_seconds=7.0
    )

    try:

        microphone.start()

        keyboard.start()

        print("=" * 55)
        print("SMART SORTING READY")
        print("Press s: sort one visible block")
        print("Press d: sort all visible blocks")
        print("Press q: quit")
        print("Speak Chinese sorting instructions anytime")
        print("=" * 55)

        while True:

            if microphone.error is not None:

                raise RuntimeError(
                    "Microphone error: "
                    + microphone.error
                )

            # ----------------------------------------
            # Keyboard control
            # ----------------------------------------

            key = keyboard.get_key(
                timeout=0.1
            )

            if key == "q":

                print("Exit requested")
                break

            if key == "s":

                command = make_command(
                    "SORT_ALL",
                    "keyboard s"
                )

                run_task(
                    command,
                    keyboard,
                    microphone,
                    args,
                    one_only=True
                )

                continue

            if key == "d":

                command = make_command(
                    "SORT_ALL",
                    "keyboard d"
                )

                run_task(
                    command,
                    keyboard,
                    microphone,
                    args,
                    one_only=False
                )

                continue

            # ----------------------------------------
            # Automatic microphone recognition
            # ----------------------------------------

            audio_data = microphone.get_audio()

            if audio_data is None:
                continue

            # Pause microphone event collection
            # while WeNet is using the NPU.
            microphone.pause()
            keyboard.stop()

            try:

                wav_path = microphone.save_wav(
                    audio_data,
                    MIC_WAV
                )

                print()
                print("Voice activity detected")
                print("Recognizing with WeNet...")

                command = recognize_wav(
                    wav_path
                )

                if not is_sorting_command(command):

                    print(
                        "No valid sorting command recognized"
                    )

                    continue

                print(
                    "Recognized sorting instruction:",
                    command["intent"]
                )

                if args.real:

                    answer = input(
                        "Execute voice task? Type YES: "
                    ).strip()

                    if answer != "YES":

                        print("Voice task cancelled")
                        continue

                run_sorting_task(
                    command,
                    one_only=False,
                    real_mode=args.real,
                    camera_id=args.camera
                )

            except Exception as exc:

                print(
                    "Voice processing error:",
                    str(exc)
                )

            finally:

                microphone.resume()
                keyboard.start()

                print()
                print("READY: s=one, d=all, q=quit")
                print("Waiting for voice or keyboard...")

    except KeyboardInterrupt:

        print()
        print("Keyboard interrupt")

    finally:

        keyboard.stop()
        microphone.stop()

        print("Smart sorting system stopped")


# ============================================================
# 16. Main entry
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="DOFBOT keyboard and live voice sorting"
    )

    parser.add_argument(
        "--real",
        action="store_true",
        help="Enable supervised real robot operation"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_ID
    )

    parser.add_argument(
        "--mic-threshold",
        type=int,
        default=900,
        help="Microphone voice detection threshold"
    )

    args = parser.parse_args()

    print("=" * 55)
    print("DOFBOT SMART SORTING")
    print("VOICE + KEYBOARD CONTROL")
    print("=" * 55)

    if args.real:

        print("WARNING: REAL ROBOT MODE")
        print("Ensure the robot starts at its")
        print("calibrated safe initial position.")
        print("Keep physical emergency stop ready.")

        answer = input(
            "Type ENABLE_REAL to continue: "
        ).strip()

        if answer != "ENABLE_REAL":

            print("Real mode cancelled")
            return

    run_idle_loop(args)


if __name__ == "__main__":
    main()