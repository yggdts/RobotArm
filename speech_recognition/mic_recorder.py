
# -*- coding: utf-8 -*-
"""
mic_recorder.py

USB microphone recorder for WeNet.

Audio format:
    PCM 16-bit
    Mono
    16000 Hz

Device:
    plughw:0,0
"""

import subprocess
import wave
from pathlib import Path


DEVICE = "plughw:0,0"
SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 5

SPEECH_DIR = Path(__file__).resolve().parent
DEFAULT_WAV = SPEECH_DIR / "mic_command.wav"


def record_audio(
    output_path=None,
    duration=DURATION,
    device=DEVICE
):
    """
    Record one WAV audio segment.

    Returns the output file path.
    """

    if output_path is None:
        output_path = DEFAULT_WAV

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    duration = int(duration)

    if duration < 1 or duration > 30:
        raise ValueError(
            "Recording duration must be 1-30 seconds"
        )

    command = [
        "arecord",
        "-q",
        "-D", device,
        "-f", "S16_LE",
        "-r", str(SAMPLE_RATE),
        "-c", str(CHANNELS),
        "-d", str(duration),
        "-t", "wav",
        str(output_path)
    ]

    print("=" * 50)
    print("Microphone recording started")
    print("Recording duration:", duration)
    print("Please speak your instruction...")
    print("=" * 50)

    try:
        subprocess.run(
            command,
            check=True,
            timeout=duration + 10
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            "Microphone recording timed out"
        )

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Microphone recording failed"
        ) from exc

    if not output_path.is_file():
        raise RuntimeError(
            "WAV file was not created"
        )

    if output_path.stat().st_size <= 44:
        raise RuntimeError(
            "Recorded WAV file is empty"
        )

    with wave.open(
        str(output_path),
        "rb"
    ) as wav_file:

        channels = wav_file.getnchannels()
        rate = wav_file.getframerate()
        width = wav_file.getsampwidth()
        frames = wav_file.getnframes()

        if channels != 1:
            raise RuntimeError(
                "Audio must be mono"
            )

        if rate != SAMPLE_RATE:
            raise RuntimeError(
                "Unexpected sample rate"
            )

        if width != 2:
            raise RuntimeError(
                "Audio must be 16-bit PCM"
            )

        if frames == 0:
            raise RuntimeError(
                "No audio samples recorded"
            )

    print("Recording finished")
    print("Saved WAV:", output_path)

    return str(output_path)


def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="USB microphone recorder"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=DURATION
    )

    parser.add_argument(
        "--device",
        type=str,
        default=DEVICE
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_WAV)
    )

    args = parser.parse_args()

    record_audio(
        output_path=args.output,
        duration=args.duration,
        device=args.device
    )


if __name__ == "__main__":
    main()