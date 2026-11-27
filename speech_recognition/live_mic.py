
# -*- coding: utf-8 -*-
"""
live_mic.py

Continuous microphone listening with simple
energy-based voice activity detection.

Uses:
    arecord
    16000 Hz
    mono
    signed 16-bit PCM

This is a lightweight VAD, not a wake-word model.
"""

import math
import queue
import subprocess
import threading
import wave
from collections import deque

import numpy as np


class LiveMicrophone:

    def __init__(
        self,
        device="plughw:0,0",
        sample_rate=16000,
        threshold=900,
        silence_seconds=0.8,
        max_seconds=7.0
    ):

        self.device = device
        self.sample_rate = sample_rate

        self.chunk_seconds = 0.1
        self.chunk_samples = int(
            sample_rate * self.chunk_seconds
        )

        self.chunk_bytes = self.chunk_samples * 2

        self.threshold = threshold

        self.silence_chunks = max(
            1,
            int(silence_seconds / self.chunk_seconds)
        )

        self.max_chunks = max(
            1,
            int(max_seconds / self.chunk_seconds)
        )

        self.start_chunks = 3
        self.preroll_chunks = 3

        self.events = queue.Queue(maxsize=3)

        self.enabled = threading.Event()
        self.enabled.set()

        self.stopping = threading.Event()

        self.thread = None
        self.process = None

        self.error = None

    def start(self):

        if self.thread is not None:
            return

        command = [
            "arecord",
            "-q",
            "-D", self.device,
            "-f", "S16_LE",
            "-r", str(self.sample_rate),
            "-c", "1",
            "-t", "raw"
        ]

        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0
        )

        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True
        )

        self.thread.start()

        print("Microphone listener started")
        print("Audio device:", self.device)

    def pause(self):

        self.enabled.clear()
        self.clear_events()

    def resume(self):

        self.clear_events()
        self.enabled.set()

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

    def _capture_loop(self):

        preroll = deque(
            maxlen=self.preroll_chunks
        )

        recording = []
        speaking = False

        start_count = 0
        silence_count = 0

        # Initial ambient-noise calibration.
        noise_values = []

        try:

            while not self.stopping.is_set():

                raw = self.process.stdout.read(
                    self.chunk_bytes
                )

                if len(raw) != self.chunk_bytes:
                    raise RuntimeError(
                        "Microphone stream ended"
                    )

                if not self.enabled.is_set():

                    preroll.clear()
                    recording = []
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

                # Estimate background noise from
                # the first 8 audio chunks.
                if len(noise_values) < 8:

                    noise_values.append(rms)

                    continue

                noise_floor = float(
                    np.median(noise_values)
                )

                effective_threshold = max(
                    float(self.threshold),
                    noise_floor * 3.0
                )

                if not speaking:

                    preroll.append(raw)

                    if rms >= effective_threshold:
                        start_count += 1
                    else:
                        start_count = 0

                    if start_count >= self.start_chunks:

                        speaking = True

                        recording = list(preroll)

                        silence_count = 0

                else:

                    recording.append(raw)

                    if rms < effective_threshold:
                        silence_count += 1
                    else:
                        silence_count = 0

                    finished = (
                        silence_count
                        >= self.silence_chunks
                    )

                    too_long = (
                        len(recording)
                        >= self.max_chunks
                    )

                    if finished or too_long:

                        audio_data = b"".join(
                            recording
                        )

                        # Ignore extremely short audio.
                        min_bytes = int(
                            self.sample_rate * 2 * 0.5
                        )

                        if len(audio_data) >= min_bytes:

                            try:
                                self.events.put_nowait(
                                    audio_data
                                )

                            except queue.Full:
                                pass

                        recording = []
                        preroll.clear()

                        speaking = False
                        start_count = 0
                        silence_count = 0

        except Exception as exc:

            if not self.stopping.is_set():
                self.error = str(exc)

    def save_wav(self, audio_data, output_path):

        with wave.open(
            str(output_path),
            "wb"
        ) as wav_file:

            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)

            wav_file.setframerate(
                self.sample_rate
            )

            wav_file.writeframes(audio_data)

        return str(output_path)

    def stop(self):

        self.stopping.set()
        self.enabled.clear()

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

        print("Microphone listener stopped")