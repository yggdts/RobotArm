
# -*- coding: utf-8 -*-
"""
WeNet ASR inference on Atlas 200I DK A2.

Model: offline_encoder.om
Input: speech [1,1478,80] float32
       speech_lengths [1] int32
Output: CTC log probabilities [1,368,11008]
"""

import numpy as np
import torch
import torchaudio
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

from ais_bench.infer.interface import InferSession


# Model configuration
SAMPLE_RATE = 16000
NUM_MEL_BINS = 80
MAX_FRAMES = 1478
BLANK_ID = 0


def pad_sequence(features, max_length=MAX_FRAMES):
    """
    Pad or truncate FBank features to fixed length.

    Input shape: [T, 80]
    Output shape: [1478, 80]
    """

    features = np.asarray(features, dtype=np.float32)

    if features.ndim != 2:
        raise ValueError("Features must have shape [T, F]")

    length = min(features.shape[0], max_length)

    output = np.zeros(
        (max_length, features.shape[1]),
        dtype=np.float32
    )

    output[:length] = features[:length]

    return output, length


def resample(waveform, orig_sr, target_sr=SAMPLE_RATE):
    """
    Resample audio to the sample rate required by WeNet.
    """

    waveform = np.asarray(waveform, dtype=np.float32)

    if orig_sr == target_sr:
        return waveform

    factor = gcd(int(orig_sr), int(target_sr))
    up = target_sr // factor
    down = orig_sr // factor

    return resample_poly(
        waveform, up, down
    ).astype(np.float32)


def compute_fbank(waveform, sample_rate=SAMPLE_RATE):
    """
    Extract 80-dimensional Kaldi FBank features.
    """

    waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.ndim != 1:
        raise ValueError("Expected mono waveform")

    # Torchaudio Kaldi FBank convention:
    # waveform amplitude scaled to 16-bit PCM range.
    waveform_tensor = torch.from_numpy(
        waveform * 32768.0
    ).unsqueeze(0)

    features = torchaudio.compliance.kaldi.fbank(
        waveform_tensor,
        num_mel_bins=NUM_MEL_BINS,
        sample_frequency=sample_rate,
        frame_length=25.0,
        frame_shift=10.0,
        dither=0.0,
        energy_floor=0.0
    )

    return features.numpy().astype(np.float32)


def load_vocab(vocab_path):
    """
    Load WeNet vocabulary.

    Expected lines:
        <blank> 0
        <unk> 1
        ...
    """

    vocab = {}

    with open(vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            token, index = line.rsplit(maxsplit=1)
            vocab[int(index)] = token

    return vocab


class WeNetASR:

    def __init__(
        self,
        model_path="offline_encoder.om",
        vocab_path="vocab.txt",
        device_id=0
    ):
        self.vocab = load_vocab(vocab_path)

        self.model = InferSession(
            device_id,
            model_path
        )

        self.max_frames = MAX_FRAMES

        print("WeNet ASR initialized")
        print("Vocabulary size:", len(self.vocab))

    def preprocess(self, wav_file):
        """
        Load audio, resample, compute FBank and pad.
        """

        sample_rate, audio = wavfile.read(wav_file)

        # Convert integer PCM into floating-point [-1, 1].
        if np.issubdtype(audio.dtype, np.integer):
            info = np.iinfo(audio.dtype)

            if info.min < 0:
                audio = audio.astype(np.float32) / float(
                    max(abs(int(info.min)), int(info.max))
                )
            else:
                midpoint = (info.max + 1) / 2.0
                audio = (
                    audio.astype(np.float32) - midpoint
                ) / midpoint
        else:
            audio = audio.astype(np.float32)

        # Stereo to mono
        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        # Resample to 16 kHz
        audio = resample(
            audio,
            sample_rate,
            SAMPLE_RATE
        )

        # Compute FBank
        features = compute_fbank(
            audio,
            SAMPLE_RATE
        )

        print("Original FBank shape:", features.shape)

        if features.shape[0] > self.max_frames:
            raise ValueError(
                "Audio is too long for one inference. "
                "Use a shorter recording or implement chunking."
            )

        # Pad features
        features, valid_length = pad_sequence(
            features,
            self.max_frames
        )

        # Model inputs
        speech = features[np.newaxis, :, :]
        speech = speech.astype(np.float32)

        speech_lengths = np.array(
            [valid_length],
            dtype=np.int32
        )

        return speech, speech_lengths

    def map_batch(self, token_ids):
        """
        Map CTC token IDs to readable text.
        """

        tokens = []

        previous = None

        for idx in token_ids:
            idx = int(idx)

            # CTC removes consecutive duplicate IDs.
            # Blank separates repeated occurrences.
            if idx != previous and idx != BLANK_ID:
                token = self.vocab.get(idx, "")

                if token and token not in (
                    "<unk>",
                    "<sos/eos>"
                ):
                    tokens.append(token)

            previous = idx

        text = "".join(tokens)

        # Common subword separator
        text = text.replace(chr(0x2581), " ")

        return text.strip()

    def post_process(self, outputs):
        """
        Decode model CTC outputs using greedy decoding.
        """

        if not isinstance(outputs, (list, tuple)):
            raise ValueError("Model outputs must be a list")

        if len(outputs) < 3:
            raise ValueError("Missing CTC model output")

        encoder_out_lens = np.asarray(
            outputs[1]
        ).reshape(-1)

        ctc_log_probs = np.asarray(
            outputs[2]
        )

        if ctc_log_probs.ndim != 3:
            raise ValueError("Invalid CTC output shape")

        valid_length = int(encoder_out_lens[0])

        valid_length = max(
            0,
            min(valid_length, ctc_log_probs.shape[1])
        )

        # Greedy decoding: select highest probability.
        token_ids = np.argmax(
            ctc_log_probs[0, :valid_length, :],
            axis=-1
        )

        return self.map_batch(token_ids)

    def transcribe(self, wav_file):
        """
        Complete speech-to-text inference pipeline.
        """

        speech, speech_lengths = self.preprocess(
            wav_file
        )

        print("Speech input:", speech.shape)
        print("Speech lengths:", speech_lengths)

        outputs = self.model.infer([
            speech,
            speech_lengths
        ])

        return self.post_process(outputs)


if __name__ == "__main__":

    model = WeNetASR(
        model_path="offline_encoder.om",
        vocab_path="vocab.txt"
    )

    text = model.transcribe("sample.wav")

    print("=" * 50)
    print("Recognition result:")
    print(text)
    print("=" * 50)