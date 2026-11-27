
# -*- coding: utf-8 -*-

"""
Voice command controller.

WeNet ASR -> Chinese text -> intent parser.

This module does not control the robot arm.
"""

from pathlib import Path

from wenet_asr import WeNetASR
from intent_parser import parse_intent


class VoiceController:

    def __init__(
        self,
        model_path=None,
        vocab_path=None,
        device_id=0
    ):
        # Directory containing this Python file
        self.root = Path(__file__).resolve().parent

        if model_path is None:
            model_path = self.root / "offline_encoder.om"

        if vocab_path is None:
            vocab_path = self.root / "vocab.txt"

        # Initialize WeNet ASR
        self.asr = WeNetASR(
            model_path=str(model_path),
            vocab_path=str(vocab_path),
            device_id=device_id
        )

        print("Voice controller initialized")

    def recognize_text(self, text):
        """
        Parse text into a structured command.

        No audio inference is performed here.
        """

        command = parse_intent(text)

        print("Recognized text:", text)
        print("Parsed intent:", command["intent"])

        return command

    def recognize_command(self, wav_file):
        """
        Audio -> text -> structured command.

        Returns a dictionary containing:
            intent
            color
            valid
            text
        """

        wav_file = Path(wav_file)

        if not wav_file.is_absolute():
            wav_file = self.root / wav_file

        if not wav_file.is_file():
            raise FileNotFoundError(
                "Audio file not found: {}".format(wav_file)
            )

        print("Processing audio:", wav_file)

        # Step 1: WeNet speech recognition
        text = self.asr.transcribe(str(wav_file))

        # Step 2: Parse recognized text
        command = self.recognize_text(text)

        return command


def main():

    print("=" * 50)
    print("WeNet Voice Command Test")
    print("=" * 50)

    controller = VoiceController()

    # Test with the existing sample.wav file
    command = controller.recognize_command(
        "sample.wav"
    )

    print("=" * 50)
    print("Final command:")
    print(command)
    print("=" * 50)

    # Test intent parsing without rerunning NPU inference
    print("Text command test:")

    test_texts = [
        "\u5e2e\u6211\u628a\u7ea2\u8272\u65b9\u5757\u5206\u7c7b",
        "\u628a\u8fd9\u4e9b\u5783\u573e\u6574\u7406\u4e00\u4e0b",
        "\u53ea\u628a\u84dd\u8272\u7684\u653e\u8fdb\u5783\u573e\u6876",
        "\u628a\u9ec4\u8272\u79ef\u6728\u5f52\u7c7b"
    ]

    for text in test_texts:
        result = controller.recognize_text(text)
        print("Command:", result)


if __name__ == "__main__":
    main()