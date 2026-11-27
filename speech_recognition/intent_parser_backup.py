
# -*- coding: utf-8 -*-

import re
import unicodedata


COLORS = {
    "Red": [
        "\u7ea2\u8272",
        "\u7ea2\u7684",
        "\u7ea2\u65b9\u5757"
    ],
    "Blue": [
        "\u84dd\u8272",
        "\u84dd\u7684",
        "\u84dd\u65b9\u5757"
    ],
    "Green": [
        "\u7eff\u8272",
        "\u7eff\u7684",
        "\u7eff\u65b9\u5757"
    ],
    "Yellow": [
        "\u9ec4\u8272",
        "\u9ec4\u7684",
        "\u9ec4\u65b9\u5757",
        "\u7070\u8272"
    ]
}

SORT_WORDS = [
    "\u5206\u7c7b",
    "\u5206\u62e3",
    "\u5f52\u7c7b",
    "\u6574\u7406",
    "\u6536\u62fe",
    "\u6536\u8d77\u6765",
    "\u653e\u8fdb",
    "\u653e\u5165",
    "\u653e\u5230",
    "\u5904\u7406"
]

STOP_WORDS = [
    "\u505c\u6b62",
    "\u6682\u505c",
    "\u53d6\u6d88",
    "\u522b\u52a8",
    "\u4e0d\u8981\u52a8"
]

NEGATIVE_WORDS = [
    "\u4e0d\u8981",
    "\u522b",
    "\u4e0d\u7528",
    "\u7981\u6b62",
    "\u4e0d\u8bb8"
]

DETECT_WORDS = [
    "\u8bc6\u522b",
    "\u68c0\u6d4b",
    "\u770b\u770b",
    "\u5728\u54ea",
    "\u6709\u6ca1\u6709"
]


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"\s+", "", text)
    return text.lower()


def parse_intent(text):
    """
    Convert recognized Chinese text into a structured command.

    Returns:
        {
            "intent": "SORT_ALL" / "SORT_RED" / ...,
            "color": "Red" / None,
            "valid": True / False,
            "text": original_text
        }
    """

    original = str(text)
    text = normalize_text(original)

    result = {
        "intent": "UNKNOWN",
        "color": None,
        "valid": False,
        "text": original
    }

    if not text:
        return result

    if any(word in text for word in STOP_WORDS):
        result["intent"] = "STOP"
        result["valid"] = True
        return result

    if any(word in text for word in NEGATIVE_WORDS):
        return result

    detected_colors = []

    for color, words in COLORS.items():
        if any(word in text for word in words):
            detected_colors.append(color)

    if len(detected_colors) > 1:
        result["intent"] = "AMBIGUOUS"
        return result

    has_sort = any(word in text for word in SORT_WORDS)
    has_detect = any(word in text for word in DETECT_WORDS)

    # Prevent detection requests from triggering robot movement.
    if has_detect and not has_sort:
        result["intent"] = "DETECT"
        result["color"] = (
            detected_colors[0] if detected_colors else None
        )
        result["valid"] = True
        return result

    if not has_sort:
        return result

    if len(detected_colors) == 1:
        color = detected_colors[0]
        result["intent"] = "SORT_" + color.upper()
        result["color"] = color
    else:
        # Reject incomplete selective requests.
        if any(word in text for word in [
            "\u53ea",
            "\u4ec5",
            "\u5355\u72ec"
        ]):
            return result

        result["intent"] = "SORT_ALL"

    result["valid"] = True
    return result


if __name__ == "__main__":
    print("Intent parser test")
    print("Enter Chinese commands; type exit to quit.")

    while True:
        text = input("Command: ").strip()

        if text.lower() == "exit":
            break

        print(parse_intent(text))