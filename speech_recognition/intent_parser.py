
# -*- coding: utf-8 -*-
"""
intent_parser.py

Simple Chinese voice command parser
for DOFBOT garbage sorting.

Supported:
    Red
    Blue
    Green
    Yellow
    Sort all

A color word alone is a valid sorting command.

Examples:
    "blue color" in Chinese -> SORT_BLUE
    "red color" in Chinese  -> SORT_RED

Multiple different colors in one instruction
are rejected to avoid unintended movement.
"""

import re


# ============================================================
# 1. Color keywords
# ============================================================

COLOR_KEYWORDS = {
    "Red": [
        "\u7ea2\u8272",
        "\u7ea2\u8272\u65b9\u5757",
        "\u7ea2\u8272\u5783\u573e"
    ],

    "Blue": [
        "\u84dd\u8272",
        "\u84dd\u8272\u65b9\u5757",
        "\u84dd\u8272\u5783\u573e"
    ],

    "Green": [
        "\u7eff\u8272",
        "\u7eff\u8272\u65b9\u5757",
        "\u7eff\u8272\u5783\u573e"
    ],

    "Yellow": [
        "\u9ec4\u8272",
        "\u9ec4\u8272\u65b9\u5757",
        "\u9ec4\u8272\u5783\u573e"
    ]
}


# ============================================================
# 2. Other command keywords
# ============================================================

ALL_KEYWORDS = [
    "\u5168\u90e8",
    "\u6240\u6709",
    "\u6240\u6709\u65b9\u5757",
    "\u5168\u90e8\u5206\u7c7b",
    "\u7edf\u7edf"
]

STOP_KEYWORDS = [
    "\u505c\u6b62",
    "\u6682\u505c",
    "\u53d6\u6d88",
    "\u9000\u51fa",
    "\u522b\u6293",
    "\u4e0d\u8981\u6293",
    "\u4e0d\u8981\u5206\u7c7b",
    "\u4e0d\u7528\u5206\u7c7b"
]

NEGATION_KEYWORDS = [
    "\u4e0d\u8981",
    "\u522b",
    "\u4e0d\u7528",
    "\u9664\u4e86",
    "\u6392\u9664"
]


# ============================================================
# 3. Intent result builder
# ============================================================

def make_result(
    intent,
    color=None,
    valid=False,
    text=""
):

    return {
        "intent": intent,
        "color": color,
        "valid": valid,
        "text": text
    }


# ============================================================
# 4. Normalize recognized text
# ============================================================

def normalize_text(text):

    if text is None:
        return ""

    text = str(text).strip()

    text = re.sub(
        r"\s+",
        "",
        text
    )

    return text


# ============================================================
# 5. Parse intent
# ============================================================

def parse_intent(text):
    """
    Parse Chinese ASR output.

    Priority:
        1. Stop / cancellation
        2. Negation
        3. Single color
        4. Sort all
        5. Unknown

    Any one clear color keyword triggers
    its corresponding sorting intent.
    """

    original_text = (
        "" if text is None else str(text)
    )

    normalized = normalize_text(
        original_text
    )

    if not normalized:

        return make_result(
            "UNKNOWN",
            text=original_text
        )

    # --------------------------------------------------------
    # Step 1: Stop / cancellation words
    # --------------------------------------------------------

    for keyword in STOP_KEYWORDS:

        if keyword in normalized:

            return make_result(
                "STOP",
                text=original_text
            )

    # --------------------------------------------------------
    # Step 2: Reject negative instructions
    # --------------------------------------------------------

    for keyword in NEGATION_KEYWORDS:

        if keyword in normalized:

            return make_result(
                "UNKNOWN",
                text=original_text
            )

    # --------------------------------------------------------
    # Step 3: Identify color words
    # --------------------------------------------------------

    detected_colors = []

    for color, keywords in COLOR_KEYWORDS.items():

        for keyword in keywords:

            if keyword in normalized:

                detected_colors.append(color)
                break

    # --------------------------------------------------------
    # Step 4: Exactly one color
    # --------------------------------------------------------

    if len(detected_colors) == 1:

        color = detected_colors[0]

        intent = "SORT_" + color.upper()

        return make_result(
            intent,
            color=color,
            valid=True,
            text=original_text
        )

    # --------------------------------------------------------
    # Step 5: Multiple colors are ambiguous
    # --------------------------------------------------------

    if len(detected_colors) > 1:

        return make_result(
            "AMBIGUOUS",
            text=original_text
        )

    # --------------------------------------------------------
    # Step 6: Sort all
    # --------------------------------------------------------

    for keyword in ALL_KEYWORDS:

        if keyword in normalized:

            return make_result(
                "SORT_ALL",
                color=None,
                valid=True,
                text=original_text
            )

    # --------------------------------------------------------
    # Step 7: Unknown
    # --------------------------------------------------------

    return make_result(
        "UNKNOWN",
        text=original_text
    )


# ============================================================
# 6. Local tests
# ============================================================

if __name__ == "__main__":

    test_texts = [
        "\u84dd\u8272",
        "\u7ea2\u8272",
        "\u7eff\u8272",
        "\u9ec4\u8272",
        "\u84dd\u8272\u5a5a\u59b9",
        "\u628a\u84dd\u8272\u65b9\u5757\u5206\u7c7b",
        "\u628a\u6240\u6709\u65b9\u5757\u5206\u7c7b",
        "\u5168\u90e8\u5206\u7c7b",
        "\u7ea2\u8272\u548c\u7eff\u8272",
        "\u4e0d\u8981\u84dd\u8272",
        ""
    ]

    print("=" * 55)
    print("INTENT PARSER TEST")
    print("=" * 55)

    for text in test_texts:

        result = parse_intent(text)

        print("Text:", text)
        print("Intent:", result["intent"])
        print("Color:", result["color"])
        print("Valid:", result["valid"])
        print("-" * 40)