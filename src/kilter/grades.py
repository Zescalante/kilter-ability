"""Convert between Font, V and numeric grades.

The numeric grade is the position on the Font ladder, so one step is one Font grade.
"""

import pandas as pd

FONT = [
    "4a", "4b", "4c", "5a", "5b", "5c", "6a", "6a+", "6b", "6b+", "6c", "6c+",
    "7a", "7a+", "7b", "7b+", "7c", "7c+", "8a", "8a+", "8b", "8b+", "8c", "8c+",
]  # fmt: skip
V = [0, 0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 15, 16]

FONT_TO_NUM = {g: i for i, g in enumerate(FONT)}
FONT_TO_V = dict(zip(FONT, V))

# The new app shows this on climbs nobody has graded. It is not a real grade.
UNGRADED = "1a"

# The old app's database numbers Font grades from 10 for 4a.
AURORA_DIFFICULTY_OF_4A = 10


def parse_font(grades: pd.Series) -> pd.Series:
    """Read "7A+/V7" or "7a+" as "7a+". Ungraded climbs become missing."""
    font = grades.astype("string").str.split("/").str[0].str.strip().str.lower()
    font = font.mask(font == UNGRADED)
    unknown = set(font.dropna()) - set(FONT)
    if unknown:
        raise ValueError(f"Unknown grades: {sorted(unknown)}")
    return font


def font_to_num(font: pd.Series) -> pd.Series:
    return font.map(FONT_TO_NUM).astype("Int64")


def num_to_font(num: pd.Series) -> pd.Series:
    """Nearest Font grade to a numeric grade that may fall between two."""
    index = num.round().clip(0, len(FONT) - 1).astype("Int64")
    return index.map(dict(enumerate(FONT)), na_action="ignore").astype("string")


def font_to_v(font: pd.Series) -> pd.Series:
    return font.map(FONT_TO_V).astype("Int64")
