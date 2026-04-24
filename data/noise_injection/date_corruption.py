"""
date_corruption.py — randomly shift years and dates in documents.

Targets: 4-digit years (1950–2030) and common written date patterns.
Offset drawn uniformly from [year_offset_min, year_offset_max] with random sign.
"""
import re
from .pipeline import BaseNoiseInjector
from .registry import register

_YEAR_PATTERN = re.compile(r"\b(1[89]\d\d|20[0-3]\d)\b")
_WRITTEN_DATE_PATTERN = re.compile(
    r"\b(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{1,2},?\s+(19[5-9]\d|20[0-2]\d)\b"
)


@register("date_corruption")
class DateCorruptionInjector(BaseNoiseInjector):
    def __init__(self, config: dict):
        super().__init__(config)
        self.year_offset_min: int = config.get("year_offset_min", 5)
        self.year_offset_max: int = config.get("year_offset_max", 50)

    def _random_offset(self) -> int:
        magnitude = self.rng.randint(self.year_offset_min, self.year_offset_max)
        sign = self.rng.choice([-1, 1])
        return sign * magnitude

    def inject(self, text: str) -> tuple[str, bool]:
        years = list(_YEAR_PATTERN.finditer(text))
        if not years:
            return text, False

        # Apply a single consistent offset per document (all dates shift the same way)
        offset = self._random_offset()

        def replace_year(match: re.Match) -> str:
            year = int(match.group(0))
            new_year = max(1000, min(9999, year + offset))
            return str(new_year)

        new_text = _YEAR_PATTERN.sub(replace_year, text)
        return new_text, new_text != text
