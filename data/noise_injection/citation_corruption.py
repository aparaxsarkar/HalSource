"""
citation_corruption.py — scramble author/title/year associations in citations.

Detects citation-like patterns (Author, Year; [Author Year]; etc.) and
independently shuffles author, title, and year fields across citations in a batch.
"""
import re
from collections import defaultdict
from .pipeline import BaseNoiseInjector
from .registry import register

# Patterns for common citation formats
_INLINE_CITE = re.compile(
    r"\(([A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?(?:\s+et\s+al\.)?),?\s*(19[5-9]\d|20[0-2]\d)\)"
)
_BRACKET_CITE = re.compile(
    r"\[([A-Z][a-z]+(?:\s+et\s+al\.)?)\s*(19[5-9]\d|20[0-2]\d)\]"
)


@register("citation_corruption")
class CitationCorruptionInjector(BaseNoiseInjector):
    def __init__(self, config: dict):
        super().__init__(config)
        self.citation_rate: float = config.get("citation_rate", 0.50)

    def inject(self, text: str) -> tuple[str, bool]:
        # Find all citations of both types
        inline = list(_INLINE_CITE.finditer(text))
        bracket = list(_BRACKET_CITE.finditer(text))
        all_cites = inline + bracket

        if len(all_cites) < 2:
            return text, False

        n_to_corrupt = max(1, int(len(all_cites) * self.citation_rate))
        targets = self.rng.sample(all_cites, min(n_to_corrupt, len(all_cites)))

        # Collect authors and years from target citations
        authors = [m.group(1) for m in targets]
        years = [m.group(2) for m in targets]

        # Independently shuffle authors and years
        shuffled_authors = authors[:]
        shuffled_years = years[:]
        self.rng.shuffle(shuffled_authors)
        self.rng.shuffle(shuffled_years)

        # Build replacement mapping (sort by offset, apply right-to-left)
        replacements = []
        for i, match in enumerate(targets):
            original = match.group(0)
            new_author = shuffled_authors[i]
            new_year = shuffled_years[i]
            if "(" in original:
                new_cite = f"({new_author}, {new_year})"
            else:
                new_cite = f"[{new_author} {new_year}]"
            replacements.append((match.start(), match.end(), new_cite))

        if not replacements:
            return text, False

        replacements.sort(key=lambda x: x[0], reverse=True)
        chars = list(text)
        for start, end, new_text in replacements:
            chars[start:end] = list(new_text)

        return "".join(chars), True
