"""Unit tests for noise injection modules."""
import json
import random
from pathlib import Path

import pytest

from data.noise_injection.date_corruption import DateCorruptionInjector
from data.noise_injection.citation_corruption import CitationCorruptionInjector
from data.noise_injection.boilerplate_dilution import BoilerplateDilutionInjector
from data.noise_injection.near_duplicate_contradiction import negate_sentence


class TestDateCorruption:
    def setup_method(self):
        self.injector = DateCorruptionInjector({
            "doc_rate": 1.0,
            "year_offset_min": 5,
            "year_offset_max": 10,
        })
        self.injector.rng = random.Random(42)

    def test_shifts_year(self):
        text = "Einstein was born in 1879."
        modified, was_modified = self.injector.inject(text)
        assert was_modified
        assert "1879" not in modified

    def test_no_year_unchanged(self):
        text = "The cat sat on the mat."
        modified, was_modified = self.injector.inject(text)
        assert not was_modified
        assert modified == text

    def test_multiple_years_consistent_shift(self):
        text = "In 1900, the event happened. By 1910, it was over."
        modified, was_modified = self.injector.inject(text)
        assert was_modified
        # Both years should shift by the same offset
        import re
        years = re.findall(r"\b\d{4}\b", modified)
        assert len(years) == 2
        diffs = [int(y) - int(y_orig) for y, y_orig in zip(years, ["1900", "1910"])]
        assert diffs[0] == diffs[1], "Years should shift by same offset"


class TestCitationCorruption:
    def setup_method(self):
        self.injector = CitationCorruptionInjector({
            "doc_rate": 1.0,
            "citation_rate": 1.0,
        })
        self.injector.rng = random.Random(42)

    def test_corrupts_inline_citation(self):
        text = "The model was proposed by (Smith, 2019) and later improved by (Jones, 2021)."
        modified, was_modified = self.injector.inject(text)
        assert was_modified
        # Both authors should still appear but may be swapped
        assert "Smith" in modified or "Jones" in modified

    def test_no_citation_unchanged(self):
        text = "There are no citations in this document."
        modified, was_modified = self.injector.inject(text)
        assert not was_modified


class TestBoilerplateDilution:
    def setup_method(self):
        self.injector = BoilerplateDilutionInjector({
            "doc_rate": 1.0,
            "boilerplate_categories": ["legal_notice", "cookie_consent"],
        })
        self.injector.rng = random.Random(42)

    def test_replaces_with_boilerplate(self):
        text = "Albert Einstein was a famous physicist."
        modified, was_modified = self.injector.inject(text)
        assert was_modified
        assert modified != text
        assert len(modified) > 0

    def test_output_is_not_empty(self):
        text = "Some text."
        modified, _ = self.injector.inject(text)
        assert len(modified.strip()) > 0


class TestNegation:
    def test_negates_is(self):
        result = negate_sentence("Paris is the capital of France.")
        assert "is not" in result

    def test_negates_was(self):
        result = negate_sentence("Einstein was born in Germany.")
        assert "was not" in result

    def test_fallback_for_simple_sentence(self):
        result = negate_sentence("The cat sat on the mat.")
        assert result != "The cat sat on the mat."
        assert len(result) > 0


class TestPipeline:
    def test_pipeline_produces_output(self, tiny_corpus_dir, tmp_dir):
        from data.noise_injection.pipeline import run_noise_pipeline

        input_shards = sorted(tiny_corpus_dir.glob("*.jsonl"))
        output_dir = str(tmp_dir / "noise_output")

        result = run_noise_pipeline(
            noise_type="date_corruption",
            input_shards=[str(s) for s in input_shards],
            output_dir=output_dir,
            config={"doc_rate": 0.5, "year_offset_min": 5, "year_offset_max": 10},
            base_seed=42,
        )

        assert result["total_docs"] > 0
        assert result["total_modified"] >= 0
        assert Path(output_dir).exists()
        output_shards = list(Path(output_dir).glob("*.jsonl"))
        assert len(output_shards) == len(input_shards)
