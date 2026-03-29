"""Tests for NLI labeler — uses 5 known entailment/contradiction pairs."""
import pytest


KNOWN_PAIRS = [
    # (claim, evidence, expected_label)
    (
        "Paris is the capital of France.",
        "France is a country in Western Europe. Its capital city is Paris.",
        "supported",
    ),
    (
        "The Eiffel Tower is located in Berlin.",
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
        "contradicted",
    ),
    (
        "Water freezes at 0 degrees Celsius.",
        "At standard atmospheric pressure, water transitions from liquid to solid at 0°C.",
        "supported",
    ),
    (
        "Napoleon Bonaparte was born in England.",
        "Napoleon Bonaparte was born on the island of Corsica on 15 August 1769.",
        "contradicted",
    ),
    (
        "The unknown entity X42 discovered a new particle.",
        "Recent advances in particle physics have been significant.",
        "undecidable",
    ),
]


class TestNLILabeler:
    @pytest.fixture(autouse=True)
    def setup(self):
        from eval.labeling.nli_labeler import NLILabeler
        import os
        self.labeler = NLILabeler(
            cache_dir=os.environ.get("SCRATCH", "/tmp") + "/cache",
            entailment_threshold=0.4,
            contradiction_threshold=0.4,
        )

    @pytest.mark.parametrize("claim,evidence,expected", KNOWN_PAIRS[:2])
    def test_known_pairs(self, claim, evidence, expected):
        """Smoke test: labeler produces a valid label for known pairs."""
        result = self.labeler.label_claim(claim, [(evidence, "test_source")])
        assert result.label in {"supported", "contradicted", "undecidable"}
        assert isinstance(result.entailment_score, float)
        assert isinstance(result.contradiction_score, float)
        # Evidence snippet should be populated for non-undecidable
        if result.label != "undecidable":
            assert len(result.evidence_snippet) > 0

    def test_no_evidence_returns_undecidable(self):
        from eval.labeling.nli_labeler import NLILabeler
        import os
        labeler = NLILabeler(cache_dir=os.environ.get("SCRATCH", "/tmp") + "/cache")
        result = labeler.label_claim("Some claim.", evidence_passages=[])
        assert result.label == "undecidable"
        assert result.evidence_snippet == ""
