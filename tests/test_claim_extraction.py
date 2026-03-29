"""Smoke tests for claim extraction."""
import pytest


class TestRuleExtractor:
    def setup_method(self):
        from eval.claim_extraction.rule_extractor import RuleClaimExtractor
        self.extractor = RuleClaimExtractor({"spacy_model": "en_core_web_lg"})

    def test_extracts_from_factual_passage(self):
        passage = (
            "Albert Einstein was born in 1879 in Ulm, Germany. "
            "He developed the theory of relativity. "
            "Einstein won the Nobel Prize in Physics in 1921."
        )
        claims = self.extractor.extract(passage)
        assert len(claims) >= 1
        assert all(isinstance(c, str) for c in claims)

    def test_skips_questions(self):
        passage = "What is the capital of France? Paris is the capital."
        claims = self.extractor.extract(passage)
        # Should not include the question
        assert all("?" not in c for c in claims)

    def test_empty_passage(self):
        claims = self.extractor.extract("")
        assert claims == []

    def test_very_short_text(self):
        claims = self.extractor.extract("Yes.")
        assert len(claims) == 0  # Too short to be a claim


class TestClaimExtractorDispatch:
    def test_dispatches_to_rule_backend(self):
        from unittest.mock import patch
        import yaml
        from eval.claim_extraction.extractor import ClaimExtractor

        mock_config = {
            "extractor": {"backend": "rule"},
            "rule_extractor": {"spacy_model": "en_core_web_lg"},
            "llm_extractor": {}
        }
        with patch("builtins.open", new_callable=lambda: __import__("unittest.mock", fromlist=["mock_open"]).mock_open(
            read_data=yaml.dump(mock_config)
        )):
            extractor = ClaimExtractor("fake_path.yaml")
            assert extractor.backend == "rule"
