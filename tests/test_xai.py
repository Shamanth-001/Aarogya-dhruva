"""
Tests for AAROGYA-DHRUVA XAI Module
=====================================
Tests explainability functions — token extraction, composite explanations.

Run:
    pytest tests/test_xai.py -v
"""

import pytest
from xai.explain import llm_shap_explain, explain_triage, vit_gradcam


class TestLLMShapExplain:
    """Test SHAP-style token importance extraction."""

    def test_returns_dict(self):
        result = llm_shap_explain("BP 150/95 headache", "RED")
        assert isinstance(result, dict)

    def test_has_bilingual_output(self):
        result = llm_shap_explain("BP 150/95 headache", "RED")
        assert "explanation_kn" in result
        assert "explanation_en" in result
        assert len(result["explanation_kn"]) > 0
        assert len(result["explanation_en"]) > 0

    def test_extracts_bp_token(self):
        result = llm_shap_explain("BP 150/95 week 28", "RED")
        tokens_lower = [t.lower() for t in result["important_tokens"]]
        combined = " ".join(tokens_lower)
        assert "bp" in combined or "150" in combined

    def test_extracts_headache(self):
        result = llm_shap_explain("headache blurred vision 26 weeks", "RED")
        tokens_lower = [t.lower() for t in result["important_tokens"]]
        combined = " ".join(tokens_lower)
        assert "headache" in combined

    def test_routine_case_has_tokens(self):
        result = llm_shap_explain("no complaints normal checkup", "GREEN")
        assert len(result["important_tokens"]) > 0

    def test_method_is_rule_based_without_model(self):
        result = llm_shap_explain("BP 120/80", "GREEN", model=None)
        assert result["method"] == "rule-based (scaffold)"


class TestExplainTriage:
    """Test composite triage explanation builder."""

    def test_red_case(self):
        patient_data = {
            "bp_systolic": 160,
            "bp_diastolic": 110,
            "gestational_week": 28,
            "symptoms_en": "severe headache"
        }
        result = explain_triage(
            patient_data=patient_data,
            risk_category="RED",
            score=0.9,
            flags=["Severe hypertension (160/110 mmHg)", "Severe symptom (EN): severe headache"]
        )
        assert isinstance(result, dict)
        assert "explanation_en" in result
        assert "explanation_kn" in result
        assert "important_tokens" in result
        assert "160" in "".join(result["important_tokens"]).lower() or "bp" in "".join(result["important_tokens"]).lower() or "headache" in "".join(result["important_tokens"]).lower()
        assert result["risk_category"] == "RED"
        assert result["score"] == 0.9

    def test_green_case(self):
        patient_data = {
            "bp_systolic": 110,
            "bp_diastolic": 70,
            "gestational_week": 20
        }
        result = explain_triage(
            patient_data=patient_data,
            risk_category="GREEN",
            score=0.1,
            flags=[]
        )
        assert isinstance(result, dict)
        assert "normal" in "".join(result["important_tokens"]).lower() or "routine" in "".join(result["important_tokens"]).lower()
        assert result["risk_category"] == "GREEN"


class TestVitGradcam:
    """Test GradCAM explainability for Vision Transformer."""

    def test_gradcam_returns_heatmap(self):
        # Using dummy inputs for validation
        result = vit_gradcam(image_tensor=None, model=None, target_class=2)
        assert isinstance(result, dict)
        assert result["status"] == "success"
        assert "heatmap" in result
        assert len(result["heatmap"]) == 224
        assert len(result["heatmap"][0]) == 224