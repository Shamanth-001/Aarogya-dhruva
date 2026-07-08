"""
Tests for AAROGYA-DHRUVA Triage API
=====================================
Tests the rule-based triage engine and FastAPI endpoints.
These run WITHOUT any ML models loaded (scaffold/stub mode).

Run:
    pytest tests/test_triage.py -v
"""

import pytest
from fastapi.testclient import TestClient

from api.app import app, rule_based_triage, TriageRequest


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


# ---------------------------------------------------------------------------
# Rule-based triage unit tests
# ---------------------------------------------------------------------------
class TestRuleBasedTriage:
    """Test the deterministic safety engine."""

    def _make_request(self, **kwargs) -> TriageRequest:
        defaults = {
            "age": 26,
            "gestational_week": 28,
            "bp_systolic": 120,
            "bp_diastolic": 80,
            "hemoglobin_reported": None,
            "symptoms_kn": None,
            "symptoms_en": None,
            "prev_complications": [],
        }
        defaults.update(kwargs)
        return TriageRequest(**defaults)

    def test_green_normal_vitals(self):
        req = self._make_request(bp_systolic=110, bp_diastolic=70)
        risk, flags, score = rule_based_triage(req)
        assert risk == "GREEN"
        assert len(flags) == 0
        assert score < 0.3

    def test_yellow_borderline_bp(self):
        req = self._make_request(bp_systolic=135, bp_diastolic=85)
        risk, flags, score = rule_based_triage(req)
        assert risk == "YELLOW"

    def test_yellow_mild_anemia(self):
        req = self._make_request(hemoglobin_reported=9.5)
        risk, flags, score = rule_based_triage(req)
        assert risk == "YELLOW"

    def test_red_high_bp(self):
        req = self._make_request(bp_systolic=150, bp_diastolic=95)
        risk, flags, score = rule_based_triage(req)
        assert risk == "RED"

    def test_red_severe_anemia(self):
        req = self._make_request(hemoglobin_reported=6.5)
        risk, flags, score = rule_based_triage(req)
        assert risk == "RED"
        assert any("Severe anemia" in f for f in flags)

    def test_red_kannada_symptoms(self):
        req = self._make_request(symptoms_kn="ರಕ್ತಸ್ರಾವ") # Bleeding
        risk, flags, score = rule_based_triage(req)
        assert risk == "RED"

        req2 = self._make_request(symptoms_kn="ಫಿಟ್ಸ್") # Fits
        risk2, flags2, score2 = rule_based_triage(req2)
        assert risk2 == "RED"


# ---------------------------------------------------------------------------
# API Integration tests
# ---------------------------------------------------------------------------
def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_triage_endpoint_normal(client):
    payload = {
        "age": 25,
        "gestational_week": 20,
        "bp_systolic": 115,
        "bp_diastolic": 75,
        "hemoglobin_reported": 12.0
    }
    response = client.post("/triage", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["risk_category"] == "GREEN"
    assert "explanation" in data
    assert "suggested_action" in data


def test_triage_endpoint_critical(client):
    payload = {
        "age": 28,
        "gestational_week": 32,
        "bp_systolic": 145,
        "bp_diastolic": 95,
        "symptoms_en": "vaginal bleeding, severe headache"
    }
    response = client.post("/triage", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["risk_category"] == "RED"
    assert len(data["flags"]) > 0
    assert "explanation_kn" in data["explanation"]


def test_vision_anemia_endpoint(client):
    # Mocking file upload
    files = {"file": ("eye_conjunctiva_severe.jpg", b"fake_image_bytes", "image/jpeg")}
    response = client.post("/vision/anemia", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["risk_category"] == "RED"
    assert data["hemoglobin_predicted"] < 7.0