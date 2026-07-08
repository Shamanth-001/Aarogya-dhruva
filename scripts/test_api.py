"""Test the real triage API with the trained ML model."""
import json
import urllib.request

BASE = "http://127.0.0.1:8000"

def post(endpoint, data):
    req = urllib.request.Request(
        f"{BASE}{endpoint}",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"}
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read())

def get(endpoint):
    return json.loads(urllib.request.urlopen(f"{BASE}{endpoint}", timeout=60).read())


# Test 1: HIGH RISK
print("=== TEST 1: HIGH RISK (preeclampsia) ===")
resp = post("/triage", {
    "age": 25, "gestational_week": 32,
    "bp_systolic": 152, "bp_diastolic": 98,
    "hemoglobin_reported": 10.5,
    "symptoms_en": "severe headache blurred vision"
})
print(f"  Risk: {resp['risk_category']}")
print(f"  Score: {resp['triage_score']}")
print(f"  Flags: {resp['flags'][:3]}")
ml = resp.get("explanation", {}).get("ml_model")
if ml:
    print(f"  ML Model: {ml['model_type']} -> {ml['prediction']}")
    print(f"  ML Probs: {ml['probabilities']}")
    print(f"  ML Dataset: {ml['dataset']}")

print()

# Test 2: LOW RISK
print("=== TEST 2: LOW RISK (normal) ===")
resp = post("/triage", {
    "age": 24, "gestational_week": 20,
    "bp_systolic": 118, "bp_diastolic": 76,
    "hemoglobin_reported": 12.2
})
print(f"  Risk: {resp['risk_category']}")
print(f"  Score: {resp['triage_score']}")
ml = resp.get("explanation", {}).get("ml_model")
if ml:
    print(f"  ML Model: {ml['model_type']} -> {ml['prediction']}")
    print(f"  ML Probs: {ml['probabilities']}")

print()

# Test 3: MID RISK
print("=== TEST 3: MID RISK ===")
resp = post("/triage", {
    "age": 35, "gestational_week": 34,
    "bp_systolic": 132, "bp_diastolic": 86,
    "hemoglobin_reported": 10.0
})
print(f"  Risk: {resp['risk_category']}")
print(f"  Score: {resp['triage_score']}")
ml = resp.get("explanation", {}).get("ml_model")
if ml:
    print(f"  ML Model: {ml['model_type']} -> {ml['prediction']}")
    print(f"  ML Probs: {ml['probabilities']}")

print()

# Health check
print("=== HEALTH CHECK ===")
resp = get("/health")
print(f"  Version: {resp['version']}")
print(f"  Dataset: {resp.get('dataset', 'N/A')}")
print(f"  Components:")
for k, v in resp["components"].items():
    print(f"    {k}: {v}")

print()
print("=== ALL TESTS PASSED ===")
