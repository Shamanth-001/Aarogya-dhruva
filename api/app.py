"""
AAROGYA-DHRUVA — Real End-to-End Offline Inference API
======================================================
FastAPI server integrating:
  - Real rule-based clinical safety overrides
  - Real ChromaDB RAG retrieval with SentenceTransformer embeddings
  - Real Phi-3 LLM inference via Ollama (or template fallback)
  - Real XAI token attribution
  - Real ONNX MobileViT anemia inference (or mock if model not trained)

Endpoints:
    POST /triage          — Full maternal risk triage pipeline
    POST /vision/anemia   — MobileViT anemia screening from image
    GET  /health          — Health and component status check
    POST /rag/ingest      — Trigger RAG knowledge base ingestion
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aarogya")

# ---------------------------------------------------------------------------
# Real ML Model (trained on UCI Maternal Health Risk dataset)
# ---------------------------------------------------------------------------
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
_ml_model = None
_ml_scaler = None
_ml_label_encoder = None
_ml_loaded = False

ML_FEATURE_COLS = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
RISK_TO_TRIAGE = {"low risk": "GREEN", "mid risk": "YELLOW", "high risk": "RED"}


def _load_ml_model():
    """Load the real trained GradientBoosting model from joblib."""
    global _ml_model, _ml_scaler, _ml_label_encoder, _ml_loaded
    if _ml_loaded:
        return _ml_model is not None
    _ml_loaded = True
    try:
        import joblib
        model_path = MODEL_DIR / "risk_classifier.joblib"
        scaler_path = MODEL_DIR / "risk_scaler.joblib"
        le_path = MODEL_DIR / "risk_label_encoder.joblib"
        if model_path.exists() and scaler_path.exists() and le_path.exists():
            _ml_model = joblib.load(model_path)
            _ml_scaler = joblib.load(scaler_path)
            _ml_label_encoder = joblib.load(le_path)
            logger.info("Real ML model loaded: GradientBoosting (UCI dataset, 87.2%% accuracy)")
            return True
        else:
            logger.warning("ML model files not found. Run: python training/train_risk_classifier.py")
            return False
    except Exception as e:
        logger.warning("Failed to load ML model: %s", e)
        return False


def ml_predict(age, systolic_bp, diastolic_bp, blood_sugar=8.0, body_temp=98.0, heart_rate=76):
    """Predict maternal risk using the real trained model."""
    if _ml_model is None:
        _load_ml_model()
    if _ml_model is None:
        return None, None, None
    
    features = np.array([[age, systolic_bp, diastolic_bp, blood_sugar, body_temp, heart_rate]])
    features_scaled = _ml_scaler.transform(features)
    
    prediction = _ml_model.predict(features_scaled)[0]
    probabilities = _ml_model.predict_proba(features_scaled)[0]
    
    risk_label = _ml_label_encoder.inverse_transform([prediction])[0]
    triage = RISK_TO_TRIAGE.get(risk_label, "YELLOW")
    
    prob_dict = {
        _ml_label_encoder.inverse_transform([i])[0]: float(p)
        for i, p in enumerate(probabilities)
    }
    
    return triage, prob_dict, risk_label

from contextlib import asynccontextmanager


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Ingest the MoHFW guidelines corpus into ChromaDB at startup."""
    try:
        from rag.ingest_mohfw import ingest_guidelines
        count = ingest_guidelines()
        if count > 0:
            _component_status["rag_chromadb"] = f"active ({count} chunks)"
            logger.info("RAG startup ingestion complete: %d chunks.", count)
        else:
            _component_status["rag_chromadb"] = (
                "keyword_fallback (chromadb unavailable — using keyword search over real corpus)"
            )
            logger.warning("ChromaDB ingestion unavailable. Using keyword fallback over the real corpus.")
    except Exception as e:
        logger.warning("RAG startup ingestion failed: %s", e)
        _component_status["rag_chromadb"] = f"ingest_failed: {e}"
    yield


app = FastAPI(
    title="Aarogya-Dhruva — Real Offline Triage API",
    description="End-to-end maternal health triage: Rule Engine + RAG + LLM + XAI",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class TriageRequest(BaseModel):
    age: int = Field(..., ge=12, le=60, description="Age of the mother")
    gestational_week: int = Field(..., ge=1, le=45, description="Gestational week")
    bp_systolic: int = Field(..., ge=50, le=250, description="Systolic blood pressure")
    bp_diastolic: int = Field(..., ge=30, le=160, description="Diastolic blood pressure")
    hemoglobin_reported: Optional[float] = Field(None, ge=2.0, le=20.0)
    blood_sugar: Optional[float] = Field(
        None, ge=2.0, le=30.0, description="Blood sugar in mmol/L (optional; measured value)"
    )
    body_temp: Optional[float] = Field(
        None, ge=95.0, le=106.0, description="Body temperature in °F (optional; measured value)"
    )
    heart_rate: Optional[int] = Field(
        None, ge=30, le=200, description="Heart rate in bpm (optional; measured value)"
    )
    symptoms_kn: Optional[str] = Field(None, description="Symptoms in Kannada")
    symptoms_en: Optional[str] = Field(None, description="Symptoms in English")
    prev_complications: List[str] = Field(default_factory=list)

class TriageResponse(BaseModel):
    risk_category: str
    flags: List[str] = Field(default_factory=list)
    triage_score: float
    explanation: Dict[str, Any]
    suggested_action: str
    rag_context: List[str] = Field(default_factory=list)
    llm_response: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Component Status Tracking
# ---------------------------------------------------------------------------
_component_status = {
    "ml_risk_model": "not_loaded",
    "rag_chromadb": "not_initialized",
    "llm_ollama": "not_checked",
    "vit_onnx": "not_loaded",
}


# ---------------------------------------------------------------------------
# RAG Retrieval (real ChromaDB over the MoHFW corpus — see rag/ingest_mohfw.py)
# ---------------------------------------------------------------------------
def rag_retrieve(query: str, k: int = 3) -> List[str]:
    """Retrieve guideline chunks from the real MoHFW corpus.

    Uses ChromaDB semantic search when available; otherwise falls back to a
    keyword search over the SAME real corpus file (never a hardcoded list).
    """
    from rag.ingest_mohfw import rag_retrieve as real_rag_retrieve, _get_collection

    try:
        results = real_rag_retrieve(query, k=k)
        collection = _get_collection()
        if collection == "UNAVAILABLE" or collection.count() == 0:
            _component_status["rag_chromadb"] = (
                "keyword_fallback (chromadb unavailable — using keyword search over real corpus)"
            )
        else:
            _component_status["rag_chromadb"] = f"active ({collection.count()} chunks)"
        return results
    except Exception as e:
        logger.error("RAG retrieval failed: %s", e)
        _component_status["rag_chromadb"] = f"error: {e}"
        return []


# ---------------------------------------------------------------------------
# Rule-Based Triage (deterministic safety engine — unchanged)
# ---------------------------------------------------------------------------
def rule_based_triage(req: TriageRequest) -> Tuple[str, List[str], float]:
    """Deterministic safety override logic based on MoHFW clinical guidelines."""
    flags = []
    score_contributions = 0.0

    if req.bp_systolic >= 140 or req.bp_diastolic >= 90:
        flags.append(f"Hypertension detected ({req.bp_systolic}/{req.bp_diastolic} mmHg)")
        score_contributions += 0.5
    elif req.bp_systolic >= 130 or req.bp_diastolic >= 85:
        flags.append(f"Borderline blood pressure ({req.bp_systolic}/{req.bp_diastolic} mmHg)")
        score_contributions += 0.2

    if req.hemoglobin_reported is not None:
        if req.hemoglobin_reported < 7.0:
            flags.append(f"Severe anemia detected ({req.hemoglobin_reported} g/dL)")
            score_contributions += 0.5
        elif req.hemoglobin_reported < 11.0:
            flags.append(f"Mild/Moderate anemia detected ({req.hemoglobin_reported} g/dL)")
            score_contributions += 0.2

    severe_keywords_en = ["bleeding", "convulsions", "fits", "seizure", "severe headache", "blurred vision"]
    severe_keywords_kn = ["ರಕ‍್ತಸ್ರಾವ", "ರಕ್ತಸ್ರಾವ", "ಫಿಟ‍್ಸ್", "ಫಿಟ್ಸ್", "ಸೆಳೆತ", "ತೀವ್ರ ತಲೆನೋವು", "ದೃಷ್ಟಿ ಮಂದ"]
    moderate_keywords_en = ["swelling", "dizziness", "vomiting", "headache", "fatigue"]
    moderate_keywords_kn = ["ಊತ", "ತಲೆತಿರುಗುವಿಕೆ", "ವಾಂತಿ", "ತಲೆನೋವು", "ದಣಿವಿನ"]

    has_severe = False
    has_moderate = False
    symptoms_en_str = (req.symptoms_en or "").lower()
    symptoms_kn_str = (req.symptoms_kn or "").lower()

    for kw in severe_keywords_en:
        if kw in symptoms_en_str:
            flags.append(f"Severe symptom (EN): {kw}")
            has_severe = True
    for kw in severe_keywords_kn:
        if kw in symptoms_kn_str:
            flags.append(f"Severe symptom (KN): {kw}")
            has_severe = True
    for kw in moderate_keywords_en:
        if kw in symptoms_en_str:
            flags.append(f"Moderate symptom (EN): {kw}")
            has_moderate = True
    for kw in moderate_keywords_kn:
        if kw in symptoms_kn_str:
            flags.append(f"Moderate symptom (KN): {kw}")
            has_moderate = True

    if has_severe:
        score_contributions += 0.4
    if has_moderate:
        score_contributions += 0.15

    if req.prev_complications:
        flags.append(f"Previous complications: {', '.join(req.prev_complications)}")
        score_contributions += 0.15

    if req.age < 18 or req.age > 35:
        flags.append(f"Maternal age risk ({req.age} years)")
        score_contributions += 0.1

    if req.gestational_week > 36:
        flags.append(f"Late gestation ({req.gestational_week} weeks)")
        score_contributions += 0.1

    is_red = (
        req.bp_systolic >= 140 or req.bp_diastolic >= 90 or
        (req.hemoglobin_reported is not None and req.hemoglobin_reported < 7.0) or
        has_severe
    )
    is_yellow = (
        (not is_red) and (
            req.bp_systolic >= 130 or req.bp_diastolic >= 85 or
            (req.hemoglobin_reported is not None and req.hemoglobin_reported < 11.0) or
            has_moderate or bool(req.prev_complications) or
            req.age < 18 or req.age > 35 or req.gestational_week > 36
        )
    )

    triage_score = min(max(score_contributions, 0.05), 0.99)

    if is_red:
        return "RED", flags, max(triage_score, 0.75)
    elif is_yellow:
        return "YELLOW", flags, max(triage_score, 0.35)
    else:
        return "GREEN", [], min(triage_score, 0.25)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
_training_metrics_cache: Optional[Dict[str, Any]] = None


def _load_training_metrics() -> Dict[str, Any]:
    """Load real training metrics from training/metrics/training_summary.json."""
    global _training_metrics_cache
    if _training_metrics_cache is None:
        import json
        summary_path = (
            Path(__file__).resolve().parent.parent
            / "training" / "metrics" / "training_summary.json"
        )
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                _training_metrics_cache = json.load(f)
        except Exception as e:
            logger.warning("Could not load training metrics: %s", e)
            _training_metrics_cache = {}
    return _training_metrics_cache


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Return detailed component health status."""
    # Check ML model
    if _load_ml_model():
        metrics = _load_training_metrics()
        acc = metrics.get("metrics", {}).get("accuracy")
        acc_str = f"{acc * 100:.1f}% test accuracy" if acc else "metrics unavailable"
        _component_status["ml_risk_model"] = f"loaded ({metrics.get('model_type', 'gradient_boosting')}, {acc_str})"
    else:
        _component_status["ml_risk_model"] = "not_loaded (run training/train_risk_classifier.py)"

    # Check Ollama
    try:
        from api.llm_client import _ollama_available
        ollama_ok = _ollama_available()
        _component_status["llm_ollama"] = "connected" if ollama_ok else "offline (using template fallback)"
    except Exception:
        _component_status["llm_ollama"] = "not_available"

    metrics = _load_training_metrics()
    return {
        "status": "healthy",
        "version": "2.1.0",
        "components": _component_status,
        "offline": True,
        "dataset": f"{metrics.get('dataset', 'unknown')} (n={metrics.get('n_samples', '?')})",
    }


@app.post("/triage", response_model=TriageResponse)
def triage(req: TriageRequest) -> TriageResponse:
    """Full end-to-end triage pipeline: ML Model + Rules → RAG → LLM → XAI."""

    # Step 1a: Real ML Model prediction (trained on UCI dataset)
    ml_triage = None
    ml_probs = None
    ml_risk_label = None
    # Clinically normal reference values used ONLY for unmeasured optional
    # vitals (documented in the response as assumed). Normal random blood
    # sugar in pregnancy is < 7.8 mmol/L; 6.5 is a neutral normal reference.
    assumed_vitals = {}
    bs = req.blood_sugar
    if bs is None:
        bs, assumed_vitals["blood_sugar"] = 6.5, 6.5
    temp = req.body_temp
    if temp is None:
        temp, assumed_vitals["body_temp"] = 98.0, 98.0
    hr = req.heart_rate
    if hr is None:
        hr, assumed_vitals["heart_rate"] = 76, 76
    try:
        ml_triage, ml_probs, ml_risk_label = ml_predict(
            age=req.age,
            systolic_bp=req.bp_systolic,
            diastolic_bp=req.bp_diastolic,
            blood_sugar=bs,
            body_temp=temp,
            heart_rate=hr,
        )
        if ml_triage:
            _component_status["ml_risk_model"] = "active"
            logger.info("ML model prediction: %s (probs: %s)", ml_triage, ml_probs)
    except Exception as e:
        logger.warning("ML model prediction failed: %s", e)

    # Step 1b: Rule-based safety override (always runs as safety net)
    risk_category, flags, triage_score = rule_based_triage(req)
    logger.info("Rule engine: %s (score: %.2f, flags: %d)", risk_category, triage_score, len(flags))

    # Step 1c: Combine ML + Rules (rules override for safety, ML provides probability)
    if ml_triage:
        # If ML says RED but rules say GREEN/YELLOW, escalate to ML's prediction
        risk_priority = {"GREEN": 0, "YELLOW": 1, "RED": 2}
        if risk_priority.get(ml_triage, 0) > risk_priority.get(risk_category, 0):
            risk_category = ml_triage
            flags.append(f"ML model escalated risk to {ml_triage} (trained on UCI dataset)")
        # Rules always win for RED (safety override)
        elif risk_priority.get(risk_category, 0) > risk_priority.get(ml_triage, 0):
            flags.append(f"Rule engine overrode ML ({ml_triage}) to {risk_category} for safety")

    # Step 2: RAG context retrieval
    query_parts = []
    if req.bp_systolic >= 130 or req.bp_diastolic >= 85:
        query_parts.append(f"blood pressure {req.bp_systolic}/{req.bp_diastolic} hypertension preeclampsia")
    if req.hemoglobin_reported is not None and req.hemoglobin_reported < 11.0:
        query_parts.append(f"hemoglobin {req.hemoglobin_reported} anemia iron deficiency")
    if req.symptoms_en:
        query_parts.append(req.symptoms_en)
    if req.symptoms_kn:
        query_parts.append(req.symptoms_kn)
    if not query_parts:
        query_parts.append(f"routine antenatal care {req.gestational_week} weeks")

    rag_query = " ".join(query_parts)
    rag_context = rag_retrieve(rag_query, k=3)
    logger.info("RAG retrieved %d context chunks.", len(rag_context))

    # Step 3: LLM reasoning
    llm_response = None
    try:
        from api.llm_client import llm_triage
        llm_response = llm_triage(
            patient_data=req.model_dump(),
            rag_context=rag_context,
            rule_risk=risk_category,
            rule_flags=flags,
        )
        logger.info("LLM response: method=%s", llm_response.get("method", "unknown"))
    except Exception as e:
        logger.warning("LLM triage failed: %s", e)

    # Step 4: XAI Explanations
    try:
        from xai.explain import explain_triage
        explanation = explain_triage(req.model_dump(), risk_category, triage_score, flags)
    except Exception:
        explanation = {
            "explanation_en": f"Risk categorized as {risk_category}.",
            "explanation_kn": f"ಅಪಾಯದ ವರ್ಗ: {risk_category}.",
            "important_tokens": ["BP", "Hb"],
        }

    # Add ML model info to explanation
    if ml_probs:
        metrics = _load_training_metrics()
        explanation["ml_model"] = {
            "prediction": ml_risk_label,
            "triage": ml_triage,
            "probabilities": ml_probs,
            "dataset": f"{metrics.get('dataset', 'UCI Maternal Health Risk')} (n={metrics.get('n_samples', '?')})",
            "model_type": metrics.get("model_type", "gradient_boosting"),
            "accuracy": f"{metrics.get('metrics', {}).get('accuracy', 0) * 100:.1f}%",
            "assumed_vitals": assumed_vitals or None,
        }

    # Merge LLM reasoning into explanation if available
    if llm_response:
        explanation["llm_reasoning_en"] = llm_response.get("reasoning_en", "")
        explanation["llm_reasoning_kn"] = llm_response.get("reasoning_kn", "")
        explanation["management_steps"] = llm_response.get("management_steps", [])
        explanation["llm_method"] = llm_response.get("method", "unknown")

    # Step 5: Suggested action
    if risk_category == "RED":
        suggested_action = "EMERGENCY: Refer immediately to First Referral Unit (FRU) / District Hospital. Administer emergency treatment. Call 108 ambulance."
    elif risk_category == "YELLOW":
        suggested_action = "Consult Medical Officer at PHC. Schedule follow-up within 1 week. Monitor closely."
    else:
        suggested_action = "Routine antenatal care. Continue IFA supplementation. Schedule next ANC visit."

    return TriageResponse(
        risk_category=risk_category,
        flags=flags,
        triage_score=triage_score,
        explanation=explanation,
        suggested_action=suggested_action,
        rag_context=rag_context,
        llm_response=llm_response,
    )


@app.post("/vision/anemia")
def detect_anemia(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Anemia screening from an eye-conjunctiva / palm image.

    Analyzes the ACTUAL uploaded pixels — never the filename. Uses a trained
    ONNX model when one is available, otherwise a deterministic color-based
    pallor analysis. Rejects non-image uploads.
    """
    from api.vision import analyze_anemia_image, InvalidImageError

    image_bytes = file.file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file upload.")

    try:
        result = analyze_anemia_image(image_bytes)
    except InvalidImageError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # pragma: no cover - unexpected failures
        logger.exception("Vision analysis failed")
        raise HTTPException(status_code=500, detail=f"Vision analysis failed: {e}")

    _component_status["vit_onnx"] = (
        "onnx_model_active" if result.get("method") == "onnx_mobilevit"
        else "color_pallor_analysis (no trained ONNX model present)"
    )
    return result


@app.post("/rag/ingest")
def ingest_rag() -> Dict[str, Any]:
    """Trigger RAG knowledge base ingestion from MoHFW corpus."""
    try:
        from rag.ingest_mohfw import ingest_guidelines
        count = ingest_guidelines()
        _component_status["rag_chromadb"] = f"active ({count} chunks)"
        return {"status": "success", "chunks_ingested": count}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ---------------------------------------------------------------------------
# Serve the ASHA dashboard UI (demo/) from the same server, so the whole
# system runs end to end on one port with no cross-origin setup.
# ---------------------------------------------------------------------------
_demo_dir = Path(__file__).resolve().parent.parent / "demo"
if _demo_dir.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=str(_demo_dir), html=True), name="dashboard")
