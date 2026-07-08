"""
AAROGYA-DHRUVA — Ollama LLM Client
====================================
Connects to a local Ollama instance running Phi-3-mini for real LLM inference.
Falls back to rule-based template responses if Ollama is not running.

Setup:
    1. Install Ollama: https://ollama.com/download
    2. Pull model: ollama pull phi3:mini
    3. Start server: ollama serve (runs on localhost:11434)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("llm-client")

OLLAMA_BASE = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:mini")


def _ollama_available() -> bool:
    """Check if Ollama is running."""
    try:
        import httpx
        resp = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=2.0)
        return resp.status_code == 200
    except Exception:
        return False


def llm_triage(
    patient_data: Dict[str, Any],
    rag_context: List[str],
    rule_risk: str,
    rule_flags: List[str],
) -> Dict[str, Any]:
    """
    Generate a clinical triage recommendation using the LLM.
    
    Args:
        patient_data: Patient vitals and symptoms
        rag_context: Retrieved MoHFW guideline chunks
        rule_risk: Rule-based override risk category (RED/YELLOW/GREEN)
        rule_flags: Safety flags from the rule engine
    
    Returns:
        Dict with llm_reasoning, llm_risk, confidence, and bilingual outputs.
    """
    # Build the prompt with RAG context
    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(patient_data, rag_context, rule_risk, rule_flags)

    # Try Ollama first
    if _ollama_available():
        try:
            return _call_ollama(system_prompt, user_prompt, rule_risk)
        except Exception as e:
            logger.warning("Ollama call failed: %s. Using template fallback.", e)

    # Fallback: generate structured response from templates
    logger.info("Ollama not available. Using template-based LLM response.")
    return _template_fallback(patient_data, rule_risk, rule_flags, rag_context)


def _build_system_prompt() -> str:
    return """You are Aarogya-Dhruva, a clinical decision support AI for ASHA workers in rural India.

Your role:
1. Assess maternal health risk based on patient vitals and symptoms
2. Classify into RED (critical/emergency), YELLOW (moderate risk), or GREEN (normal)
3. Provide clear management instructions following MoHFW guidelines
4. Give bilingual explanations in English AND Kannada
5. ALWAYS err on the side of caution — when in doubt, escalate

CRITICAL SAFETY RULES:
- BP ≥ 140/90 → always RED (preeclampsia risk)
- Hb < 7 g/dL → always RED (severe anemia)
- Vaginal bleeding → always RED (antepartum hemorrhage)
- Convulsions/fits → always RED (eclampsia)
- These overrides CANNOT be downgraded by any other factor

Respond in this JSON format:
{
  "risk_category": "RED|YELLOW|GREEN",
  "reasoning_en": "English clinical reasoning",
  "reasoning_kn": "Kannada clinical reasoning",
  "management_steps": ["step1", "step2", ...],
  "confidence": 0.0-1.0,
  "referral_needed": true|false,
  "referral_level": "PHC|FRU|District Hospital|None"
}"""


def _build_user_prompt(
    patient_data: Dict[str, Any],
    rag_context: List[str],
    rule_risk: str,
    rule_flags: List[str],
) -> str:
    # Format patient data
    lines = [
        f"Patient Age: {patient_data.get('age', 'Unknown')} years",
        f"Gestational Week: {patient_data.get('gestational_week', 'Unknown')}",
        f"Blood Pressure: {patient_data.get('bp_systolic', '?')}/{patient_data.get('bp_diastolic', '?')} mmHg",
    ]

    hb = patient_data.get("hemoglobin_reported")
    if hb is not None:
        lines.append(f"Hemoglobin: {hb} g/dL")

    symptoms_en = patient_data.get("symptoms_en")
    if symptoms_en:
        lines.append(f"Symptoms (English): {symptoms_en}")

    symptoms_kn = patient_data.get("symptoms_kn")
    if symptoms_kn:
        lines.append(f"Symptoms (Kannada): {symptoms_kn}")

    prev = patient_data.get("prev_complications", [])
    if prev:
        lines.append(f"Previous Complications: {', '.join(prev)}")

    patient_str = "\n".join(lines)

    # Format RAG context
    rag_str = "\n\n".join(f"[Guideline {i+1}]: {ctx}" for i, ctx in enumerate(rag_context[:3]))

    # Format safety overrides
    flags_str = "\n".join(f"- {f}" for f in rule_flags) if rule_flags else "None"

    return f"""PATIENT DATA:
{patient_str}

RELEVANT MoHFW GUIDELINES:
{rag_str}

SAFETY ENGINE OVERRIDE: {rule_risk}
TRIGGERED FLAGS:
{flags_str}

Based on the above patient data and guidelines, provide your triage assessment in the required JSON format. The safety engine has classified this as {rule_risk}. You may agree or provide additional reasoning, but you CANNOT downgrade a RED classification."""


def _call_ollama(system_prompt: str, user_prompt: str, rule_risk: str) -> Dict[str, Any]:
    """Make actual HTTP call to Ollama API."""
    import httpx

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": user_prompt,
        "system": system_prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "top_p": 0.9,
            "num_predict": 512,
        }
    }

    logger.info("Calling Ollama (%s) for triage...", OLLAMA_MODEL)
    response = httpx.post(
        f"{OLLAMA_BASE}/api/generate",
        json=payload,
        timeout=120.0,  # LLM can be slow on CPU
    )
    response.raise_for_status()
    result = response.json()
    raw_text = result.get("response", "")

    logger.info("Ollama response received (%d chars).", len(raw_text))

    # Try to parse JSON from response
    try:
        # Find JSON in the response
        json_start = raw_text.find("{")
        json_end = raw_text.rfind("}") + 1
        if json_start >= 0 and json_end > json_start:
            parsed = json.loads(raw_text[json_start:json_end])
            # Enforce safety override
            if rule_risk == "RED":
                parsed["risk_category"] = "RED"
            return {
                "llm_risk": parsed.get("risk_category", rule_risk),
                "reasoning_en": parsed.get("reasoning_en", raw_text[:300]),
                "reasoning_kn": parsed.get("reasoning_kn", "LLM ವಿಶ್ಲೇಷಣೆ ಲಭ್ಯ."),
                "management_steps": parsed.get("management_steps", []),
                "confidence": parsed.get("confidence", 0.8),
                "referral_needed": parsed.get("referral_needed", rule_risk == "RED"),
                "referral_level": parsed.get("referral_level", "FRU" if rule_risk == "RED" else "PHC"),
                "method": f"ollama:{OLLAMA_MODEL}",
                "is_llm": True,
                "raw_response": raw_text[:500],
            }
    except json.JSONDecodeError:
        pass

    # If JSON parsing fails, return raw text as reasoning
    return {
        "llm_risk": rule_risk,
        "reasoning_en": raw_text[:400],
        "reasoning_kn": "LLM ವಿಶ್ಲೇಷಣೆ ಲಭ್ಯ.",
        "management_steps": [],
        "confidence": 0.7,
        "referral_needed": rule_risk == "RED",
        "referral_level": "FRU" if rule_risk == "RED" else "None",
        "method": f"ollama:{OLLAMA_MODEL} (raw)",
        "is_llm": True,
        "raw_response": raw_text[:500],
    }


def _template_fallback(
    patient_data: Dict[str, Any],
    risk: str,
    flags: List[str],
    rag_context: List[str],
) -> Dict[str, Any]:
    """
    Deterministic RULE-BASED clinical guidance used when Ollama is unavailable.

    This is NOT LLM output. It derives management steps directly from the
    patient's actual vitals and MoHFW protocol thresholds, and is labeled
    as such in the response (`is_llm: False`, `method: rule_based_protocol`).
    """
    bp_sys = patient_data.get("bp_systolic", 120)
    bp_dia = patient_data.get("bp_diastolic", 80)
    hb = patient_data.get("hemoglobin_reported")
    symptoms = patient_data.get("symptoms_en", "")

    if risk == "RED":
        reasons = []
        steps = []
        if bp_sys >= 140 or bp_dia >= 90:
            reasons.append(f"Severe hypertension detected ({bp_sys}/{bp_dia} mmHg) — meets MoHFW criteria for preeclampsia")
            steps.extend([
                "Administer MgSO4 loading dose (4g IV + 5g IM each buttock)",
                "Start antihypertensive (Labetalol 20mg IV or Nifedipine 10mg oral)",
                "Monitor BP every 15 minutes",
            ])
        if hb is not None and hb < 7.0:
            reasons.append(f"Severe anemia (Hb {hb} g/dL < 7.0) — requires urgent transfusion per MoHFW protocol")
            steps.extend([
                "Start IV Normal Saline",
                "Arrange PRBC transfusion at District Hospital",
                "Furosemide 20mg IV to prevent fluid overload",
            ])
        if "bleeding" in symptoms.lower():
            reasons.append("Antepartum hemorrhage — danger sign requiring immediate referral")
            steps.extend([
                "DO NOT perform vaginal examination",
                "Lay patient flat, legs elevated",
                "Keep patient warm, nothing by mouth",
            ])
        steps.append("Refer IMMEDIATELY to First Referral Unit (FRU) / District Hospital")
        steps.append("Arrange emergency transport (108 ambulance)")

        reasoning_en = "CRITICAL: " + ". ".join(reasons) + "."
        reasoning_kn = f"ತುರ್ತು: ತೀವ್ರ ಅಪಾಯದ ಅಂಶಗಳು ಕಂಡುಬಂದಿವೆ. ತಕ್ಷಣ ಉನ್ನತ ಆಸ್ಪತ್ರೆಗೆ (FRU) ರೆಫರ್ ಮಾಡಿ."
        return {
            "llm_risk": "RED",
            "reasoning_en": reasoning_en,
            "reasoning_kn": reasoning_kn,
            "management_steps": steps,
            "confidence": None,
            "referral_needed": True,
            "referral_level": "FRU/District Hospital",
            "method": "rule_based_protocol (Ollama unavailable — not LLM output)",
            "is_llm": False,
        }

    elif risk == "YELLOW":
        reasons = []
        steps = []
        if bp_sys >= 130 or bp_dia >= 85:
            reasons.append(f"Borderline blood pressure ({bp_sys}/{bp_dia} mmHg)")
            steps.append("Repeat BP after 4 hours rest")
        if hb is not None and hb < 11.0:
            reasons.append(f"Mild/moderate anemia (Hb {hb} g/dL)")
            steps.extend(["Increase IFA to 2 tablets daily", "Dietary counseling for iron-rich foods"])
        steps.append("Schedule follow-up at PHC within 1 week")
        steps.append("Counsel on danger signs of preeclampsia")

        reasoning_en = "MODERATE RISK: " + ". ".join(reasons) + ". Close monitoring recommended."
        reasoning_kn = "ಮಧ್ಯಮ ಅಪಾಯ: ನಿಕಟ ಮೇಲ್ವಿಚಾರಣೆ ಅಗತ್ಯ. PHC ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ."
        return {
            "llm_risk": "YELLOW",
            "reasoning_en": reasoning_en,
            "reasoning_kn": reasoning_kn,
            "management_steps": steps,
            "confidence": None,
            "referral_needed": False,
            "referral_level": "PHC",
            "method": "rule_based_protocol (Ollama unavailable — not LLM output)",
            "is_llm": False,
        }

    else:
        return {
            "llm_risk": "GREEN",
            "reasoning_en": "All vitals and symptoms are within normal limits. Continue routine antenatal care with IFA supplementation.",
            "reasoning_kn": "ಎಲ್ಲಾ ಪರೀಕ್ಷಾ ಫಲಿತಾಂಶಗಳು ಸಾಮಾನ್ಯ. ನಿಯಮಿತ ಪ್ರಸವಪೂರ್ವ ಆರೈಕೆ ಮುಂದುವರಿಸಿ.",
            "management_steps": [
                "Continue IFA supplementation daily",
                "Schedule next ANC visit as per schedule",
                "Counsel on nutrition and danger signs",
            ],
            "confidence": None,
            "referral_needed": False,
            "referral_level": "None",
            "method": "rule_based_protocol (Ollama unavailable — not LLM output)",
            "is_llm": False,
        }
