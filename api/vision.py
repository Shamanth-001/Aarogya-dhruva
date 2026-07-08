"""
AAROGYA-DHRUVA — Anemia Screening Vision Module
================================================
Real image analysis for anemia screening from conjunctiva / palm images.

Two inference paths (in priority order):
  1. Trained ONNX model (if a real trained model exists at VIT_MODEL_PATH
     — must be a valid ONNX graph, produced by models/vit_anemia/train_vit.py
     on a real labeled dataset).
  2. Color-based pallor analysis (default): deterministic analysis of the
     actual uploaded image pixels. Conjunctival/palmar pallor (reduced
     redness) is a clinically documented correlate of low hemoglobin.
     This is a screening heuristic — NOT a diagnostic device — and every
     response is labeled with the method used.

This module NEVER inspects filenames and NEVER fabricates results:
invalid/non-image uploads are rejected with an error.
"""

from __future__ import annotations

import io
import logging
import os
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger("vision")

ONNX_MODEL_PATH = os.getenv(
    "VIT_MODEL_PATH", "./models/vit_anemia/mobilevit_anemia_int8.onnx"
)

_onnx_session = None
_onnx_checked = False

CLASS_LABELS = {0: "Normal", 1: "Mild/Moderate Anemia", 2: "Severe Anemia"}
CLASS_RISK = {0: "GREEN", 1: "YELLOW", 2: "RED"}


class InvalidImageError(ValueError):
    """Raised when the uploaded bytes are not a decodable image."""


def _load_image(image_bytes: bytes):
    """Decode uploaded bytes into a PIL RGB image or raise InvalidImageError."""
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()  # validate integrity
        # verify() invalidates the fp; reopen for actual use
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return image
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise InvalidImageError(f"Uploaded file is not a valid image: {e}") from e


def _get_onnx_session():
    """Lazily load the ONNX model if a valid graph file exists."""
    global _onnx_session, _onnx_checked
    if _onnx_checked:
        return _onnx_session
    _onnx_checked = True
    if not os.path.exists(ONNX_MODEL_PATH):
        # Detect an orphaned external-weights file (.onnx.data) whose main
        # .onnx graph file is missing — a common sign of an incomplete
        # export or a graph file excluded from version control.
        if os.path.exists(ONNX_MODEL_PATH + ".data"):
            logger.warning(
                "Found external weights file %s.data but the main ONNX graph "
                "file %s is missing. The model cannot be loaded without it — "
                "re-export via models/vit_anemia/train_vit.py. "
                "Falling back to color-based pallor analysis.",
                ONNX_MODEL_PATH,
                ONNX_MODEL_PATH,
            )
        else:
            logger.info(
                "No trained ONNX model at %s. Using color-based pallor analysis.",
                ONNX_MODEL_PATH,
            )
        return None
    try:
        import onnxruntime as ort

        _onnx_session = ort.InferenceSession(ONNX_MODEL_PATH)
        logger.info("Loaded trained ONNX anemia model: %s", ONNX_MODEL_PATH)
    except Exception as e:
        logger.warning("Failed to load ONNX model (%s). Using color analysis.", e)
        _onnx_session = None
    return _onnx_session


def _onnx_inference(image) -> Optional[Dict[str, Any]]:
    """Run real ONNX inference. Returns None if no model is available."""
    session = _get_onnx_session()
    if session is None:
        return None

    img = image.resize((256, 256))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # BCHW

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: arr})
    logits = outputs[0][0]
    # softmax for probabilities
    exp = np.exp(logits - np.max(logits))
    probs = exp / exp.sum()

    class_idx = int(np.argmax(probs))
    return {
        "status": "success",
        "method": "onnx_mobilevit",
        "model": "MobileViT ONNX (trained model inference)",
        "label": CLASS_LABELS[class_idx],
        "risk_category": CLASS_RISK[class_idx],
        "confidence": float(np.max(probs)),
        "probabilities": {CLASS_LABELS[i]: float(probs[i]) for i in range(len(probs))},
    }


def _pallor_analysis(image) -> Dict[str, Any]:
    """
    Deterministic color-based pallor analysis of the actual image pixels.

    Method:
      - Crop the central region (where the conjunctiva/palm is framed).
      - Compute the redness ratio R/(R+G+B) and saturation over that region.
      - Higher redness/saturation indicates well-perfused tissue (higher Hb);
        pale, desaturated tissue indicates possible anemia.
      - Map the pallor score to an estimated Hb range using a linear model
        anchored to clinical bounds (pallor threshold ~ Hb 7 and 11 g/dL).

    This is a screening heuristic operating on real pixel data. It is always
    labeled as `color_pallor_analysis` so the caller knows a trained
    neural model was NOT used.
    """
    img = image.resize((256, 256))
    arr = np.asarray(img, dtype=np.float64)

    # Central crop: middle 50% of the frame
    h, w, _ = arr.shape
    region = arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, :]

    r = region[..., 0]
    g = region[..., 1]
    b = region[..., 2]
    total = r + g + b + 1e-6

    # Redness ratio: fraction of luminance carried by the red channel.
    # Neutral gray = 1/3. Healthy conjunctiva/palmar tissue is red-dominant.
    redness = float(np.mean(r / total))

    # Saturation (pallor = low saturation, washed-out tissue)
    maxc = np.max(region, axis=-1)
    minc = np.min(region, axis=-1)
    saturation = float(np.mean((maxc - minc) / (maxc + 1e-6)))

    # Combined perfusion score in [0, 1]:
    #   redness 0.333 (gray) -> 0.0 ; redness 0.55+ (strong red) -> 1.0
    redness_score = float(np.clip((redness - 1.0 / 3.0) / (0.55 - 1.0 / 3.0), 0.0, 1.0))
    perfusion = float(np.clip(0.7 * redness_score + 0.3 * saturation, 0.0, 1.0))

    # Linear Hb estimate anchored to clinical bands:
    #   perfusion 0.0 -> ~5 g/dL, perfusion 1.0 -> ~15 g/dL
    hb_estimate = round(5.0 + perfusion * 10.0, 1)

    if hb_estimate < 7.0:
        label, risk = "Severe Anemia (suspected)", "RED"
    elif hb_estimate < 11.0:
        label, risk = "Mild/Moderate Anemia (suspected)", "YELLOW"
    else:
        label, risk = "Normal (no pallor detected)", "GREEN"

    # Confidence reflects how far the score is from decision boundaries
    dist_to_boundary = min(abs(hb_estimate - 7.0), abs(hb_estimate - 11.0))
    confidence = round(float(np.clip(0.5 + dist_to_boundary / 8.0, 0.5, 0.9)), 2)

    return {
        "status": "success",
        "method": "color_pallor_analysis",
        "model": "Deterministic conjunctival pallor color analysis (real pixel data; screening heuristic, not a trained neural network)",
        "label": label,
        "risk_category": risk,
        "hemoglobin_estimated": hb_estimate,
        "confidence": confidence,
        "analysis": {
            "redness_ratio": round(redness, 4),
            "saturation": round(saturation, 4),
            "perfusion_score": round(perfusion, 4),
            "region_analyzed": "central 50% crop",
        },
        "disclaimer": "Screening estimate from image color analysis only. Confirm with a laboratory hemoglobin test.",
    }


def analyze_anemia_image(image_bytes: bytes) -> Dict[str, Any]:
    """
    Full anemia screening pipeline for an uploaded image.

    Raises:
        InvalidImageError: if the bytes are not a decodable image.
    """
    image = _load_image(image_bytes)

    onnx_result = _onnx_inference(image)
    if onnx_result is not None:
        return onnx_result

    return _pallor_analysis(image)
