/**
 * AAROGYA-DHRUVA — ASHA Triage Dashboard Client
 * =============================================
 * Thin client for the real FastAPI backend. ALL analysis (rules, ML model,
 * RAG, XAI, vision) happens server-side. This file contains no simulation,
 * no hardcoded knowledge base, and no fabricated values.
 *
 * Start the backend first:
 *     uvicorn api.app:app --port 8000
 */

const API_BASE = window.AAROGYA_API_BASE || "http://localhost:8000";

let uploadedImageFile = null;

// ============================================================
// Init
// ============================================================
document.addEventListener("DOMContentLoaded", () => {
    checkBackendHealth();

    const form = document.getElementById("triage-form");
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        await runTriage();
    });

    const imageUpload = document.getElementById("image-upload");
    imageUpload.addEventListener("change", (e) => {
        const file = e.target.files[0];
        if (file) {
            setUploadedImage(file);
        }
    });
});

async function checkBackendHealth() {
    const statusText = document.getElementById("status-text");
    const connectionBadge = document.getElementById("connection-badge");
    try {
        const response = await fetch(`${API_BASE}/health`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const health = await response.json();
        statusText.textContent = `API Connected (v${health.version})`;
        connectionBadge.className = "status-badge connected";
        const modeLabel = document.getElementById("mode-label");
        if (modeLabel && health.dataset) {
            modeLabel.textContent = health.dataset;
        }
    } catch (err) {
        statusText.textContent = "Backend offline";
        connectionBadge.className = "status-badge offline";
        showError(
            `Cannot reach the backend at ${API_BASE}. ` +
            "Start it with: uvicorn api.app:app --port 8000"
        );
    }
}

function showError(message) {
    const idle = document.getElementById("result-idle");
    idle.style.display = "block";
    document.getElementById("result-evaluated").style.display = "none";
    idle.querySelector("h3").textContent = "Backend Unavailable";
    idle.querySelector("p").textContent = message;
}

// ============================================================
// Image upload (sent to the real /vision/anemia endpoint)
// ============================================================
function setUploadedImage(file) {
    uploadedImageFile = file;
    const dropZone = document.getElementById("drop-zone");
    const objectUrl = URL.createObjectURL(file);
    dropZone.innerHTML = `
        <img src="${objectUrl}" alt="Uploaded conjunctiva image preview"
             style="max-width:120px;max-height:90px;border-radius:8px;object-fit:cover;" />
        <span class="drop-text">${file.name} — will be analyzed by the backend</span>
    `;
}

async function analyzeAnemiaImage() {
    if (!uploadedImageFile) return null;
    const formData = new FormData();
    formData.append("file", uploadedImageFile);
    const res = await fetch(`${API_BASE}/vision/anemia`, {
        method: "POST",
        body: formData,
    });
    if (!res.ok) {
        const detail = (await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`;
        throw new Error(`Vision analysis failed: ${detail}`);
    }
    return res.json();
}

// ============================================================
// Triage (real backend call)
// ============================================================
async function runTriage() {
    const loaderBtn = document.getElementById("submit-triage-btn");
    loaderBtn.classList.add("loading");

    try {
        // Step 1: if an image is uploaded, get a REAL vision analysis first
        let visionResult = null;
        if (uploadedImageFile) {
            visionResult = await analyzeAnemiaImage();
        }

        // Step 2: build payload from actual form values
        const hbVal = document.getElementById("input-hb").value;
        let hemoglobin = hbVal ? parseFloat(hbVal) : null;
        // Use vision-estimated Hb only when no measured value was entered
        if (hemoglobin === null && visionResult && visionResult.hemoglobin_estimated != null) {
            hemoglobin = visionResult.hemoglobin_estimated;
        }

        const payload = {
            age: parseInt(document.getElementById("input-age").value, 10),
            gestational_week: parseInt(document.getElementById("input-week").value, 10),
            bp_systolic: parseInt(document.getElementById("input-systolic").value, 10),
            bp_diastolic: parseInt(document.getElementById("input-diastolic").value, 10),
            hemoglobin_reported: hemoglobin,
            symptoms_en: document.getElementById("input-symptoms").value || null,
            symptoms_kn: null,
            prev_complications: [],
        };

        const res = await fetch(`${API_BASE}/triage`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        if (!res.ok) {
            const detail = (await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`;
            throw new Error(`Triage request failed: ${JSON.stringify(detail)}`);
        }
        const data = await res.json();
        updateUI(data, visionResult);
    } catch (err) {
        showError(err.message);
    } finally {
        loaderBtn.classList.remove("loading");
    }
}

// ============================================================
// UI rendering (displays REAL backend responses only)
// ============================================================
function updateUI(data, visionResult) {
    document.getElementById("result-idle").style.display = "none";
    document.getElementById("result-evaluated").style.display = "block";

    const banner = document.getElementById("triage-card");
    const riskTitle = document.getElementById("triage-risk-title");
    const scoreText = document.getElementById("triage-score-text");
    const icon = document.getElementById("triage-icon");
    const smsBtn = document.getElementById("sms-btn-container");

    banner.className = "triage-banner";
    // Remove any previous ML info block
    const oldMl = banner.querySelector(".ml-model-info");
    if (oldMl) oldMl.remove();
    smsBtn.style.display = "none";

    if (data.risk_category === "RED") {
        banner.classList.add("banner-red");
        riskTitle.textContent = "RED - CRITICAL (ತುರ್ತು)";
        icon.textContent = "🚨";
        smsBtn.style.display = "block";
    } else if (data.risk_category === "YELLOW") {
        banner.classList.add("banner-yellow");
        riskTitle.textContent = "YELLOW - MODERATE (ಹೆಚ್ಚಿನ ನಿಗಾ)";
        icon.textContent = "⚠️";
    } else {
        banner.classList.add("banner-green");
        riskTitle.textContent = "GREEN - NORMAL (ಸಾಮಾನ್ಯ)";
        icon.textContent = "✅";
    }
    scoreText.textContent = `Risk score index: ${data.triage_score.toFixed(2)}`;

    // ML model probabilities (real values from the trained model)
    const mlInfo = data.explanation && data.explanation.ml_model;
    if (mlInfo) {
        const mlDiv = document.createElement("div");
        mlDiv.className = "ml-model-info";
        mlDiv.style.cssText = "margin-top:10px;padding:10px 14px;background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.2);border-radius:10px;font-size:0.82rem;color:#94a3b8;";
        const probs = mlInfo.probabilities || {};
        const probBars = Object.entries(probs).map(([label, prob]) => {
            const pct = (prob * 100).toFixed(1);
            const color = label.includes("high") ? "#f43f5e" : label.includes("mid") ? "#f59e0b" : "#10b981";
            return `<div style='margin:3px 0;'><span style='display:inline-block;width:70px;'>${label}:</span><div style='display:inline-block;width:${Math.min(pct, 100)}%;max-width:150px;height:8px;background:${color};border-radius:4px;vertical-align:middle;'></div> <span style='color:${color};font-weight:600;'>${pct}%</span></div>`;
        }).join("");
        const assumed = mlInfo.assumed_vitals
            ? `<div style='font-size:0.72rem;color:#64748b;margin-top:4px;'>Assumed normal (not measured): ${Object.keys(mlInfo.assumed_vitals).join(", ")}</div>`
            : "";
        mlDiv.innerHTML = `
            <div style='font-weight:600;color:#60a5fa;margin-bottom:6px;'>ML Model: ${mlInfo.model_type} (${mlInfo.accuracy} test accuracy)</div>
            <div style='font-size:0.75rem;color:#64748b;margin-bottom:4px;'>Dataset: ${mlInfo.dataset}</div>
            ${probBars}
            ${assumed}
        `;
        banner.appendChild(mlDiv);
    }

    // Flags
    const flagsList = document.getElementById("triage-flags");
    flagsList.innerHTML = "";
    if (!data.flags || data.flags.length === 0) {
        const li = document.createElement("li");
        li.textContent = "No safety flags triggered";
        li.className = "yellow-flag";
        li.style.backgroundColor = "rgba(16, 185, 129, 0.1)";
        li.style.color = "#34d399";
        li.style.borderColor = "rgba(16, 185, 129, 0.2)";
        flagsList.appendChild(li);
    } else {
        data.flags.forEach((f) => {
            const li = document.createElement("li");
            li.textContent = f;
            if (data.risk_category === "YELLOW") li.className = "yellow-flag";
            flagsList.appendChild(li);
        });
    }

    // Explanations (from the real XAI module / LLM)
    document.getElementById("explain-en").textContent =
        data.explanation.llm_reasoning_en || data.explanation.explanation_en || "";
    document.getElementById("explain-kn").textContent =
        data.explanation.llm_reasoning_kn || data.explanation.explanation_kn || "";

    // XAI tokens (real attribution from the backend)
    const tokenContainer = document.getElementById("xai-tokens");
    tokenContainer.innerHTML = "";
    const impTokens = (data.explanation && data.explanation.important_tokens) || [];
    impTokens.forEach((t) => {
        const span = document.createElement("span");
        const text = typeof t === "string" ? t : t.text || JSON.stringify(t);
        span.textContent = text;
        span.className = `xai-token ${data.risk_category === "RED" ? "pos-red" : data.risk_category === "YELLOW" ? "pos-yellow" : "neutral"}`;
        tokenContainer.appendChild(span);
    });

    // RAG guidelines (real retrieval results)
    const ragList = document.getElementById("rag-context-list");
    ragList.innerHTML = "";
    (data.rag_context || []).forEach((text) => {
        const div = document.createElement("div");
        div.className = "rag-item";
        const meta = document.createElement("div");
        meta.className = "rag-meta";
        meta.innerHTML = "<span>Guideline Source</span><span>MoHFW Corpus</span>";
        const p = document.createElement("p");
        p.className = "rag-text";
        p.textContent = text;
        div.appendChild(meta);
        div.appendChild(p);
        ragList.appendChild(div);
    });

    // Vision result (real analysis of the uploaded image)
    const visionCard = document.getElementById("gradcam-card");
    if (visionResult) {
        visionCard.style.display = "block";
        const hb = visionResult.hemoglobin_estimated;
        document.getElementById("gradcam-hb").textContent =
            hb != null ? `${hb} g/dL (estimated)` : "n/a";

        const gRisk = document.getElementById("gradcam-risk");
        gRisk.className = "status-pill";
        gRisk.textContent = visionResult.label;
        if (visionResult.risk_category === "RED") gRisk.classList.add("status-red");
        else if (visionResult.risk_category === "YELLOW") gRisk.classList.add("status-yellow");
        else gRisk.classList.add("status-green");

        // Show the ACTUAL uploaded image (no stock photos, no fake heatmap)
        const img = document.getElementById("gradcam-image");
        if (uploadedImageFile) {
            img.src = URL.createObjectURL(uploadedImageFile);
        }
        const desc = visionCard.querySelector(".gradcam-desc");
        if (desc) {
            desc.textContent = `Method: ${visionResult.model}. ${visionResult.disclaimer || ""}`;
        }
    } else {
        visionCard.style.display = "none";
    }
}

// ============================================================
// Referral SMS — opens the device's real SMS app via sms: URI
// ============================================================
function sendReferralSMS() {
    const sys = document.getElementById("input-systolic").value;
    const dia = document.getElementById("input-diastolic").value;
    const week = document.getElementById("input-week").value;
    const hb = document.getElementById("input-hb").value;
    const body = encodeURIComponent(
        `AAROGYA-DHRUVA RED REFERRAL: Pregnant patient, week ${week}. ` +
        `BP ${sys}/${dia} mmHg${hb ? `, Hb ${hb} g/dL` : ""}. ` +
        "Immediate FRU referral needed. Please arrange transport."
    );
    // Opens the device SMS composer; the ASHA worker selects the recipient.
    window.location.href = `sms:?body=${body}`;
}
