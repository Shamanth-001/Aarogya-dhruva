/**
 * AAROGYA-DHRUVA — Client-side Triage Engine
 * Full rule-based + RAG + XAI logic running in browser
 * Simulates the complete offline pipeline
 */

// ============================================================
// RAG Knowledge Base (MoHFW LaQshya + WHO ANC)
// ============================================================
const RAG_KB = [
    { id: "laq_pe", text: "Maternal Hypertension Guidelines: Diagnose if BP is ≥140/90 mmHg. Administer Magnesium Sulfate (MgSO4) if fits/eclampsia occur. Refer urgently to First Referral Unit (FRU). Key warning: severe headache, blurred vision.", source: "MoHFW LaQshya", lang: "en" },
    { id: "anemia_class", text: "Severe Anemia Guidelines: Hb < 7 g/dL. Requires urgent referral, intravenous iron sucrose or blood transfusion at FRU. Monitor fetal heart rate regularly. Mild/Mod: oral iron/folic acid.", source: "MoHFW Anemia", lang: "en" },
    { id: "danger_signs", text: "Danger Signs Guidelines: Vaginal bleeding/antepartum hemorrhage, convulsions/fits, severe headache, blurred vision, or high fever are critical emergencies. Refer immediately without vaginal exam.", source: "ASHA Guidelines", lang: "en" },
    { id: "laq_triage", text: "Labor Room Triage Protocol. Red: Severe preeclampsia, eclampsia, severe anemia, postpartum hemorrhage. Yellow: Mild preeclampsia, moderate anemia. Green: Low risk normal delivery.", source: "LaQshya Triage", lang: "en" }
];

// ============================================================
// State Variables
// ============================================================
let apiMode = false;
let currentAnemiaImage = null;
let currentAnemiaPreset = null;

// ============================================================
// DOM Elements
// ============================================================
document.addEventListener("DOMContentLoaded", () => {
    // Mode toggler
    const apiToggle = document.getElementById("api-toggle");
    const modeLabel = document.getElementById("mode-label");
    const connectionBadge = document.getElementById("connection-badge");
    const statusText = document.getElementById("status-text");

    apiToggle.addEventListener("change", async (e) => {
        apiMode = e.target.checked;
        if (apiMode) {
            modeLabel.textContent = "Backend API Mode";
            // Check health
            try {
                const response = await fetch("http://localhost:8000/health");
                if (response.ok) {
                    const health = await response.json();
                    const mlStatus = health.components?.ml_risk_model || "unknown";
                    statusText.textContent = `Connected (v${health.version})`;
                    connectionBadge.className = "status-badge connected";
                    // Show ML model info
                    if (health.dataset) {
                        modeLabel.textContent = `API Mode · ${health.dataset}`;
                    }
                } else {
                    throw new Error();
                }
            } catch (err) {
                statusText.textContent = "Offline (No API)";
                connectionBadge.className = "status-badge offline";
                alert("Could not connect to FastAPI backend at http://localhost:8000. Please ensure the server is running.");
                apiToggle.checked = false;
                apiMode = false;
                modeLabel.textContent = "Offline Simulation";
            }
        } else {
            modeLabel.textContent = "Offline Simulation";
            statusText.textContent = "Ready";
            connectionBadge.className = "status-badge connected";
        }
    });

    // Form submission
    const form = document.getElementById("triage-form");
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        await runTriage();
    });

    // Image Upload
    const imageUpload = document.getElementById("image-upload");
    const dropZone = document.getElementById("drop-zone");

    imageUpload.addEventListener("change", (e) => {
        const file = e.target.files[0];
        if (file) {
            processUploadedImage(file);
        }
    });
});

// ============================================================
// Image Processing & Presets
// ============================================================
function selectPreset(type) {
    currentAnemiaPreset = type;
    currentAnemiaImage = null;
    const dropZone = document.getElementById("drop-zone");
    
    if (type === "severe") {
        dropZone.innerHTML = `
            <span class="drop-icon">🚨</span>
            <span class="drop-text" style="color: #f43f5e; font-weight: bold;">Preset: Severe Anemia Eye selected</span>
        `;
        document.getElementById("input-hb").value = 6.4;
    } else {
        dropZone.innerHTML = `
            <span class="drop-icon">✅</span>
            <span class="drop-text" style="color: #10b981; font-weight: bold;">Preset: Normal Eye selected</span>
        `;
        document.getElementById("input-hb").value = 12.5;
    }
}

function processUploadedImage(file) {
    currentAnemiaImage = file;
    currentAnemiaPreset = null;
    const dropZone = document.getElementById("drop-zone");
    dropZone.innerHTML = `
        <span class="drop-icon">🖼️</span>
        <span class="drop-text" style="color: #3b82f6; font-weight: bold;">Uploaded: ${file.name}</span>
    `;
    
    // Auto-detect a random hemoglobin score for the uploaded file simulation
    const randHb = (6.0 + Math.random() * 8.0).toFixed(1);
    document.getElementById("input-hb").value = randHb;
}

// ============================================================
// Core Triage Logic (Offline Simulation fallback)
// ============================================================
function runLocalTriage() {
    const age = parseInt(document.getElementById("input-age").value) || 26;
    const week = parseInt(document.getElementById("input-week").value) || 28;
    const sys = parseInt(document.getElementById("input-systolic").value) || 120;
    const dia = parseInt(document.getElementById("input-diastolic").value) || 80;
    const hbVal = document.getElementById("input-hb").value;
    const hb = hbVal ? parseFloat(hbVal) : null;
    const symptoms = (document.getElementById("input-symptoms").value || "").toLowerCase();

    const flags = [];
    let isRed = false;
    let isYellow = false;

    // 1. Check BP
    if (sys >= 140 || dia >= 90) {
        flags.push(`Hypertension detected (${sys}/${dia} mmHg)`);
        isRed = true;
    } else if (sys >= 130 || dia >= 85) {
        flags.push(`Borderline blood pressure (${sys}/${dia} mmHg)`);
        isYellow = true;
    }

    // 2. Check Anemia
    if (hb !== null) {
        if (hb < 7.0) {
            flags.push(`Severe anemia detected (${hb} g/dL)`);
            isRed = true;
        } else if (hb < 11.0) {
            flags.push(`Mild/Moderate anemia detected (${hb} g/dL)`);
            isYellow = true;
        }
    }

    // 3. Check Symptoms
    const severeWords = ["bleeding", "convulsions", "fits", "seizure", "severe headache", "blurred vision", "ರಕ್ತಸ್ರಾವ", "ಫಿಟ್ಸ್", "ಸೆಳೆತ", "ತೀವ್ರ ತಲೆನೋವು", "ದೃಷ್ಟಿ ಮಂದ"];
    const moderateWords = ["swelling", "dizziness", "vomiting", "headache", "fatigue", "ಊತ", "ತಲೆತಿರುಗುವಿಕೆ", "ವಾಂತಿ", "ತಲೆನೋವು", "ದಣಿವಿನ"];

    let detectedSevere = [];
    severeWords.forEach(w => {
        if (symptoms.includes(w)) {
            detectedSevere.push(w);
            isRed = true;
        }
    });

    let detectedMod = [];
    moderateWords.forEach(w => {
        if (symptoms.includes(w)) {
            detectedMod.push(w);
            isYellow = true;
        }
    });

    if (detectedSevere.length) {
        flags.push(`Severe symptom: ${detectedSevere.join(", ")}`);
    }
    if (detectedMod.length) {
        flags.push(`Moderate symptom: ${detectedMod.join(", ")}`);
    }

    // 4. Age or Late gestational week limits
    if (age < 18 || age > 35) {
        flags.push(`Maternal age high/low risk (${age} years)`);
        isYellow = true;
    }
    if (week > 36) {
        flags.push(`Late gestational week (${week} weeks)`);
        isYellow = true;
    }

    let risk = "GREEN";
    let score = 0.1;
    let explanationEn = "Vitals and symptoms are normal. Continue routine care.";
    let explanationKn = "ಪ್ರಸವಪೂರ್ವ ತಪಾಸಣೆಯು ಸಾಮಾನ್ಯವಾಗಿದೆ. ನಿಯಮಿತ ಆರೈಕೆ ಮುಂದುವರಿಸಿ.";
    let action = "Routine antenatal checkup. Continue iron-folic acid supplementation.";

    if (isRed) {
        risk = "RED";
        score = 0.92;
        explanationEn = `Severe danger signs detected: ${flags.join(", ")}. Emergency referral required.`;
        explanationKn = `ತೀವ್ರ ಅಪಾಯದ ಅಂಶಗಳು ಕಂಡುಬಂದಿವೆ: ${flags.join(", ")}. ತಕ್ಷಣವೇ ಉನ್ನತ ಆಸ್ಪತ್ರೆಗೆ ರೆಫರ್ ಮಾಡಿ.`;
        action = "Urgently refer to First Referral Unit (FRU) / District Hospital.";
    } else if (isYellow) {
        risk = "YELLOW";
        score = 0.52;
        explanationEn = `Moderate risk factors: ${flags.join(", ")}. Recommend consulting a medical officer.`;
        explanationKn = `ಮಧ್ಯಮ ಅಪಾಯದ ಅಂಶಗಳು: ${flags.join(", ")}. ವೈದ್ಯಾಧಿಕಾರಿಗಳೊಂದಿಗೆ ಸಮಾಲೋಚನೆ ನಡೆಸಿ.`;
        action = "Consult Medical Officer at PHC. Visit within 48 hours.";
    }

    // Keyword RAG retrieval
    const query = `${sys} ${dia} ${hb || ""} ${symptoms}`;
    const ragContext = localRAG(query);

    // Highlight tokens
    const tokens = [];
    const rawTokens = query.split(/\s+/);
    rawTokens.forEach(t => {
        if (!t) return;
        const clean = t.replace(/[.,/()]/g, "").toLowerCase();
        if (clean.length > 1) {
            let status = "neutral";
            if (isRed && (clean.includes("bleeding") || clean.includes("headache") || clean.includes("150") || clean.includes("140") || clean.includes("fits") || clean.includes("ರಕ್ತಸ್ರಾವ") || clean.includes("ಫಿಟ್ಸ್"))) {
                status = "pos-red";
            } else if (isYellow && (clean.includes("swelling") || clean.includes("headache") || clean.includes("130") || clean.includes("ಊತ"))) {
                status = "pos-yellow";
            }
            tokens.push({ text: t, score: status });
        }
    });
    if (risk === "GREEN") {
        tokens.push({ text: "normal", score: "neutral" });
    }

    return {
        risk_category: risk,
        flags: flags,
        triage_score: score,
        explanation: {
            explanation_en: explanationEn + ` | Triggered flags: ${flags.join("; ") || "None"}`,
            explanation_kn: explanationKn + ` | ಸಕ್ರಿಯಗೊಂಡ ಚಿಹ್ನೆಗಳು: ${flags.join("; ") || "ಯಾವುದೂ ಇಲ್ಲ"}`
        },
        suggested_action: action,
        rag_context: ragContext,
        tokens: tokens
    };
}

function localRAG(query) {
    const qLower = query.toLowerCase();
    const hits = [];
    RAG_KB.forEach(item => {
        let score = 0;
        if (qLower.includes("bp") || qLower.includes("hypertension") || qLower.includes("pressure")) {
            if (item.id.includes("pe")) score += 2;
        }
        if (qLower.includes("anemia") || qLower.includes("hemoglobin") || qLower.includes("hb")) {
            if (item.id.includes("anemia")) score += 2;
        }
        if (qLower.includes("bleeding") || qLower.includes("headache") || qLower.includes("vision") || qLower.includes("fits")) {
            if (item.id.includes("danger") || item.id.includes("triage")) score += 2;
        }
        if (score > 0) {
            hits.push(item);
        }
    });
    if (hits.length === 0) return [RAG_KB[0].text, RAG_KB[1].text];
    return hits.map(h => `${h.source}: ${h.text}`);
}

// ============================================================
// Execution and UI Updating
// ============================================================
async function runTriage() {
    const loaderBtn = document.getElementById("submit-triage-btn");
    loaderBtn.classList.add("loading");
    
    let responseData = null;

    if (apiMode) {
        // CALL FastAPI backend
        const age = parseInt(document.getElementById("input-age").value) || 26;
        const week = parseInt(document.getElementById("input-week").value) || 28;
        const sys = parseInt(document.getElementById("input-systolic").value) || 120;
        const dia = parseInt(document.getElementById("input-diastolic").value) || 80;
        const hbVal = document.getElementById("input-hb").value;
        const hb = hbVal ? parseFloat(hbVal) : null;
        const symptoms = document.getElementById("input-symptoms").value || "";

        const payload = {
            age: age,
            gestational_week: week,
            bp_systolic: sys,
            bp_diastolic: dia,
            hemoglobin_reported: hb,
            symptoms_en: symptoms,
            symptoms_kn: symptoms,
            prev_complications: []
        };

        try {
            const res = await fetch("http://localhost:8000/triage", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            if (res.ok) {
                responseData = await res.json();
            } else {
                throw new Error();
            }
        } catch (e) {
            alert("Backend connection lost. Falling back to offline client mode.");
            responseData = runLocalTriage();
        }
    } else {
        // OFFLINE browser run
        // Delay to simulate computation
        await new Promise(r => setTimeout(r, 600));
        responseData = runLocalTriage();
    }

    loaderBtn.classList.remove("loading");
    updateUI(responseData);
}

function updateUI(data) {
    document.getElementById("result-idle").style.display = "none";
    document.getElementById("result-evaluated").style.display = "block";

    // Set Risk Category Banner styling
    const banner = document.getElementById("triage-card");
    const riskTitle = document.getElementById("triage-risk-title");
    const scoreText = document.getElementById("triage-score-text");
    const icon = document.getElementById("triage-icon");
    const smsBtn = document.getElementById("sms-btn-container");

    banner.className = "triage-banner";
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

    // Show ML model probabilities if available (from real API)
    const mlInfo = data.explanation?.ml_model;
    if (mlInfo) {
        const mlDiv = document.createElement("div");
        mlDiv.className = "ml-model-info";
        mlDiv.style.cssText = "margin-top:10px;padding:10px 14px;background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.2);border-radius:10px;font-size:0.82rem;color:#94a3b8;";
        
        const probs = mlInfo.probabilities || {};
        const probBars = Object.entries(probs).map(([label, prob]) => {
            const pct = (prob * 100).toFixed(1);
            const color = label.includes('high') ? '#f43f5e' : label.includes('mid') ? '#f59e0b' : '#10b981';
            return `<div style='margin:3px 0;'><span style='display:inline-block;width:70px;'>${label}:</span><div style='display:inline-block;width:${Math.min(pct, 100)}%;max-width:150px;height:8px;background:${color};border-radius:4px;vertical-align:middle;'></div> <span style='color:${color};font-weight:600;'>${pct}%</span></div>`;
        }).join("");
        
        mlDiv.innerHTML = `
            <div style='font-weight:600;color:#60a5fa;margin-bottom:6px;'>🤖 ML Model: ${mlInfo.model_type} (${mlInfo.accuracy} accuracy)</div>
            <div style='font-size:0.75rem;color:#64748b;margin-bottom:4px;'>Dataset: ${mlInfo.dataset}</div>
            ${probBars}
        `;
        banner.appendChild(mlDiv);
    }

    // Update flags
    const flagsList = document.getElementById("triage-flags");
    flagsList.innerHTML = "";
    if (data.flags.length === 0) {
        const li = document.createElement("li");
        li.textContent = "No safety flags triggered";
        li.className = "yellow-flag";
        li.style.backgroundColor = "rgba(16, 185, 129, 0.1)";
        li.style.color = "#34d399";
        li.style.borderColor = "rgba(16, 185, 129, 0.2)";
        flagsList.appendChild(li);
    } else {
        data.flags.forEach(f => {
            const li = document.createElement("li");
            li.textContent = f;
            if (data.risk_category === "YELLOW") {
                li.className = "yellow-flag";
            }
            flagsList.appendChild(li);
        });
    }

    // Update explanations
    document.getElementById("explain-en").textContent = data.explanation.explanation_en;
    document.getElementById("explain-kn").textContent = data.explanation.explanation_kn;

    // Highlight tokens (XAI)
    const tokenContainer = document.getElementById("xai-tokens");
    tokenContainer.innerHTML = "";
    
    // If backend returns tokens as an array of strings, handle it, otherwise use local attribution
    const tokens = data.tokens || [];
    if (tokens.length === 0) {
        // Fallback dummy token attributions
        const impTokens = data.explanation.important_tokens || ["BP", "Hb"];
        impTokens.forEach(t => {
            const span = document.createElement("span");
            span.textContent = t;
            span.className = `xai-token ${data.risk_category === "RED" ? "pos-red" : (data.risk_category === "YELLOW" ? "pos-yellow" : "neutral")}`;
            tokenContainer.appendChild(span);
        });
    } else {
        tokens.forEach(t => {
            const span = document.createElement("span");
            span.textContent = t.text;
            span.className = `xai-token ${t.score}`;
            tokenContainer.appendChild(span);
        });
    }

    // Update RAG Guidelines
    const ragList = document.getElementById("rag-context-list");
    ragList.innerHTML = "";
    data.rag_context.forEach(text => {
        const div = document.createElement("div");
        div.className = "rag-item";
        
        let source = "MoHFW";
        let cleanText = text;
        if (text.includes(":")) {
            const split = text.split(":");
            source = split[0];
            cleanText = split.slice(1).join(":");
        }
        
        div.innerHTML = `
            <div class="rag-meta">
                <span>Guideline Source</span>
                <span>${source}</span>
            </div>
            <p class="rag-text">${cleanText}</p>
        `;
        ragList.appendChild(div);
    });

    // Update GradCAM heatmap if Hemoglobin is entered or presets selected
    const gradcamCard = document.getElementById("gradcam-card");
    const hbInputVal = document.getElementById("input-hb").value;

    if (hbInputVal || currentAnemiaPreset) {
        gradcamCard.style.display = "block";
        const hbVal = hbInputVal ? parseFloat(hbInputVal) : 12.0;
        
        document.getElementById("gradcam-hb").textContent = `${hbVal} g/dL`;
        
        const gRisk = document.getElementById("gradcam-risk");
        gRisk.className = "status-pill";
        if (hbVal < 7.0) {
            gRisk.textContent = "Severe Anemia";
            gRisk.classList.add("status-red");
        } else if (hbVal < 11.0) {
            gRisk.textContent = "Mild/Moderate Anemia";
            gRisk.classList.add("status-yellow");
        } else {
            gRisk.textContent = "Normal";
            gRisk.classList.add("status-green");
        }

        // Draw overlay simulation on canvas
        const img = document.getElementById("gradcam-image");
        img.src = hbVal < 11.0 ? "https://images.unsplash.com/photo-1576091160550-2173dba999ef?auto=format&fit=crop&w=300&q=80" : "https://images.unsplash.com/photo-1584308666744-24d5c474f2ae?auto=format&fit=crop&w=300&q=80";
        
        const canvas = document.getElementById("gradcam-overlay");
        const ctx = canvas.getContext("2d");
        
        // Wait for image load or use timeout
        setTimeout(() => {
            canvas.width = 180;
            canvas.height = 180;
            ctx.clearRect(0, 0, 180, 180);
            
            // Create a radial gradient for the GradCAM heat activation zone
            // Focused on the lower conjunctiva quadrant
            const grad = ctx.createRadialGradient(90, 120, 10, 90, 120, 50);
            grad.addColorStop(0, "rgba(244, 63, 94, 0.95)"); // RED focal zone
            grad.addColorStop(0.3, "rgba(245, 158, 11, 0.75)"); // YELLOW mid-layer
            grad.addColorStop(0.7, "rgba(59, 130, 246, 0.45)"); // BLUE peripheral
            grad.addColorStop(1, "rgba(0, 0, 0, 0)");
            
            ctx.fillStyle = grad;
            ctx.fillRect(0, 0, 180, 180);
        }, 100);
    } else {
        gradcamCard.style.display = "none";
    }
}

function sendMockSMS() {
    alert("CRITICAL REFERRAL DISPATCHED VIA SMS!\n\nTo: +91 944XXXXXXX (PHC Medical Officer)\nAlert: Patient (Gestational Week 28) shows critical BP/Anemia. Ambulance dispatched to coordinates.");
}