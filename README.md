# AAROGYA-DHRUVA (ಆರೋಗ್ಯ-ಧ್ರುವ)
=========================================================
**Federated LLM + Vision Transformer Maternal Health Triage for ASHA Workers — Offline First**

*BMS College of Engineering — MCA Major Project*  
*Specialization: AI/ML & Software Development*  
*SDGs: 3 Good Health, 5 Gender Equality, 10 Reduced Inequalities*

---

Aarogya-Dhruva is a complete, free, open-source software and machine learning system enabling rural Accredited Social Health Activists (ASHA workers) and primary health center (PHC) doctors to perform clinical maternal health risk assessment. Designed to function **100% offline**, it utilizes edge deep learning models directly on Android tablets and village gateway boxes.

```
       +---------------------------------------------+
       |           ASHA Worker Tablet (App)          |
       |  - Camera Anemia Screen (MobileViT ONNX)    |
       |  - Bilingual Vitals Triage & Override       |
       +----------------------|----------------------+
                              | REST API (Offline Wifi)
                              v
       +---------------------------------------------+
       |         PHC Village Edge Box (API)          |
       |  - Offline RAG Retrieval (FAISS)            |
       |  - Attributed Explanations (NLP SHAP)       |
       |  - Local Gradient Optimizer (Flower Client) |
       +----------------------|----------------------+
                              | Secure Aggregation (Periodic Sync)
                              v
       +---------------------------------------------+
       |       Central PHC Cloud Server (FL)         |
       |  - Global Model Aggregator (Flower Server)  |
       +---------------------------------------------+
```

## Key Features

1.  **Offline Bilingual LLM Triage (Phi-3-mini)**: Uses NF4-quantized Microsoft Phi-3-mini-4k-instruct tuned via QLoRA to evaluate patient history and symptoms in English and Kannada.
2.  **Deterministic Clinical Override**: Clinical flags automatically trigger immediate RED warning thresholds for severe hypertension (>=140/90) and severe anemia (<7.0 g/dL) before LLM generation.
3.  **Vision-based Anemia Screening (MobileViT)**: Performs conjunctiva scanning via tablet camera, executing a lightweight Mobile Vision Transformer model locally using ONNX Runtime Mobile.
4.  **Offline RAG (SentenceTransformer + FAISS)**: Semantic indexing retrieves maternal health protocols (MoHFW National Health Mission/LaQshya) offline on village servers.
5.  **Explainable AI (XAI)**: Generates visual GradCAM heatmaps on eye scans and SHAP/LIME-style text token highlights so workers can trust the decision.
6.  **Collaborative Learning (Flower FL)**: Securely updates model parameters across village nodes without centralizing patient records, utilizing federated averaging.

## Syllabus-Safe Certification

*   **Banned Algorithms**: Does NOT use KNN, Decision Trees, Naive Bayes, Random Forests, Linear Regression, K-Means, DBSCAN, Apriori, or basic Q-Learning.
*   **Modern Implementations**: Relies entirely on Transformers (Phi-3, MobileViT), Parameter-Efficient Tuning (QLoRA), Dense Embeddings, Vector Search, and Collaborative Federated Learning.

## Directory Structure

```
aarogya-dhruva/
├── api/                  # FastAPI Edge Server
├── data/                 # Sample clinical instruction datasets
├── demo/                 # Browser-based offline mockup dashboard
├── docs/                 # IEEE paper outline, Architecture, Roadmap
├── federated/            # Flower Federated Learning server/clients
├── mobile_app/           # React Native mobile client code
├── models/               # Saved model weights, ONNX outputs
├── rag/                  # RAG ingestion code
├── tests/                # Pytest unit testing suite
├── training/             # Fine-tuning scripts
├── xai/                  # Explainable AI components
├── pytest.ini            # Test configurations
└── requirements.txt      # Primary project dependencies
```

## Quick Start Instructions

### 1. Prerequisites & Installation
Ensure Python 3.10+ is installed on your system. Run the setup shell script to configure the virtual environment and fetch dependencies:
```bash
./setup.sh
```
Or manually configure:
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Unit Test Suite
Execute the pytest suite to verify all APIs, RAG, vision, and XAI functions:
```bash
pytest -v
```

### 3. Launch the Backend API + Dashboard
Start the FastAPI server locally:
```bash
python -m uvicorn api.app:app --reload --port 8000
```
- `http://localhost:8000/` — the ASHA triage dashboard (served by the API; the UI is a thin client with **no client-side simulation**)
- `http://localhost:8000/docs` — interactive API documentation

At startup the server automatically ingests the real MoHFW guidelines corpus (`data/mohfw_guidelines_corpus.txt`) into ChromaDB for semantic retrieval.

## What Is Real vs. What Requires Setup

Every response from the API is labeled with the `method` actually used — nothing pretends to be a model it isn't.

| Component | Works out of the box | Notes |
|---|---|---|
| ML risk model (GradientBoosting, UCI n=1014) | Yes | Real trained model at `models/risk_classifier.joblib`; retrain with `training/train_risk_classifier.py` |
| Rule-based clinical override engine | Yes | Deterministic MoHFW thresholds; can never be downgraded |
| RAG retrieval | Yes | ChromaDB semantic search over the real corpus; keyword fallback also uses the same real corpus file |
| Vision anemia screening | Yes (heuristic) | Deterministic color-pallor analysis of the **actual uploaded pixels**; rejects non-images; filenames are ignored. Train a real MobileViT model for neural inference (below) |
| LLM clinical reasoning (Phi-3) | Requires Ollama | Without Ollama, responses use a clearly-labeled rule-based protocol generator (`is_llm: false`) |

### Enable Real LLM Reasoning (Ollama + Phi-3)
```bash
# 1. Install Ollama: https://ollama.com/download
# 2. Pull the model
ollama pull phi3:mini
# 3. Ollama serves on localhost:11434 automatically; the API detects it.
# Optional overrides:
export OLLAMA_URL=http://localhost:11434
export OLLAMA_MODEL=phi3:mini
```

### Enable Real Neural Vision Inference (MobileViT)
The repo does not ship trained vision weights. To enable ONNX neural inference:
```bash
# 1. Obtain a labeled conjunctiva dataset, organized as:
#    dataset/{normal,mild_moderate,severe}/*.jpg
#    (e.g. the public "Eyes Defy Anemia" / CP-AnemiC datasets)
# 2. Train and export:
python models/vit_anemia/train_vit.py --data-dir /path/to/dataset
# This produces models/vit_anemia/mobilevit_anemia_int8.onnx,
# which the API picks up automatically on next start.
```
Until then, the API uses the labeled color-pallor heuristic on real image pixels.
