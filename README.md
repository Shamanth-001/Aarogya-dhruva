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
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

### 2. Run the Unit Test Suite
Execute the pytest suite to verify all APIs, RAG, and XAI functions:
```bash
.venv\Scripts\pytest -v
```

### 3. Launch the Backend API
Start the FastAPI server locally:
```bash
.venv\Scripts\python -m uvicorn api.app:app --reload --port 8000
```
Open `http://localhost:8000/docs` in your browser to inspect endpoints.

### 4. Open the Web Dashboard
Open the index file inside your browser to view the interactive triage console:
`aarogya-dhruva/demo/index.html`
You can run it fully in-browser offline or toggle the connection to your running FastAPI local server!