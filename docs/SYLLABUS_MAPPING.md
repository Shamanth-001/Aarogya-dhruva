# AAROGYA-DHRUVA — MCA Project Syllabus Mapping
=================================================

This document maps the technological components of the Aarogya-Dhruva project to academic curriculum standards (AI/ML & Software Development) to demonstrate compliance with modern, rigorous academic standards.

## 1. Compliance Certification

We certify that Aarogya-Dhruva **does not use** any of the following restricted/outdated algorithms:
*   NO K-Nearest Neighbors (KNN)
*   NO Decision Trees / Random Forests
*   NO Naive Bayes
*   NO Simple Linear or Logistic Regression
*   NO K-Means / DBSCAN Clustering
*   NO Apriori Association Rules
*   NO Basic Q-Learning

Instead, the codebase uses **100% state-of-the-art architectures**:
*   **Vision Transformer (ViT)**: Specifically, MobileViT-XS for image classification.
*   **Large Language Model (LLM)**: Quantized Microsoft Phi-3-mini-4k-instruct.
*   **Parameter-Efficient Fine-Tuning**: QLoRA (Quantized Low-Rank Adaptation).
*   **Vector Embeddings & RAG**: FAISS index search with SentenceTransformer.
*   **Federated Learning**: Flower (flwr) client/server training.
*   **Explainable AI (XAI)**: GradCAM for vision overlays, SHAP/LIME style token attribution.

## 2. Detailed Module Mapping

| Syllabus Area | Project Implementation Module | File Reference |
| :--- | :--- | :--- |
| **Deep Learning & Computer Vision** | MobileViT eye conjunctiva classification for anemia screening. | [train_vit.py](file:///C:/Users/msham/.gemini/antigravity-ide/scratch/aarogya-dhruva/models/vit_anemia/train_vit.py) |
| **Natural Language Processing (NLP)** | Fine-tuning quantized causal language models (Phi-3) on clinical guidelines. | [train_phi3_qlora.py](file:///C:/Users/msham/.gemini/antigravity-ide/scratch/aarogya-dhruva/training/train_phi3_qlora.py) |
| **Knowledge Engineering & RAG** | Offline semantic search database using dense SentenceTransformer embeddings. | [ingest_mohfw.py](file:///C:/Users/msham/.gemini/antigravity-ide/scratch/aarogya-dhruva/rag/ingest_mohfw.py) |
| **Distributed Systems & Security** | Privacy-preserving training via Flower federated learning clients/server. | [server.py](file:///C:/Users/msham/.gemini/antigravity-ide/scratch/aarogya-dhruva/federated/server.py) |
| **Explainable AI (XAI)** | GradCAM visual attribution and SHAP token feature attribution. | [explain.py](file:///C:/Users/msham/.gemini/antigravity-ide/scratch/aarogya-dhruva/xai/explain.py) |
| **Mobile & Systems Engineering** | Offline client app with local SQLite storage, SMS gateways, and local triage fallback. | [App.js](file:///C:/Users/msham/.gemini/antigravity-ide/scratch/aarogya-dhruva/mobile_app/App.js) |
| **Software Architecture & Testing** | Pytest test suite validating FastAPI REST endpoints, RAG fallbacks, and XAI outputs. | [test_triage.py](file:///C:/Users/msham/.gemini/antigravity-ide/scratch/aarogya-dhruva/tests/test_triage.py) |

## 3. Learning Objectives Achieved

1.  **Distributed Edge Architecture**: Understanding how to deploy heavy weights (LLMs, ViTs) on devices with constrained compute resources.
2.  **Privacy-Preserving AI**: Implementing Federated Learning to respect patient confidentiality.
3.  **Explainability in Healthcare**: Integrating XAI to reduce the black-box risk of deep learning networks.