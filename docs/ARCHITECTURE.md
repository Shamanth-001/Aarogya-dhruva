# AAROGYA-DHRUVA — System Architecture & Design
=================================================

This document details the software and machine learning architecture of the Aarogya-Dhruva system. Designed specifically for offline-first clinical triage in rural maternal health contexts.

## 1. System Topology Overview

The system operates across three tiers to ensure complete functionality in regions without active internet connectivity, utilizing periodic federated learning syncs when connectivity is established.

```mermaid
graph TD
    subgraph ASHA Tablet (Offline Tier)
        RN[React Native App] <--> SQLite[(Local SQLite DB)]
        RN -- Vitals & Symptoms --> RBE[Local Rule Engine]
    end
    
    subgraph PHC / Village Edge Gateway (Offline Tier)
        API[FastAPI Server] <--> RAG[Offline RAG VDB]
        API <--> ONNX[MobileViT ONNX Runtime]
        API <--> L_LLM[Phi-3 quant LLM]
    end
    
    subgraph Central Server (Cloud Tier)
        FL_S[Flower FL Server] <--> GL_M[Global Model Vitals]
    end

    RN -- REST API --> API
    API -- Parameter Gradients --> FL_S
```

## 2. Core Machine Learning Modules

Aarogya-Dhruva uses specialized, open-source deep learning models optimized for mobile/edge compute.

### A. LLM Triage (Phi-3-mini-4k-instruct)
- **Quantization**: NF4 (4-bit) quantization via BitsAndBytes to fit the model within 3.5GB of RAM on edge gate boxes.
- **Fine-tuning**: QLoRA adapters targeting attention projections (`qkv_proj`, `o_proj`, etc.) trained on a dataset of MoHFW maternal care guidelines.
- **Clinical Override**: A deterministic rule-based checker intercepts the LLM inputs. If blood pressure exceeds 140/90 mmHg or hemoglobin is under 7.0 g/dL, the category is forced to RED immediately, bypassing LLM classification.

### B. Anemia Detection (MobileViT)
- **Model Architecture**: MobileViT-XS (Mobile Vision Transformer). Combining CNN spatial convolutions with Transformer global self-attention blocks.
- **Quantization**: INT8 quantization using ONNX Runtime mobile to execute with less than 20ms latency on edge tablets.
- **Features**: Processes conjunctiva and palm camera scans to calculate predicted Hemoglobin values (g/dL) and categorize anemia severity.

### C. Offline RAG (Retrieval Augmented Generation)
- **Knowledge Base**: Curated database of MoHFW National Health Mission (NHM) and LaQshya guidelines.
- **Embeddings**: `all-MiniLM-L6-v2` SentenceTransformer producing dense 384-dimensional vectors.
- **Vector DB**: local FAISS-flat index or lightweight ChromaDB running in-memory on the edge box.
- **Keyword Fallback**: If SentenceTransformers fail or resources are low, a fast keyword-based similarity index retrieves the guidelines.

### D. Explainable AI (XAI)
- **Vision Attribution**: LayerGradCAM outputs attention heatmaps over the eye conjunctiva images to highlight paleness zones.
- **NLP Attribution**: Simulates SHAP/LIME token attribution. Calculates how input tokens (vitals, symptoms) shift the probability distributions of the triage outputs.

## 3. Privacy and Data Governance

- **Zero Data Leakage**: No patient record, name, image, or raw vitals leaves the local edge network.
- **Federated Training**: The Flower (`flwr`) framework runs client workers locally. Clients train on local databases and upload only parameter adjustments (gradients) to the central server using Secure Aggregation (SecAgg).