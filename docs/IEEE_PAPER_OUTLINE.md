# IEEE Academic Paper Outline — Aarogya-Dhruva
================================================

This document outlines the draft structure for a publication-ready academic paper detailing Aarogya-Dhruva.

**Proposed Title**: *Aarogya-Dhruva: An Offline-First Edge Triage and Anemia Screening Framework for Rural Maternal Care Using Quantized Large Language Models and Vision Transformers*

---

## Abstract
- **Context**: Rural maternal mortality rates remain high due to delays in recognizing high-risk factors like hypertension and anemia.
- **Problem**: Existing AI triage tools rely on internet connectivity, rendering them useless at rural Sub-Centers and during home visits.
- **Proposed Solution**: We present Aarogya-Dhruva, a system integrating a quantized Phi-3 LLM, a MobileViT vision classifier, offline RAG retrieval, and Flower federated learning.
- **Results**: Operates fully offline on Android tablets with <20ms vision latency, <1.5s LLM latency, and 100% deterministic safety overrides matching MoHFW clinical guidelines.

## I. Introduction
- Global maternal health statistics (focusing on India / SDG Goal 3).
- Role of ASHA workers (Accredited Social Health Activists) and the need for decision support.
- Technical challenges of deploying deep learning in connectivity-deficient rural settings.

## II. Related Work
- Clinical triage systems in developing countries.
- Lightweight CNN vs. Vision Transformer (ViT) designs for mobile health (mHealth).
- RAG applications in clinical settings.
- Privacy-preserving Federated Learning in clinical contexts.

## III. System Architecture
- Overview of the system components.
- **Vitals Triage Module**: Hybrid rule-based override + QLoRA fine-tuned Phi-3-mini model.
- **Anemia Vision Module**: INT8 Quantized MobileViT-XS processing eye conjunctiva and palm images.
- **Offline RAG Vector Database**: Semantic indexing of MoHFW National Health Mission guidelines.
- **Explainability Suite**: GradCAM attention heatmap generation and SHAP token attributions.

## IV. Privacy-Preserving Collaborative Training
- Federated Learning configuration via Flower.
- Local training schedules, network topologies, and gradient aggregation methods.
- Security and data privacy analysis.

## V. Experimental Results & Discussion
- **Anemia Detection Accuracy**: Benchmarking MobileViT against traditional architectures (ResNet, MobileNet).
- **Inference Latency on Constrained Compute**: Benchmarking quantized model speed on mobile and edge devices.
- **Qualitative Evaluation**: ASHA workers validation on translation accuracy (Kannada/English).

## VI. Conclusion & Future Work
- Summary of findings.
- Expanding language support (Urdu, Telugu, etc.).
- Clinical field trials in Karnataka Sub-Centers.