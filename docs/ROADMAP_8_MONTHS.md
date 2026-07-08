# Aarogya-Dhruva — 8-Month Project Roadmap
===========================================

This roadmap outlines the milestones from initial scaffolding to pilot deployment in rural Primary Health Centers (PHCs) in Karnataka.

---

## Phase 1: Prototype Scaffolding & Validation (Month 1 - 2)
- **Objective**: Establish codebase scaffolding, API structures, and local rule testing.
- **Milestones**:
    - [x] Complete REST API endpoints in FastAPI.
    - [x] Integrate safety override rules matching MoHFW clinical guidelines.
    - [x] Build mock/stub implementations of MobileViT, Phi-3, and RAG.
    - [x] Create bilingual client-side simulation dashboard.
    - [x] Establish unit testing suites with 100% pass rates.

## Phase 2: Core Model Development & Optimization (Month 3 - 4)
- **Objective**: Train and optimize ML models for constrained edge devices.
- **Milestones**:
    - [ ] Curate eye conjunctiva/palmar anemia datasets and train MobileViT-XS.
    - [ ] Fine-tune Phi-3-mini-4k-instruct on MoHFW corpus using QLoRA.
    - [ ] Convert models to INT8 ONNX format to minimize mobile RAM footprint.
    - [ ] Benchmark latency on standard mobile tablet processors (<1.5s target).

## Phase 3: Offline Integration & App Construction (Month 5)
- **Objective**: Complete offline mobile client app integration.
- **Milestones**:
    - [ ] Integrate ONNX Runtime Mobile into the React Native client app.
    - [ ] Build offline SQLite database for storing local logs.
    - [ ] Integrate hardware camera inputs and automated SMS gateways.
    - [ ] Implement fallback logic when connecting to edge PHC boxes.

## Phase 4: Federated Learning Coordination (Month 6)
- **Objective**: Set up privacy-preserving collaborative learning architecture.
- **Milestones**:
    - [ ] Deploy Flower FL Server on local PHC server hardware.
    - [ ] Connect client edge tablets to FL server.
    - [ ] Test gradient averaging (FedAvg) and verify zero leak of patient records.
    - [ ] Evaluate global model convergence.

## Phase 5: Field Pilot & Academic Evaluation (Month 7 - 8)
- **Objective**: Deploy system in pilot Sub-Centers and compile research findings.
- **Milestones**:
    - [ ] Train ASHA workers in Kolar/Ramnagar districts on App usage.
    - [ ] Monitor triage accuracy against clinical gold standards (laboratory CBC).
    - [ ] Draft and submit the IEEE conference paper draft.
    - [ ] Prepare final project thesis documentation.