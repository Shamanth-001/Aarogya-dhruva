# Dataset Sources & Citations — Aarogya-Dhruva

## 1. Maternal Health Risk Dataset (UCI)

- **Title**: Maternal Health Risk
- **Source**: UCI Machine Learning Repository
- **URL**: https://archive.ics.uci.edu/dataset/863/maternal+health+risk
- **Kaggle Mirror**: https://www.kaggle.com/datasets/csafrit2/maternal-health-risk-data-set
- **Donated by**: Marzia Ahmed, Mohammod Kashem, 2023
- **Records**: 1,014 patient records
- **Collection Method**: IoT-based risk monitoring system in hospitals and community health centers in rural Bangladesh
- **Features**:
  | Feature     | Description              | Unit     |
  |-------------|--------------------------|----------|
  | Age         | Age of the patient       | Years    |
  | SystolicBP  | Systolic blood pressure  | mmHg     |
  | DiastolicBP | Diastolic blood pressure | mmHg     |
  | BS          | Blood glucose level      | mmol/L   |
  | BodyTemp    | Body temperature         | °F       |
  | HeartRate   | Resting heart rate       | bpm      |
  | RiskLevel   | Target label             | low/mid/high risk |
- **License**: CC BY 4.0
- **Citation**:
  ```
  Ahmed, M., Kashem, M.A., Rahman, M. and Khatun, S. (2020).
  Review and Analysis of Risk Factor of Maternal Health in Remote Area
  Using the Internet of Things (IoT).
  InCIAIS (pp. 357-365).
  ```

## 2. Anemia Eye Conjunctiva Dataset (Kaggle)

- **Title**: Detecting Anaemia with Deep Learning / Conjunctiva Eye Images
- **Primary URL**: https://www.kaggle.com/datasets/saurav2107/detecting-anaemia-with-deep-learning
- **Alternative**: https://www.kaggle.com/datasets/shahzaibwaseem/conjunctiva-eye-images-dataset
- **Images**: ~220+ labeled palpebral conjunctiva photographs
- **Classes**: anemic, non_anemic (binary classification)
- **Clinical Basis**: WHO and MoHFW guidelines identify conjunctival pallor as a clinical indicator of anemia
- **License**: Check dataset page for specific license

## 3. MoHFW Maternal Health Guidelines (Government of India)

- **Source**: Ministry of Health and Family Welfare, Government of India
- **Key Documents Referenced**:
  - ASHA Module 7: Skills that Save Lives (nhm.gov.in)
  - LaQshya — Labour Room Quality Improvement Initiative guidelines
  - National Guidelines for Calcium Supplementation in Pregnancy (2014)
  - Pradhan Mantri Surakshit Matritva Abhiyan (PMSMA) protocols
  - WHO ANC Recommendations (2016), adapted for Indian context
  - Guidelines for Pregnancy Care and Management of Common Obstetric Complications by Skilled Health Personnel (MoHFW, 2021)
- **Official Portal**: https://nhm.gov.in
- **Usage**: Text excerpts used as RAG knowledge base for ASHA worker clinical decision support
- **License**: Government of India Open Data License

## Ethical Note

All datasets used in this project are publicly available, de-identified, and used strictly for academic research purposes. No real patient data is collected or stored by this system.
