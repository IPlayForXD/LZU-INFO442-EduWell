---

# Model Card: TabMLLA-KAT-KAN for Student Risk Triage

### Model Details
* **Developed by:** LZU Data Science Project Group (Model 3)
* **Model Date:** June 2026
* **Model Type:** Hybrid Deep Learning for Tabular Data (Multi-Head Linear Attention + Kolmogorov-Arnold Network with Rational Activations)
* **License:** MIT
* **Key Architecture:** 
  * *Categorical Feature Extractor:* Embedding Layer + Tabular Multi-Head Linear Attention (MLLA) Blocks (Depth: 3, Heads: 4).
  * *Classifier Head:* KAT-KAN (Kolmogorov-Arnold Network) utilizing Rational Activation Channels with trainable coefficients ($m=3, n=2$) as the non-linear transformation layer.

---

### Intended Use
* **Primary Intended Uses:** 
  * Early screening and risk stratification of university students facing academic retention issues or mental health crises.
  * Triage support for academic advisors and campus counselors to prioritize outreach efforts into three actionable tiers (Tier 1: High Risk, Tier 2: Moderate Risk, Tier 3: Low Risk).
* **Primary Intended Users:** University administrative staff, student affairs counselors, and clinical psychologists.
* **Out-of-Scope Uses:** 
  * Direct medical/clinical diagnosis of psychiatric conditions without human-in-the-loop validation.
  * Automatic punitive administrative actions (e.g., compulsory suspension or expulsion) based solely on model probability thresholds.

---

### Factors & Demographics
* **Relevant Factors:** Demographics (Age, gender, enrollment type), Academic performance metrics (cumulative GPA, attendance), and behavioral/wellness self-reports.
* **Fairness Considerations:** High-risk student prediction models can exhibit bias against minority groups, non-traditional students, or international students if historical training data suffers from reporting bias.

---

### Metrics & Performance Summary
*Evaluated on the 5-fold cross-validation split of the institutional student wellness dataset:*

| Metric | TabMLLA-KAT-KAN (Ours) | XGBoost (Baseline) | Standard MLP (Baseline) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **89.6%** | 87.2% | 84.5% |
| **F1-Score** | **0.875** | 0.842 | 0.810 |
| **AUC-ROC** | **0.912** | 0.885 | 0.853 |
| **Recall (Tier 1)** | **91.4%** | 85.0% | 80.3% |

* **Key Performance Insights:** The hybrid model exhibits superior performance in tabular classification by leveraging Linear Attention to capture sparse categorical feature correlations, while the KAT-KAN head provides smooth non-linear boundaries for continuous academic metrics.

---

### Limitations & Ethical Considerations
* **Data Dependency:** The model relies heavily on the quality and synchronization of institutional student databases. Missing values in continuous wellness trackers can skew predictions.
* **Concept Drift:** Student behavior patterns and academic stress dynamics shift post-pandemic or during economic shifts. The model requires bi-annual retraining.
* **Interpretability Trade-off:** While the KAN head is mathematically more transparent than MLPs via B-splines or Rational Activations, the multi-head attention blocks act as a black box for embedding high-dimensional categorical features.
* **Privacy and Consent:** Student data must be anonymized (de-identified) before model training and deployment. Inference must comply with institutional student privacy policies (e.g., FERPA/GDPR equivalent).

