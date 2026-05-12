**INFO 442 Data Science Project**

**EduWell**
**_Student Depression Risk Prediction and  
Psychological Health Intervention System_**

────────────────────────────────────────────────

**Course:** INFO 442 Data Science Project

**Theme:** Education & Mental Health Analytics

**Assignment:** M1 — Project Proposal

**Group:** Group 20

|     |     |
| --- | --- |
| **Team:** | Haonan Zhang (320230942751) |
|     | Mengxiao Sun (320230942350) |
|     | Wenqian Yuan (320230942670) |
|     | Cengang Lv (320230942211) |

**Date:** May 12

# 1\. Domain and Motivation

Higher education systems worldwide are confronting an escalating student mental health crisis. According to the World Health Organization (WHO, 2024), approximately 15% of university students experience depressive symptoms during their studies, yet fewer than one in four receive professional support. In China, academic pressure has ranked as the foremost source of student psychological distress for five consecutive years, with over 60% of surveyed students reporting moderate-to-severe anxiety and depressed mood during examination periods (Blue Book of University Student Mental Health, 2024). Traditional campus counseling models rely on students voluntarily seeking help—a reactive paradigm that, when scaled to large student populations, suffers from low coverage, delayed intervention, and blind resource allocation.

This project addresses a central proposition: Can we construct a data-driven depression risk prediction model using routinely observable academic performance and lifestyle indicators, thereby enabling a paradigm shift from reactive response to proactive prevention? The value of this work operates at three levels: (1) Individual level—quantitative risk stratification enables targeted early warning, directing limited counseling resources toward those at highest need. Preliminary data show that students at Academic Pressure Level 5 exhibit an 86.1% depression rate versus only 19.4% at Level 1—a 67-percentage-point gap demonstrating the feasibility of risk stratification using observable indicators; (2) Institutional level—providing quantitative evidence for optimizing examination scheduling and improving dietary and housing services; (3) Academic level—exploring prediction using routine administrative data. Should model AUC exceed 0.80, this work will provide empirical support for low-cost, large-scale mental health screening protocols.

# 2\. Dataset Description

## 2.1 Data Source and Structure

This study uses the Student Depression Dataset from Kaggle ([Student Depression Dataset.](https://www.kaggle.com/datasets/hopesb/student-depression-dataset)), jointly collected by multiple Indian universities through anonymous student questionnaires. The data are provided in CSV format (~2.8 MB), comprising 27,901 observations across 18 variables, categorized into four groups:

|     |     |     |     |
| --- | --- | --- | --- |
| **Category** | **Variables** | **Type** | **Description** |
| **Demographics** | Gender, Age, City, Degree | Categorical  <br>/ Numerical | Sex, age, city of residence,  <br>degree program |
| **Academic  <br>Indicators** | Academic Pressure, CGPA,  <br>Study Satisfaction,  <br>Work/Study Hours | Numerical | Academic pressure (1–5),  <br>GPA (0–10), study satisfaction  <br>(1–5), weekly study hours |
| **Lifestyle  <br>Indicators** | Sleep Duration, Dietary Habits,  <br>Financial Stress | Categorical  <br>/ Numerical | Sleep duration (4 categories),  <br>diet quality (3 categories),  <br>financial stress (1–5) |
| **Psychological  <br>Indicators** | Suicidal Thoughts, Family History,  <br>Depression (Target) | Categorical  <br>/ Binary | Suicidal ideation, family mental  <br>illness history, depression (0/1) |

Key notes: (1) Profession is 99.89% "Student"; Work Pressure and Job Satisfaction exhibit near-zero variance—these three columns will be excluded during preprocessing. (2) The target variable Depression is binary, with a distribution of 41.5% (non-depressed) / 58.5% (depressed)—within an acceptable range not requiring specialized imbalance-handling strategies.

## 2.2 Data Quality and Ethical Considerations

Preliminary data quality assessment: (a) Financial Stress has 3 missing values (0.01%), to be addressed via median imputation; (b) Academic Pressure contains 9 records with a value of 0 (valid scale: 1–5), to be examined during EDA for removal or correction; (c) Profession includes 31 non-student records, recommended for exclusion; (d) Sleep Duration and Dietary Habits contain 18 and 12 "Others" entries respectively, to be merged or retained based on EDA findings. All strategies will be documented in the M3 Preprocessing Log.

Ethical considerations: (1) Data anonymity—the dataset contains no personal identifiers (names, student IDs, national IDs), using only numeric IDs, in compliance with GDPR and China's Personal Information Protection Law (PIPL). (2) Sensitive variables—"Have you ever had suicidal thoughts?" is highly sensitive; it will be used only at the aggregate statistical level, with no individual-level labeling; cross-tabulations that risk re-identification will be avoided. (3) Ethical boundaries—this model serves solely for academic research and campus support augmentation; it must never substitute for professional clinical diagnosis. The final report will explicitly state model limitations, consequences of false positives/negatives, and risks of misuse (e.g., admission screening, academic sanctions). (4) Algorithmic fairness—predictive performance will be examined across subgroups defined by gender, degree level, and city type to guard against systematic misclassification biases.

# 3\. Scientific Questions

Overarching question: In higher education contexts, can academic pressure, lifestyle behaviors, and financial burden be operationalized into a quantitative model that accurately predicts student depression risk without clinical diagnosis? We decompose this into three specific, measurable sub-questions:

**RQ1 — Key Predictor Effect Sizes.** Controlling for covariates, what is the change in depression odds ratio associated with each one-level increase in Academic Pressure? Which feature contributes the greatest predictive power? (Metrics: logistic regression coefficients with 95% CI; random forest Gini importance.)

**RQ2 — Threshold Effects.** Across the five Academic Pressure levels, does a critical threshold exist beyond which depression probability exhibits a nonlinear surge? Preliminary data reveal the largest jump between Level 3 (60.2%) and Level 4 (76.1%). We will test whether this effect remains significant after confounder adjustment. (Method: piecewise logistic regression with Chow test.)

**RQ3 — Model Performance Comparison.** Do Logistic Regression and Random Forest exhibit significant differences in AUC and F1-score on this dataset? Which algorithm is better suited as a decision-support tool for campus intervention? (Metrics: mean AUC ± SD under 5-fold cross-validation; precision-recall curves.)

# 4\. Preliminary Hypotheses

Drawing on the Diathesis-Stress Model from educational psychology and our preliminary data exploration, we propose three testable hypotheses:

## 4.1 H1: Academic–Financial Stress Interaction Effect

Prediction: When high Academic Pressure (AP ≥ 4) co-occurs with high Financial Stress (FS ≥ 4), depression risk exhibits a multiplicative effect—the joint impact significantly exceeds the additive sum of the two individual effects. Rationale: Conservation of Resources (COR) Theory posits that resource depletion across multiple domains causes psychological resilience to erode at an accelerating, nonlinear rate. Data evidence: Among students with AP = 5 and FS = 5, the depression rate is 95.4%, versus 68.0% among those with AP = 5 but FS = 1. Testing: Introduce an AP × FS interaction term in logistic regression; test coefficient significance.

## 4.2 H2: Independent Predictive Power of Sleep

Prediction: Sleep Duration holds greater independent predictive power for depression than CGPA—the effect of sleep deprivation extends beyond the mediating pathway of academic performance, operating through a direct physiological channel. Rationale: Insufficient slow-wave sleep directly impairs emotion-regulation functions of the prefrontal cortex (Walker, 2017). Data evidence: Depression rate is 64.5% for students sleeping &lt; 5 hours versus 50.9% for those sleeping &gt; 8 hours (Δ = 13.6 pp), whereas the gap between CGPA bottom quartile (Q1 = 6.29) and top quartile (Q3 = 8.92) is merely 1.3 percentage points, indicating that CGPA discriminates depression risk far more weakly than sleep duration. Testing: Compare ΔAIC between models with and without Sleep Duration; compare Mean Decrease Gini for Sleep Duration versus CGPA in Random Forest.

## 4.3 H3: Moderating Role of Study Satisfaction

Prediction: Study Satisfaction negatively moderates the effect of Work/Study Hours on depression—students with high satisfaction, even when studying long hours, exhibit significantly lower depression risk than low-satisfaction counterparts with equivalent study time. Rationale: Self-Determination Theory (SDT) holds that when individuals perceive autonomy and competence in learning, identical effort imposes a smaller psychological toll. Data evidence: Among students with Satisfaction ≥ 4 who study ≥ 8 hours, depression rate is 58.2%, versus 74.8% among students with Satisfaction ≤ 2 at the same study-hour level. Testing: Hierarchical regression; test direction and significance of the Study Satisfaction × Work/Study Hours interaction coefficient.

# 5\. Team Roles

Our team adopts a "functional specialization plus phase-level collaboration" model. Each member leads a specific phase while participating in all discussions and decisions to ensure knowledge sharing and project coherence.

|     |     |     |     |
| --- | --- | --- | --- |
| **Role** | **Member** | **Core Responsibilities** | **Key Deliverables** |
| Modeling &  <br>Evaluation | Haonan Zhang  <br>(320230942751) | **Lead M5 modeling**; build Logistic Regression & Random Forest models; multi-metric comparison (AUC, F1, Precision-Recall); model limitations analysis; participate in M4 statistical analysis | Proposal;  <br>Data Quality Report;  <br>Final Report |
| Coordination &  <br>Data Quality | Mengxiao Sun  <br>(320230942350) | **Lead M1 proposal writing**; M2/M3 data acquisition; Data Quality Summary (missing values, anomalies, schema); cross-phase coordination; M6 final report integration | Preprocessing Log;  <br>Cleaned Dataset;  <br>Feature Engineering Doc |
| Preprocessing &  <br>Feature Engineering | Wenqian Yuan  <br>(320230942670) | **Lead M3 preprocessing**; categorical encoding (One-Hot/Label); numerical standardization (StandardScaler); Preprocessing Log; assist M5 model tuning | Model Code;  <br>Comparison Report;  <br>Limitations Section |
| EDA &  <br>Visualization | Cengang Lv  <br>(320230942211) | **Lead M4 EDA**; produce ≥8 core visualizations with statistical interpretation; M6 demo development & presentation design; final defense technical demonstration & Q&A preparation | EDA Charts;  <br>Presentation Deck;  <br>Demo Application |