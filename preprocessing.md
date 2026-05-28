# Preprocessing Log
**Course:** INFO 442 Data Science Project  
**Group:** Group 20 | **Project:** EduWell

This document logs all data transformations applied to the raw `Student Depression Dataset` to produce the analysis-ready dataset. The transformations directly follow the strategies outlined in our M1 Proposal.

## 1. Population Subsetting (Rows Removed: 31)
*   **Action:** Filtered the dataset to exclusively retain records where `Profession == 'Student'`.
*   **Justification:** The core focus of this project is the mental health crisis within *higher education*. Retaining working professionals would introduce unmeasured confounders (e.g., workplace dynamics) and violate our target demographic definition.

## 2. Feature Selection (Columns Removed: 4)
*   **Action:** Dropped `id`, `Profession`, `Work Pressure`, and `Job Satisfaction`.
*   **Justification:** 
    *   `id` is a unique identifier with no predictive value.
    *   Following Step 1, `Profession` became a zero-variance column (100% "Student"). 
    *   `Work Pressure` and `Job Satisfaction` exhibited near-zero variance among students and are structurally irrelevant to our academic-focused model.

## 3. Missing Value Imputation
*   **Action:** Addressed 3 missing values in `Financial Stress` using median imputation.
*   **Justification:** `Financial Stress` is measured on an ordinal scale (1-5). The missing rate was practically negligible (0.01%). Median imputation safely preserves the central tendency without generating fractional values that violate the discrete nature of the psychometric scale.

## 4. Anomaly & Outlier Correction (Rows Removed: 9)
*   **Action:** Removed 9 records where `Academic Pressure` was recorded as `0`.
*   **Justification:** The valid questionnaire scale for Academic Pressure is 1 to 5. A value of 0 represents a data entry anomaly. Because the anomalous records constituted an extremely small fraction of the total data (~0.03%), row deletion was deemed the safest method to prevent model distortion.

## 5. Categorical Variable Consolidation
*   **Action:** Addressed sparse `"Others"` labels in `Sleep Duration` (18 records) and `Dietary Habits` (12 records) by replacing them with the statistical mode of their respective columns.
*   **Justification:** Retaining these micro-categories would lead to highly sparse feature matrices during one-hot encoding, increasing the risk of overfitting in tree-based models without adding reliable predictive signals.

## 6. Schema Standardization
*   **Action:** Standardized all column names by converting them to lowercase `snake_case` (e.g., `Academic Pressure` -> `academic_pressure`) and shortening verbose survey question headers (e.g., `Have you ever had suicidal thoughts ?` -> `suicidal_thoughts`).
*   **Justification:** This ensures programmatic consistency, prevents syntax errors during the Python/scikit-learn modeling phase, and improves overall code readability.

**Summary:** The raw dataset of 27,901 rows was successfully reduced by exactly 40 rows (31 non-students + 9 anomalies), resulting in a clean cohort of **27,861** records.
