# Data Quality & Cleaned Schema Summary
**Course:** INFO 442 Data Science Project  
**Group:** Group 20 | **Project:** EduWell

## 1. Class Balance (Target Variable)
The target variable (`depression`) exhibits a naturally balanced distribution. **No specialized imbalance-handling techniques** (e.g., SMOTE, undersampling, or class weighting) are required for the modeling phase.
*   **Class 1 (Depressed):** 58.52% (16,304 records)
*   **Class 0 (Non-Depressed):** 41.48% (11,557 records)

## 2. Null Rates and Completeness
| Feature | Null Rate (Raw) | Treatment Method | Null Rate (Cleaned) |
| :--- | :--- | :--- | :--- |
| `financial_stress` | 0.01% (3 rows) | Median Imputation | 0.0% |
| All other 13 features | 0.0% | N/A | 0.0% |

*Conclusion: The final dataset contains 27,861 observations with absolutely 0 missing values across all features.*

## 3. Outlier Treatment Summary
*   **Logical Bounds Verified:** Numerical/ordinal features were verified to sit within their valid psychometric boundaries. Specifically, 9 anomalous records where `academic_pressure` fell outside the 1–5 range (value = 0) were purged.
*   **Sparse Classes Eliminated:** Ambiguous `"Others"` responses in categorical dietary and sleep features were consolidated into modal categories to ensure robust one-hot encoding.

## 4. Final Cleaned Schema (Data Dictionary)
The cleaned, analysis-ready dataset structure is **27,861 rows × 14 columns** (Memory Usage: ~3.0 MB). 

| Column Name | Pandas Dtype | Data Type | Description & Domain |
| :--- | :--- | :--- | :--- |
| `gender` | `object` | Categorical | Sex of the student (Male / Female) |
| `age` | `float64` | Numerical | Age in years |
| `city` | `object` | Categorical | City of residence / university location |
| `academic_pressure` | `float64` | Ordinal | Self-reported academic pressure (1.0 to 5.0) |
| `cgpa` | `float64` | Numerical | Cumulative Grade Point Average (0.0 to 10.0) |
| `study_satisfaction` | `float64` | Ordinal | Self-reported study satisfaction (1.0 to 5.0) |
| `sleep_duration` | `object` | Categorical | Binned daily sleep (e.g., "5-6 hours", "Less than 5 hours") |
| `dietary_habits` | `object` | Categorical | Quality of diet (e.g., "Healthy", "Moderate", "Unhealthy") |
| `degree` | `object` | Categorical | Current degree program (e.g., "B.Pharm", "BSc", "BA") |
| `suicidal_thoughts` | `object` | Binary (Cat) | History of suicidal ideation ("Yes" / "No") |
| `work_study_hours` | `float64` | Numerical | Daily/Weekly hours dedicated to study and work |
| `financial_stress` | `float64` | Ordinal | Self-reported financial stress (1.0 to 5.0) |
| `family_history` | `object` | Binary (Cat) | Family history of mental illness ("Yes" / "No") |
| `depression` | `int64` | Binary (Target)| Depression indicator (1 = Depressed, 0 = Non-Depressed) |

---
**Reproducibility Note:** 
The transition from raw data to this exact schema is 100% reproducible by running the provided `preprocessing.py` script on the original Kaggle CSV.
