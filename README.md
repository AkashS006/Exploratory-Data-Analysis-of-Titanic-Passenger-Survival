# Exploratory Data Analysis of Titanic Passenger Survival

> **DSC523 — Data Science Capstone Project**  
> Department of AI, ML & Data Science | Indian Institute of Information Technology Kottayam  
> Academic Year 2025–2026

---

## Team Members

| Name | Roll Number | Primary Role |
|---|---|---|
| Selvakumaran R | 2026EMAI10053 | Project Lead, Data Loading & Quality Assessment |
| Akash S | 2026EMAI10065 | Data Preprocessing & Feature Engineering |
| Divya B Venugopal | 2026EMAI10028 | Visualization & Bivariate Analysis |
| Shery Raju | 2026EMAI10056 | Correlation Analysis & Report Writing |

---

## Project Overview

This project presents a comprehensive **6-phase Exploratory Data Analysis (EDA)** of the Titanic passenger dataset (n = 891), investigating the demographic and socioeconomic factors that determined survival in the April 1912 disaster.

**Dataset:** [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)

---

## Key Findings

| # | Finding | Result |
|---|---|---|
| 1 | Gender gap | Female survival **74.2%** vs Male **18.9%** (55.3 pp gap) |
| 2 | Class gap | 1st class **62.9%** vs 3rd class **24.2%** (38.7 pp gap) |
| 3 | Compound effect | 1st-class female **96.8%** vs 3rd-class male **13.5%** |
| 4 | Child premium | Children under 16 survived at **60.2%** |
| 5 | Family size optimum | Small families (2–4) survived at **57.3%** vs solo **30.4%** |
| 6 | Fare correlation | Log-fare Pearson r = **0.26** with survival |

---

## EDA Output Charts

### Phase 4 — Univariate Analysis: Survival Count
![Survival Count](phase4_univariate.png)

### Phase 5 — Bivariate Analysis: Gender & Class
![Gender and Class](phase5_bivariate.png)

### Phase 6 — Correlation Heatmap
![Correlation Heatmap](phase6_correlation.png)

---

## Repository Structure
├── titanic_eda.py               # Main EDA script — all 6 phases
├── train.csv                    # Kaggle Titanic training dataset
├── phase4_univariate.png        # Phase 4 output charts
├── phase5_bivariate.png         # Phase 5 output charts
├── phase6_correlation.png       # Phase 6 correlation heatmap
├── DSC523_Titanic_EDA_Paper.pdf # IEEE-format research paper
├── Titanic_EDA_Project_Report.docx  # Project submission document
└── README.md                    # This file

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/AkashS006/Exploratory-Data-Analysis-of-Titanic-Passenger-Survival.git
cd Exploratory-Data-Analysis-of-Titanic-Passenger-Survival

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn

# 3. Run the EDA script
python titanic_eda.py
```

The script will generate and save all output charts automatically.

---

## Methodology — 6-Phase EDA Framework

| Phase | Description |
|---|---|
| Phase 1 | Data Loading & Structural Audit |
| Phase 2 | Data Quality Assessment (missing values, outliers) |
| Phase 3 | Data Preprocessing (imputation, encoding, feature engineering) |
| Phase 4 | Univariate Analysis (distributions, summary statistics) |
| Phase 5 | Bivariate & Multivariate Analysis (cross-tabulations, interaction effects) |
| Phase 6 | Correlation Analysis & Insight Synthesis |

---

*Indian Institute of Information Technology Kottayam — 2025–2026*

