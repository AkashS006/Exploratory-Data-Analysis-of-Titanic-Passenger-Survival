# ============================================================
#  Titanic EDA - 6 Phase Methodology
#  Dataset: https://www.kaggle.com/c/titanic
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Plot style ───────────────────────────────────────────────
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# ============================================================
#  PHASE 1 — Data Loading & Structural Audit
# ============================================================
print("=" * 55)
print("PHASE 1 — DATA LOADING & STRUCTURAL AUDIT")
print("=" * 55)

df = pd.read_csv("train.csv")   # download from Kaggle

print(f"Shape          : {df.shape}")
print(f"Rows           : {df.shape[0]}")
print(f"Columns        : {df.shape[1]}")
print(f"\nColumn names   : {list(df.columns)}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nFirst 5 rows:\n{df.head()}")

survivors     = df['Survived'].sum()
non_survivors = len(df) - survivors
print(f"\nSurvivors     : {survivors}  ({survivors/len(df)*100:.1f}%)")
print(f"Non-survivors : {non_survivors}  ({non_survivors/len(df)*100:.1f}%)")


# ============================================================
#  PHASE 2 — Data Quality Assessment
# ============================================================
print("\n" + "=" * 55)
print("PHASE 2 — DATA QUALITY ASSESSMENT")
print("=" * 55)

# Missing values
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
print("\nMissing Values:")
print(pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
        [missing > 0])

# Duplicates
print(f"\nDuplicate rows : {df.duplicated().sum()}")

# Basic outlier check on Fare
print(f"\nFare  — Min: {df['Fare'].min():.2f}  "
      f"Max: {df['Fare'].max():.2f}  "
      f"Mean: {df['Fare'].mean():.2f}  "
      f"Std: {df['Fare'].std():.2f}")

print(f"Age   — Min: {df['Age'].min()}  "
      f"Max: {df['Age'].max()}  "
      f"Mean: {df['Age'].mean():.2f}")


# ============================================================
#  PHASE 3 — Data Preprocessing
# ============================================================
print("\n" + "=" * 55)
print("PHASE 3 — DATA PREPROCESSING")
print("=" * 55)

# 1. Stratified median imputation for Age (Pclass x Sex)
print("\nAge imputation — stratified medians (Pclass x Sex):")
for pclass in [1, 2, 3]:
    for sex in ['male', 'female']:
        median_age = df[(df['Pclass'] == pclass) &
                        (df['Sex'] == sex)]['Age'].median()
        mask = (df['Pclass'] == pclass) & (df['Sex'] == sex) & df['Age'].isnull()
        df.loc[mask, 'Age'] = median_age
        print(f"  Pclass={pclass}, Sex={sex:6s} → median age = {median_age}")

# 2. Fill 2 missing Embarked with mode of 1st-class females
embarked_mode = df[(df['Pclass'] == 1) & (df['Sex'] == 'female')]['Embarked'].mode()[0]
df['Embarked'].fillna(embarked_mode, inplace=True)
print(f"\nEmbarked filled with: '{embarked_mode}'")

# 3. Drop Cabin (77% missing)
df.drop(columns=['Cabin'], inplace=True)
print("Cabin column dropped.")

# 4. Encode Sex as numeric (for correlation)
df['Sex_num'] = df['Sex'].map({'female': 1, 'male': 0})

# 5. Engineer FamilySize
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# 6. Log-transform Fare
df['Fare_log'] = np.log1p(df['Fare'])

print(f"\nMissing values after preprocessing: {df.isnull().sum().sum()}")
print("Engineered features: Sex_num, FamilySize, Fare_log")


# ============================================================
#  PHASE 4 — Univariate Analysis
# ============================================================
print("\n" + "=" * 55)
print("PHASE 4 — UNIVARIATE ANALYSIS")
print("=" * 55)

print("\nDescriptive Statistics:")
print(df[['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']].describe().round(2))

# ── Plot 1: Survival count ───────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Phase 4 — Univariate Analysis", fontsize=14, fontweight='bold')

sns.countplot(x='Survived', data=df, palette=['#d9534f', '#5cb85c'], ax=axes[0, 0])
axes[0, 0].set_title("Survival Count")
axes[0, 0].set_xticklabels(['Did Not Survive', 'Survived'])

sns.countplot(x='Pclass', data=df, palette='Blues', ax=axes[0, 1])
axes[0, 1].set_title("Passenger Class Distribution")

sns.countplot(x='Sex', data=df, palette='Set2', ax=axes[0, 2])
axes[0, 2].set_title("Gender Distribution")

sns.histplot(df['Age'], bins=30, kde=True, color='steelblue', ax=axes[1, 0])
axes[1, 0].set_title("Age Distribution")

sns.histplot(df['Fare'], bins=40, kde=True, color='darkorange', ax=axes[1, 1])
axes[1, 1].set_title("Fare Distribution (skewed)")

sns.countplot(x='Embarked', data=df, palette='Set1', ax=axes[1, 2])
axes[1, 2].set_title("Embarkation Port")

plt.tight_layout()
plt.savefig("phase4_univariate.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: phase4_univariate.png")


# ============================================================
#  PHASE 5 — Bivariate & Multivariate Analysis
# ============================================================
print("\n" + "=" * 55)
print("PHASE 5 — BIVARIATE & MULTIVARIATE ANALYSIS")
print("=" * 55)

# ── 5.1 Survival by Sex ──────────────────────────────────────
print("\nSurvival Rate by Sex:")
print(df.groupby('Sex')['Survived'].agg(['mean', 'sum', 'count'])
        .rename(columns={'mean': 'Rate', 'sum': 'Survivors', 'count': 'Total'})
        .round(3))

# ── 5.2 Survival by Pclass ───────────────────────────────────
print("\nSurvival Rate by Pclass:")
print(df.groupby('Pclass')['Survived'].agg(['mean', 'sum', 'count'])
        .rename(columns={'mean': 'Rate', 'sum': 'Survivors', 'count': 'Total'})
        .round(3))

# ── 5.3 Sex x Pclass interaction ────────────────────────────
print("\nSurvival Rate — Sex x Pclass:")
pivot = df.pivot_table(values='Survived', index='Sex',
                        columns='Pclass', aggfunc='mean')
print(pivot.round(3))

# ── 5.4 FamilySize survival ──────────────────────────────────
print("\nSurvival Rate by FamilySize:")
print(df.groupby('FamilySize')['Survived'].agg(['mean', 'count'])
        .rename(columns={'mean': 'Rate', 'count': 'Total'}).round(3))

# ── 5.5 Age groups ───────────────────────────────────────────
df['AgeGroup'] = pd.cut(df['Age'],
                         bins=[0, 16, 60, 100],
                         labels=['Child (<16)', 'Adult (16-59)', 'Senior (60+)'])
print("\nSurvival Rate by Age Group:")
print(df.groupby('AgeGroup')['Survived'].agg(['mean', 'count'])
        .rename(columns={'mean': 'Rate', 'count': 'Total'}).round(3))

# ── Bivariate plots ──────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Phase 5 — Bivariate Analysis", fontsize=14, fontweight='bold')

# Survival by Sex
sex_survival = df.groupby('Sex')['Survived'].mean().reset_index()
sns.barplot(x='Sex', y='Survived', data=sex_survival,
            palette=['#5cb85c', '#d9534f'], ax=axes[0, 0])
axes[0, 0].set_title("Survival Rate by Sex")
axes[0, 0].set_ylabel("Survival Rate")
axes[0, 0].set_ylim(0, 1)

# Survival by Pclass
pclass_survival = df.groupby('Pclass')['Survived'].mean().reset_index()
sns.barplot(x='Pclass', y='Survived', data=pclass_survival,
            palette='Blues_r', ax=axes[0, 1])
axes[0, 1].set_title("Survival Rate by Pclass")
axes[0, 1].set_ylabel("Survival Rate")
axes[0, 1].set_ylim(0, 1)

# Survival by Embarked
emb_survival = df.groupby('Embarked')['Survived'].mean().reset_index()
sns.barplot(x='Embarked', y='Survived', data=emb_survival,
            palette='Set2', ax=axes[0, 2])
axes[0, 2].set_title("Survival Rate by Embarkation")
axes[0, 2].set_ylabel("Survival Rate")
axes[0, 2].set_ylim(0, 1)

# Age distribution by survival
sns.histplot(data=df, x='Age', hue='Survived', bins=25, kde=True,
             palette={0: '#d9534f', 1: '#5cb85c'}, ax=axes[1, 0])
axes[1, 0].set_title("Age Distribution by Survival")

# Sex x Pclass heatmap
sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGn",
            ax=axes[1, 1], linewidths=0.5, vmin=0, vmax=1)
axes[1, 1].set_title("Survival Rate: Sex × Pclass")

# FamilySize survival
fam_survival = df.groupby('FamilySize')['Survived'].mean().reset_index()
sns.barplot(x='FamilySize', y='Survived', data=fam_survival,
            palette='viridis', ax=axes[1, 2])
axes[1, 2].set_title("Survival Rate by Family Size")
axes[1, 2].set_ylabel("Survival Rate")
axes[1, 2].set_ylim(0, 1)

plt.tight_layout()
plt.savefig("phase5_bivariate.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: phase5_bivariate.png")


# ============================================================
#  PHASE 6 — Correlation Analysis & Insight Synthesis
# ============================================================
print("\n" + "=" * 55)
print("PHASE 6 — CORRELATION ANALYSIS & INSIGHT SYNTHESIS")
print("=" * 55)

corr_cols = ['Survived', 'Pclass', 'Sex_num', 'Age',
             'SibSp', 'Parch', 'Fare_log', 'FamilySize']
corr_matrix = df[corr_cols].corr().round(3)

print("\nCorrelation Matrix:")
print(corr_matrix)

print("\nTop correlations with Survived:")
survived_corr = corr_matrix['Survived'].drop('Survived').sort_values(key=abs, ascending=False)
print(survived_corr)

# ── Correlation heatmap ──────────────────────────────────────
plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, linewidths=0.5,
            square=True, vmin=-1, vmax=1)
plt.title("Phase 6 — Correlation Heatmap", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("phase6_correlation.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: phase6_correlation.png")


# ============================================================
#  SUMMARY OF KEY FINDINGS
# ============================================================
print("\n" + "=" * 55)
print("KEY FINDINGS SUMMARY")
print("=" * 55)

female_rate = df[df['Sex'] == 'female']['Survived'].mean()
male_rate   = df[df['Sex'] == 'male']['Survived'].mean()
p1_rate = df[df['Pclass'] == 1]['Survived'].mean()
p3_rate = df[df['Pclass'] == 3]['Survived'].mean()
child_rate  = df[df['AgeGroup'] == 'Child (<16)']['Survived'].mean()
small_fam   = df[df['FamilySize'].between(2, 4)]['Survived'].mean()
solo        = df[df['FamilySize'] == 1]['Survived'].mean()

print(f"\n1. Gender Gap    : Female {female_rate:.1%} vs Male {male_rate:.1%}  "
      f"(diff = {(female_rate - male_rate):.1%})")
print(f"2. Class Gap     : 1st {p1_rate:.1%} vs 3rd {p3_rate:.1%}  "
      f"(diff = {(p1_rate - p3_rate):.1%})")
print(f"3. Child Premium : Children {child_rate:.1%} survival rate")
print(f"4. Family Optimum: Small family (2-4) {small_fam:.1%} vs Solo {solo:.1%}")
print(f"5. Fare-Survival Corr : {corr_matrix.loc['Survived','Fare_log']:.3f}")

print("\nAll phases complete. Plots saved to current directory.")
