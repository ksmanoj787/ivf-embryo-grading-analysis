# ============================================================
# DATA PREPROCESSING USING PYTHON
# Clinical Outcome Validation of Embryo Grading Using Data Analytics
# ============================================================

# -------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# -------------------------------
# 2. LOAD THE DATASET
# -------------------------------
file_path = r'C:\Users\Admin\Downloads\Dataset (3)\Clinical outcome validation Dataset.csv'
df = pd.read_csv(file_path)

# -------------------------------
# 3. INITIAL DATA INSPECTION
# -------------------------------
print("Initial Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nFirst 5 Records:")
print(df.head())

print("\nLast 5 Records:")
print(df.tail())

# -------------------------------
# 4. CHECK MISSING VALUES
# -------------------------------
print("\nMissing Values Count:")
print(df.isnull().sum())

print("\nMissing Values Percentage:")
print((df.isnull().sum() / len(df)) * 100)

# -------------------------------
# 5. HANDLE MISSING VALUES
# -------------------------------
# Numerical columns → Mean
# Categorical columns → Mode
for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col].fillna(df[col].mean(), inplace=True)
    else:
        df[col].fillna(df[col].mode()[0], inplace=True)

print("\nMissing Values After Handling:")
print(df.isnull().sum())

# -------------------------------
# 6. REMOVE DUPLICATE RECORDS
# -------------------------------
print("\nDuplicate Rows Count:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nShape After Removing Duplicates:")
print(df.shape)

# -------------------------------
# 7. HANDLE INCORRECT / INVALID ENTRIES
# -------------------------------

# Patient age should be realistic
if 'PatientAge' in df.columns:
    df = df[(df['PatientAge'] >= 18) & (df['PatientAge'] <= 50)]

# Fragmentation percentage should be between 0 and 100
if 'Fragmentation' in df.columns:
    df = df[(df['Fragmentation'] >= 0) & (df['Fragmentation'] <= 100)]

# Blastocyst expansion should be positive
if 'BlastocystExpansion' in df.columns:
    df = df[df['BlastocystExpansion'] >= 0]

print("\nShape After Business Rule Cleaning:")
print(df.shape)

# -------------------------------
# 8. FORMAT CATEGORICAL COLUMNS
# -------------------------------
cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    df[col] = df[col].str.strip()
    df[col] = df[col].str.upper()

# -------------------------------
# 9. FORMAT DATE COLUMNS
# -------------------------------
if 'AssessmentDate' in df.columns:
    df['AssessmentDate'] = pd.to_datetime(
        df['AssessmentDate'],
        errors='coerce'
    )

# Extract date components
df['Assessment_Year'] = df['AssessmentDate'].dt.year
df['Assessment_Month'] = df['AssessmentDate'].dt.month
df['Assessment_Day'] = df['AssessmentDate'].dt.day

# -------------------------------
# 10. FORMAT NUMERIC COLUMNS
# -------------------------------
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# -------------------------------
# 11. BASIC STATISTICS (EDA)
# -------------------------------
print("\nBasic Statistical Summary:")
print(df.describe())

print("\nMedian Values:")
print(df.median(numeric_only=True))

print("\nStandard Deviation:")
print(df.std(numeric_only=True))

# -------------------------------
# 12. VALUE COUNTS FOR CATEGORICAL DATA
# -------------------------------
if 'MorphologyGrade' in df.columns:
    print("\nMorphology Grade Distribution:")
    print(df['MorphologyGrade'].value_counts())

if 'AIGrade' in df.columns:
    print("\nAI Grade Distribution:")
    print(df['AIGrade'].value_counts())

# -------------------------------
# 13. UNIVARIATE VISUALIZATION
# -------------------------------
plt.figure()
sns.histplot(df['PatientAge'], kde=True)
plt.title("Patient Age Distribution")
plt.show()

plt.figure()
sns.boxplot(x=df['Fragmentation'])
plt.title("Fragmentation Distribution")
plt.show()

# -------------------------------
# 14. BIVARIATE ANALYSIS
# -------------------------------
if 'MorphologyGrade' in df.columns and 'ClinicalPregnancy_01' in df.columns:
    plt.figure()
    sns.countplot(
        x='MorphologyGrade',
        hue='ClinicalPregnancy_01',
        data=df
    )
    plt.title("Morphology Grade vs Clinical Outcome")
    plt.show()

# -------------------------------
# 15. CORRELATION ANALYSIS
# -------------------------------
numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(10, 6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# 16. OUTLIER DETECTION & REMOVAL (IQR)
# -------------------------------
for col in numeric_df.columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

print("\nShape After Outlier Removal:")
print(df.shape)

# -------------------------------
# 17. FINAL DATA VALIDATION
# -------------------------------
print("\nFinal Dataset Info:")
df.info()

print("\nFinal Dataset Sample:")
print(df.head())

# -------------------------------
# 18. SAVE CLEANED DATASET
# -------------------------------
df.to_csv(
    "Clinical_Outcome_Cleaned_Dataset.csv",
    index=False
)

print("\nData preprocessing completed successfully!")
