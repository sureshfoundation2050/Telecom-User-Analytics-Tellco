# ============================================================
# Telecom User Analytics Project
# File: data_cleaning.py
# Purpose: Load and prepare the raw telecom dataset
# ============================================================

import pandas as pd
from pathlib import Path


# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Data file paths
RAW_DATA_PATH = PROJECT_DIR / "data" / "raw" / "telecom_data.xlsx"
FIELD_DESCRIPTION_PATH = PROJECT_DIR / "data" / "raw" / "Field Descriptions.xlsx"


# ------------------------------------------------------------
#  Load Telecom Dataset
# ------------------------------------------------------------

def load_telecom_data(file_path=RAW_DATA_PATH):

    df = pd.read_excel(file_path)

    print("Telecom dataset loaded successfully!")
    print("Original Shape:", df.shape)

    return df


# ------------------------------------------------------------
# Load Field Descriptions
# ------------------------------------------------------------

def load_field_descriptions(file_path=FIELD_DESCRIPTION_PATH):

    df_features = pd.read_excel(file_path)

    print("Field descriptions loaded successfully!")
    print("Shape:", df_features.shape)

    return df_features


# ------------------------------------------------------------
# Remove Summary Row
# ------------------------------------------------------------

def remove_summary_row(df):

    df_clean = df.copy()

    # Identify the extra summary row
    summary_mask = (
        df_clean["Start"].isna()
        & df_clean["MSISDN/Number"].isna()
        & df_clean["Total UL (Bytes)"].isna()
        & df_clean["Total DL (Bytes)"].isna()
    )

    removed_rows = summary_mask.sum()

    # Remove only identified summary rows
    df_clean = df_clean.loc[~summary_mask].copy()

    print("Summary rows removed:", removed_rows)
    print("Cleaned Shape:", df_clean.shape)

    return df_clean

# ------------------------------------------------------------
# Check Missing Values
# ------------------------------------------------------------

def check_missing_values(df):

    missing = df.isnull().sum()

    missing = missing[missing > 0].sort_values(
        ascending=False
    )

    print("\nMissing Values:")
    print(missing)

    return missing


# ------------------------------------------------------------
# Missing Value Report
# ------------------------------------------------------------

def missing_value_report(df):

    missing_report = pd.DataFrame({

        "Missing_Count": df.isnull().sum(),

        "Missing_Percentage": (
            df.isnull().mean() * 100
        ).round(2)

    })

    missing_report = missing_report[
        missing_report["Missing_Count"] > 0
    ].sort_values(
        by="Missing_Percentage",
        ascending=False
    )

    print("\nMissing Value Report:")
    print(missing_report)

    return missing_report

# ------------------------------------------------------------
# Classify Missing Value Columns
# ------------------------------------------------------------

def classify_missing_columns(df):

    missing_percentage = df.isnull().mean() * 100

    high_missing = missing_percentage[
        missing_percentage > 50
    ].sort_values(ascending=False)

    medium_missing = missing_percentage[
        (missing_percentage >= 10)
        & (missing_percentage <= 50)
    ].sort_values(ascending=False)

    low_missing = missing_percentage[
        (missing_percentage > 0)
        & (missing_percentage < 10)
    ].sort_values(ascending=False)

    print("\nHIGH MISSING VALUE COLUMNS (>50%):")
    print(high_missing)

    print("\nMEDIUM MISSING VALUE COLUMNS (10-50%):")
    print(medium_missing)

    print("\nLOW MISSING VALUE COLUMNS (<10%):")
    print(low_missing)

    return high_missing, medium_missing, low_missing

# ------------------------------------------------------------
# Identify Numerical and Categorical Columns
# ------------------------------------------------------------

def identify_column_types(df):

    identifier_columns = [
        "MSISDN/Number",
        "IMSI",
        "IMEI"
    ]

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    numerical_features = [
        col for col in numerical_columns
        if col not in identifier_columns
    ]

    categorical_columns = df.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    datetime_columns = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()

    print("\nNumerical Features:", len(numerical_features))
    print(numerical_features)

    print("\nIdentifier Columns:", len(identifier_columns))
    print(identifier_columns)

    print("\nCategorical Columns:", len(categorical_columns))
    print(categorical_columns)

    print("\nDatetime Columns:", len(datetime_columns))
    print(datetime_columns)

    return (
        numerical_features,
        identifier_columns,
        categorical_columns,
        datetime_columns
    )

def treat_missing_values(df):

    df_clean = df.copy()

    # Step 1: Numerical columns

    numerical_columns = df_clean.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Exclude identifier columns

    identifier_columns = [
        "MSISDN/Number",
        "IMSI",
        "IMEI"
    ]

    numerical_features = [
        col for col in numerical_columns
        if col not in identifier_columns
    ]

    # Step 2: Low and medium missing value columns

    missing_percentage = (
        df_clean.isnull().mean() * 100
    )

    for col in numerical_features:

        missing_pct = missing_percentage[col]

        if 0 < missing_pct <= 50:

            median_value = df_clean[col].median()

            df_clean[col] = df_clean[col].fillna(
                median_value
            )

    # Step 3: Categorical columns

    categorical_columns = df_clean.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    for col in categorical_columns:

        if df_clean[col].isnull().sum() > 0:

            df_clean[col] = df_clean[col].fillna(
                "Unknown"
            )

    print("\nMissing Value Treatment Completed!")

    print("\nRemaining Missing Values:")
    print(
        df_clean.isnull().sum()[
            df_clean.isnull().sum() > 0
        ]
    )

    return df_clean

# ------------------------------------------------------------
# Validate Missing Value Treatment
# ------------------------------------------------------------

def validate_missing_treatment(original_df, treated_df):

    comparison = pd.DataFrame({

        "Original_Missing": original_df.isnull().sum(),

        "Treated_Missing": treated_df.isnull().sum()

    })

    comparison["Missing_Reduced"] = (
        comparison["Original_Missing"]
        - comparison["Treated_Missing"]
    )

    comparison["Remaining_Percentage"] = (
        comparison["Treated_Missing"]
        / len(treated_df)
    ) * 100

    comparison = comparison[
        comparison["Original_Missing"] > 0
    ].sort_values(
        by="Original_Missing",
        ascending=False
    )

    print("\nMissing Value Treatment Validation:")
    print(comparison)

    return comparison

# ------------------------------------------------------------
# Save Cleaned Dataset
# ------------------------------------------------------------

def save_cleaned_data(df):

    processed_dir = PROJECT_DIR / "data" / "processed"

    processed_dir.mkdir(parents=True, exist_ok=True)

    output_path = processed_dir / "telecom_cleaned.csv"

    df.to_csv(output_path, index=False)

    print("\nCleaned dataset saved successfully!")
    print("Saved Location:", output_path)
    print("Final Shape:", df.shape)

    return output_path

# ============================================================
# Main Execution
# ============================================================

if __name__ == "__main__":

    # Step 1: Load dataset
    df = load_telecom_data()

    # Step 2: Load field descriptions
    df_features = load_field_descriptions()

    # Step 3: Remove summary row
    df_clean = remove_summary_row(df)

    # Step 4: Initial missing value checks
    check_missing_values(df_clean)

    # Step 5: Generate missing value report
    missing_report = missing_value_report(df_clean)

    # Step 6: Classify missing columns
    classify_missing_columns(df_clean)

    # Step 7: Identify column types
    identify_column_types(df_clean)

    # Step 8: Save initial cleaned dataset
    save_cleaned_data(df_clean)

    # Step 9: Apply missing value treatment
    df_treated = treat_missing_values(df_clean)

    missing_validation = validate_missing_treatment(
    df_clean,
    df_treated
)
    # Step 10: Save treated dataset
    processed_dir = PROJECT_DIR / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    treated_path = processed_dir / "telecom_treated.csv"

    df_treated.to_csv(treated_path, index=False)

    print("\nTreated dataset saved successfully!")
    print("Saved Location:", treated_path)
    print("Final Shape:", df_treated.shape)

    print("\nData Cleaning Process Completed!")