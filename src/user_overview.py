# ============================================================
# PROJECT: USER ANALYTICS IN TELECOMMUNICATION INDUSTRY
# TASK 1: USER OVERVIEW ANALYSIS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ------------------------------------------------------------
# 1. Project Paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "telecom_treated.csv"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
VISUAL_DIR = PROJECT_DIR / "visuals"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. Application Columns
# ------------------------------------------------------------

APPLICATIONS = {
    "Social Media": [
        "Social Media DL (Bytes)",
        "Social Media UL (Bytes)"
    ],
    "Google": [
        "Google DL (Bytes)",
        "Google UL (Bytes)"
    ],
    "Email": [
        "Email DL (Bytes)",
        "Email UL (Bytes)"
    ],
    "Youtube": [
        "Youtube DL (Bytes)",
        "Youtube UL (Bytes)"
    ],
    "Netflix": [
        "Netflix DL (Bytes)",
        "Netflix UL (Bytes)"
    ],
    "Gaming": [
        "Gaming DL (Bytes)",
        "Gaming UL (Bytes)"
    ],
    "Other": [
        "Other DL (Bytes)",
        "Other UL (Bytes)"
    ]
}


# ------------------------------------------------------------
# 3. Load Processed Dataset
# ------------------------------------------------------------

def load_processed_data():

    df = pd.read_csv(DATA_PATH)

    print("\nUser Overview Dataset Loaded Successfully!")
    print("Dataset Shape:", df.shape)

    return df


# ------------------------------------------------------------
# 4. Top Handsets and Manufacturers
# ------------------------------------------------------------

def get_handset_analysis(df):

    handset_data = df.copy()

    handset_data["Handset Type"] = (
    handset_data["Handset Type"]
    .fillna("Unknown")
    .replace("undefined", "Unknown")
)

    handset_data["Handset Manufacturer"] = (
    handset_data["Handset Manufacturer"]
    .fillna("Unknown")
    .replace("undefined", "Unknown")
)
# Top 10 handsets
    top_10_handsets = (
        handset_data["Handset Type"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    top_10_handsets.columns = [
        "Handset",
        "Count"
    ]

    # Top 3 manufacturers
    top_3_manufacturers = (
        handset_data["Handset Manufacturer"]
        .value_counts()
        .head(3)
        .index.tolist()
    )

    # Top 5 handsets per manufacturer
    top_5_per_manufacturer = (
        handset_data[
            handset_data["Handset Manufacturer"].isin(
                top_3_manufacturers
            )
        ]
        .groupby(
            ["Handset Manufacturer", "Handset Type"]
        )
        .size()
        .reset_index(name="Count")
        .sort_values(
            ["Handset Manufacturer", "Count"],
            ascending=[True, False]
        )
        .groupby("Handset Manufacturer")
        .head(5)
    )

    top_10_handsets.to_csv(
        OUTPUT_DIR / "top_10_handsets.csv",
        index=False
    )

    top_5_per_manufacturer.to_csv(
        OUTPUT_DIR / "top_5_handsets_per_manufacturer.csv",
        index=False
    )

    print("\nTop 10 Handsets:")
    print(top_10_handsets)

    print("\nTop 3 Manufacturers:")
    print(top_3_manufacturers)

    print("\nTop 5 Handsets per Manufacturer:")
    print(top_5_per_manufacturer)

    return (
        top_10_handsets,
        top_3_manufacturers,
        top_5_per_manufacturer
    )


# ------------------------------------------------------------
# 5. Customer-Level Aggregation
# ------------------------------------------------------------

def get_customer_aggregates(df):

    df = df.copy()

    # Customer ID is mandatory for customer aggregation
    df = df.dropna(
        subset=["MSISDN/Number"]
    )

    aggregation_rules = {
        "Bearer Id": "count",
        "Dur. (ms)": "sum",
        "Total DL (Bytes)": "sum",
        "Total UL (Bytes)": "sum"
    }

    customer_summary = (
        df.groupby("MSISDN/Number")
        .agg(aggregation_rules)
        .reset_index()
    )

    customer_summary.rename(
        columns={
            "Bearer Id": "Number_of_Sessions",
            "Dur. (ms)": "Total_Session_Duration_ms",
            "Total DL (Bytes)": "Total_DL_Bytes",
            "Total UL (Bytes)": "Total_UL_Bytes"
        },
        inplace=True
    )

    customer_summary["Total_Traffic_Bytes"] = (
        customer_summary["Total_DL_Bytes"]
        + customer_summary["Total_UL_Bytes"]
    )

    # Application traffic aggregation
    for app, columns in APPLICATIONS.items():

        app_column = f"{app}_Total_Bytes"

        customer_summary[app_column] = (
            df.groupby("MSISDN/Number")[columns]
            .sum()
            .sum(axis=1)
            .reindex(customer_summary["MSISDN/Number"])
            .values
        )

    # Total application traffic
    app_columns = [
        f"{app}_Total_Bytes"
        for app in APPLICATIONS
    ]

    customer_summary["Total_Application_Traffic_Bytes"] = (
        customer_summary[app_columns].sum(axis=1)
    )

    customer_summary["Traffic_Difference_Bytes"] = (
        customer_summary["Total_Traffic_Bytes"]
        - customer_summary["Total_Application_Traffic_Bytes"]
    )

    output_path = OUTPUT_DIR / "customer_summary.csv"

    customer_summary.to_csv(
        output_path,
        index=False
    )

    print("\nCustomer Aggregation Completed!")
    print("Customer Summary Shape:", customer_summary.shape)
    print("Unique Customers:", customer_summary["MSISDN/Number"].nunique())

    print("\nCustomer Summary Saved:", output_path)

    return customer_summary

# ------------------------------------------------------------
# Log-Transformed Customer Traffic Histogram
# ------------------------------------------------------------

def plot_log_transformed_traffic(customer_summary):

    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path

    # Create visuals directory
    PROJECT_DIR = Path(__file__).resolve().parent.parent
    VISUAL_DIR = PROJECT_DIR / "visuals" / "user_overview"
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)

    # Create Log Transformed Column if not available
    import numpy as np

    if "Log_Total_Traffic_Bytes" not in customer_summary.columns:

        customer_summary["Log_Total_Traffic_Bytes"] = np.log10(
        customer_summary["Total_Traffic_Bytes"].clip(lower=1)
    )

    print("\nLog Transformation Applied Successfully!")

    # Create Histogram
    plt.figure(figsize=(11, 6))

    sns.histplot(
        data=customer_summary,
        x="Log_Total_Traffic_Bytes",
        bins=50,
        kde=True,
        color="#457B9D",
        edgecolor="white",
        linewidth=0.4
    )

    plt.title(
        "Log-Transformed Customer Traffic Distribution",
        pad=15
    )

    plt.xlabel("Log10(Total Traffic Bytes)")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    # Save Graph
    output_path = (
        VISUAL_DIR / "log_transformed_traffic_histogram.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    print("\nLog-Transformed Traffic Histogram Saved!")
    print("Saved Location:", output_path)

    return output_path

# ------------------------------------------------------------
# 6. Descriptive Statistics
# ------------------------------------------------------------

def perform_descriptive_analysis(customer_summary):

    numeric_data = customer_summary.select_dtypes(
    include=["number"]
).drop(
    columns=["MSISDN/Number"],
    errors="ignore"
)
    
    descriptive_stats = numeric_data.describe().T

    descriptive_stats.to_csv(
        REPORT_DIR / "descriptive_statistics.csv"
    )

    print("\nDescriptive Statistics:")
    print(descriptive_stats)

    return descriptive_stats


# ------------------------------------------------------------
# 7. Univariate Analysis
# ------------------------------------------------------------

def perform_univariate_analysis(customer_summary):

    columns = [
        "Number_of_Sessions",
        "Total_Session_Duration_ms",
        "Total_DL_Bytes",
        "Total_UL_Bytes",
        "Total_Traffic_Bytes"
    ]

    for col in columns:

        plt.figure(figsize=(9, 5))

        sns.histplot(
            customer_summary[col],
            bins=50,
            kde=True,
            color="#2A9D8F"
        )

        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Customer Count")

        plt.tight_layout()

        plt.savefig(
            VISUAL_DIR / f"{col}_distribution.png",
            dpi=300
        )

        plt.close()

    print("\nUnivariate Analysis Graphs Saved!")


# ------------------------------------------------------------
# 8. Application Traffic Analysis
# ------------------------------------------------------------

def get_application_traffic(customer_summary):

    app_columns = [
        f"{app}_Total_Bytes"
        for app in APPLICATIONS
    ]

    application_traffic = (
        customer_summary[app_columns]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    application_traffic.columns = [
        "Application",
        "Total_Traffic_Bytes"
    ]

    application_traffic.to_csv(
        OUTPUT_DIR / "application_traffic.csv",
        index=False
    )

    print("\nApplication Traffic:")
    print(application_traffic)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=application_traffic,
        x="Application",
        y="Total_Traffic_Bytes",
        color="#264653"
    )

    plt.title("Total Traffic by Application")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "application_traffic.png",
        dpi=300
    )

    plt.close()

    return application_traffic


# ------------------------------------------------------------
# 9. Correlation Analysis
# ------------------------------------------------------------

def perform_correlation_analysis(customer_summary):

    app_columns = [
        f"{app}_Total_Bytes"
        for app in APPLICATIONS
    ]

    correlation_matrix = (
        customer_summary[app_columns]
        .corr()
    )

    correlation_matrix.to_csv(
        REPORT_DIR / "application_correlation.csv"
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="YlGnBu",
        fmt=".2f"
    )

    plt.title("Application Traffic Correlation")

    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "application_correlation.png",
        dpi=300
    )

    plt.close()

    print("\nCorrelation Analysis Completed!")

    return correlation_matrix


# ------------------------------------------------------------
# 10. PCA Analysis
# ------------------------------------------------------------

def perform_pca_analysis(customer_summary):

    app_columns = [
        f"{app}_Total_Bytes"
        for app in APPLICATIONS
    ]

    pca_data = customer_summary[app_columns].copy()

    # Handle missing/infinite values
    pca_data = pca_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    pca_data = pca_data.fillna(
        pca_data.median()
    )

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        pca_data
    )

    pca = PCA()

    pca_result = pca.fit_transform(
        scaled_data
    )

    explained_variance = pd.DataFrame({
        "Principal_Component": [
            f"PC{i+1}"
            for i in range(len(pca.explained_variance_ratio_))
        ],
        "Explained_Variance_Ratio":
            pca.explained_variance_ratio_,
        "Cumulative_Variance":
            np.cumsum(pca.explained_variance_ratio_)
    })

    explained_variance.to_csv(
        REPORT_DIR / "pca_explained_variance.csv",
        index=False
    )

    print("\nPCA Explained Variance:")
    print(explained_variance)

    return pca_result, explained_variance


# ------------------------------------------------------------
# 11. Main Execution
# ------------------------------------------------------------

if __name__ == "__main__":

    df = load_processed_data()

    (
        top_10_handsets,
        top_3_manufacturers,
        top_5_per_manufacturer
    ) = get_handset_analysis(df)

    customer_summary = get_customer_aggregates(df)

    descriptive_stats = perform_descriptive_analysis(
        customer_summary
    )

    perform_univariate_analysis(customer_summary)

    plot_log_transformed_traffic(customer_summary)

    application_traffic = get_application_traffic(
        customer_summary
    )

    correlation_matrix = perform_correlation_analysis(
        customer_summary
    )

    pca_result, explained_variance = perform_pca_analysis(
        customer_summary
    )

    print("\n======================================")
    print("USER OVERVIEW ANALYSIS COMPLETED!")
    print("======================================")