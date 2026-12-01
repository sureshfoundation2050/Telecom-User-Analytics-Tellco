# ============================================================
# PROJECT: USER ANALYTICS IN TELECOMMUNICATION INDUSTRY
# TASK 3: EXPERIENCE ANALYTICS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# ------------------------------------------------------------
# 1. Project Paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR / "data" / "processed" / "telecom_cleaned.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
VISUAL_DIR = PROJECT_DIR / "visuals"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. Experience Columns
# ------------------------------------------------------------

TCP_COLUMNS = [
    "TCP DL Retrans. Vol (Bytes)",
    "TCP UL Retrans. Vol (Bytes)"
]

RTT_COLUMNS = [
    "Avg RTT DL (ms)",
    "Avg RTT UL (ms)"
]

THROUGHPUT_COLUMNS = [
    "Avg Bearer TP DL (kbps)",
    "Avg Bearer TP UL (kbps)"
]

HANDSET_COLUMN = "Handset Type"


# ------------------------------------------------------------
# 3. Load Dataset
# ------------------------------------------------------------

def load_experience_data():

    df = pd.read_csv(DATA_PATH)

    print("\nExperience Dataset Loaded Successfully!")
    print("Dataset Shape:", df.shape)

    return df


# ------------------------------------------------------------
# 4. Prepare Experience Metrics
# ------------------------------------------------------------

def prepare_experience_metrics(df):

    required_columns = (
        ["MSISDN/Number"]
        + TCP_COLUMNS
        + RTT_COLUMNS
        + THROUGHPUT_COLUMNS
        + [HANDSET_COLUMN]
    )

    data = df[required_columns].copy()

    # Remove rows without customer ID
    data = data.dropna(
        subset=["MSISDN/Number"]
    )

    # Convert network metrics to numeric
    numeric_columns = (
        TCP_COLUMNS
        + RTT_COLUMNS
        + THROUGHPUT_COLUMNS
    )

    for col in numeric_columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

        data[col] = data[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Invalid negative network measurements are treated as missing
        data.loc[data[col] < 0, col] = np.nan

    # Handset missing values
    data[HANDSET_COLUMN] = (
        data[HANDSET_COLUMN]
        .fillna("Unknown")
        .replace("undefined", "Unknown")
    )

    # Customer-level aggregation
    experience_metrics = (
        data.groupby("MSISDN/Number")
        .agg({
            TCP_COLUMNS[0]: "mean",
            TCP_COLUMNS[1]: "mean",
            RTT_COLUMNS[0]: "mean",
            RTT_COLUMNS[1]: "mean",
            THROUGHPUT_COLUMNS[0]: "mean",
            THROUGHPUT_COLUMNS[1]: "mean",
            HANDSET_COLUMN: lambda x: (
                x.mode().iloc[0]
                if not x.mode().empty
                else "Unknown"
            )
        })
        .reset_index()
    )

    experience_metrics.rename(
        columns={
            TCP_COLUMNS[0]: "TCP_DL_Retransmission",
            TCP_COLUMNS[1]: "TCP_UL_Retransmission",
            RTT_COLUMNS[0]: "Average_RTT_DL",
            RTT_COLUMNS[1]: "Average_RTT_UL",
            THROUGHPUT_COLUMNS[0]: "Average_Throughput_DL",
            THROUGHPUT_COLUMNS[1]: "Average_Throughput_UL"
        },
        inplace=True
    )

    # Mean of available DL and UL measurements
    experience_metrics["Average_TCP_Retransmission"] = (
        experience_metrics[
            [
                "TCP_DL_Retransmission",
                "TCP_UL_Retransmission"
            ]
        ].mean(axis=1)
    )

    experience_metrics["Average_RTT"] = (
        experience_metrics[
            [
                "Average_RTT_DL",
                "Average_RTT_UL"
            ]
        ].mean(axis=1)
    )

    experience_metrics["Average_Throughput"] = (
        experience_metrics[
            [
                "Average_Throughput_DL",
                "Average_Throughput_UL"
            ]
        ].mean(axis=1)
    )

    print("\nExperience Metrics Prepared!")
    print("Shape:", experience_metrics.shape)

    return experience_metrics


# ------------------------------------------------------------
# 5. Top, Bottom and Most Frequent Values
# ------------------------------------------------------------

def get_network_metric_analysis(df):

    columns = {
        "TCP_Retransmission": "Average_TCP_Retransmission",
        "RTT": "Average_RTT",
        "Throughput": "Average_Throughput"
    }

    results = {}

    for name, col in columns.items():

        valid_values = df[col].dropna()

        top_10 = valid_values.nlargest(10)

        bottom_10 = valid_values.nsmallest(10)

        most_frequent = valid_values.value_counts().head(10)

        results[name] = {
            "Top_10": top_10,
            "Bottom_10": bottom_10,
            "Most_Frequent": most_frequent
        }

        top_10.to_csv(
            REPORT_DIR / f"{name}_top10.csv",
            index=False
        )

        bottom_10.to_csv(
            REPORT_DIR / f"{name}_bottom10.csv",
            index=False
        )

        most_frequent.to_csv(
            REPORT_DIR / f"{name}_most_frequent.csv"
        )

        print(f"\n{name} - Top 10:")
        print(top_10.to_string(index=False))

        print(f"\n{name} - Bottom 10:")
        print(bottom_10.to_string(index=False))

        print(f"\n{name} - Most Frequent:")
        print(most_frequent)

    return results


# ------------------------------------------------------------
# 6. Handset-wise Experience Analysis
# ------------------------------------------------------------

def get_handset_experience(experience_metrics):

    handset_summary = (
        experience_metrics
        .groupby("Handset Type")
        .agg(
            Customer_Count=("MSISDN/Number", "nunique"),
            Average_TCP=(
                "Average_TCP_Retransmission", "mean"
            ),
            Average_RTT=("Average_RTT", "mean"),
            Average_Throughput=(
                "Average_Throughput", "mean"
            )
        )
        .reset_index()
        .sort_values(
            "Customer_Count",
            ascending=False
        )
    )

    handset_summary.to_csv(
        REPORT_DIR / "handset_experience_summary.csv",
        index=False
    )

    print("\nHandset-wise Experience Summary:")
    print(handset_summary.head(10))

    # Top 10 handsets by customer count
    top_handsets = handset_summary.head(10)

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=top_handsets,
        x="Customer_Count",
        y="Handset Type",
        color="#264653"
    )

    plt.title("Top 10 Handsets by Customer Count")
    plt.xlabel("Number of Customers")
    plt.ylabel("Handset Type")

    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "top_10_handset_experience.png",
        dpi=300
    )

    plt.close()

    return handset_summary


# ------------------------------------------------------------
# 7. Prepare Data for Experience Clustering
# ------------------------------------------------------------

def prepare_clustering_data(experience_metrics):

    features = [
        "Average_TCP_Retransmission",
        "Average_RTT",
        "Average_Throughput"
    ]

    X = experience_metrics[features].copy()

    # Log transformation for skewed TCP values
    X["Average_TCP_Retransmission"] = np.log1p(
        X["Average_TCP_Retransmission"]
    )

    # Median imputation
    imputer = SimpleImputer(
        strategy="median"
    )

    X_imputed = imputer.fit_transform(X)

    # Standardization
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_imputed
    )

    print("\nExperience Clustering Data Prepared!")
    print("Shape:", X_scaled.shape)

    return X_scaled


# ------------------------------------------------------------
# 8. KMeans Clustering (K=3)
# ------------------------------------------------------------

def perform_experience_clustering(
    experience_metrics,
    X_scaled
):

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(
        X_scaled
    )

    experience_clustered = experience_metrics.copy()

    experience_clustered["Experience_Cluster"] = (
        cluster_labels
    )

    print("\nExperience KMeans Clustering Completed!")

    print("\nCluster Distribution:")
    print(
        experience_clustered[
            "Experience_Cluster"
        ].value_counts().sort_index()
    )

    return experience_clustered, kmeans


# ------------------------------------------------------------
# 9. Experience Cluster Summary
# ------------------------------------------------------------

def get_experience_cluster_summary(
    experience_clustered
):

    cluster_summary = (
        experience_clustered
        .groupby("Experience_Cluster")
        .agg(
            Customer_Count=(
                "MSISDN/Number", "nunique"
            ),
            Average_TCP=(
                "Average_TCP_Retransmission", "mean"
            ),
            Average_RTT=(
                "Average_RTT", "mean"
            ),
            Average_Throughput=(
                "Average_Throughput", "mean"
            )
        )
    )

    cluster_summary.to_csv(
        REPORT_DIR / "experience_cluster_summary.csv"
    )

    print("\nExperience Cluster Summary:")
    print(cluster_summary)

    # Cluster visualization
    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=cluster_summary.reset_index(),
        x="Experience_Cluster",
        y="Customer_Count",
        color="#2A9D8F"
    )

    plt.title("Experience Cluster Distribution")
    plt.xlabel("Experience Cluster")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "task3_experience_clusters.png",
        dpi=300
    )

    plt.close()

    return cluster_summary


# ------------------------------------------------------------
# 10. Save Final Experience Dataset
# ------------------------------------------------------------

def save_experience_outputs(experience_clustered):

    output_path = (
        OUTPUT_DIR / "customer_experience.csv"
    )

    experience_clustered.to_csv(
        output_path,
        index=False
    )

    print("\nExperience Dataset Saved Successfully!")
    print("Location:", output_path)
    print("Shape:", experience_clustered.shape)

    return output_path


# ------------------------------------------------------------
# 11. Main Execution
# ------------------------------------------------------------

if __name__ == "__main__":

    # Step 1: Load dataset
    df = load_experience_data()

    # Step 2: Prepare customer-level experience metrics
    experience_metrics = prepare_experience_metrics(df)

    # Step 3: Top, bottom and frequent values
    network_results = get_network_metric_analysis(
        experience_metrics
    )

    # Step 4: Handset-wise experience
    handset_summary = get_handset_experience(
        experience_metrics
    )

    # Step 5: Prepare clustering data
    X_scaled = prepare_clustering_data(
        experience_metrics
    )

    # Step 6: KMeans clustering
    experience_clustered, kmeans_model = (
        perform_experience_clustering(
            experience_metrics,
            X_scaled
        )
    )

    # Step 7: Cluster summary
    cluster_summary = get_experience_cluster_summary(
        experience_clustered
    )

    # Step 8: Save final output
    save_experience_outputs(
        experience_clustered
    )

    print("\n======================================")
    print("EXPERIENCE ANALYTICS COMPLETED!")
    print("======================================")