# ============================================================
# PROJECT: USER ANALYTICS IN TELECOMMUNICATION INDUSTRY
# TASK 2: USER ENGAGEMENT ANALYSIS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans


# ------------------------------------------------------------
# 1. Project Paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "customer_summary.csv"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
VISUAL_DIR = PROJECT_DIR / "visuals"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. Engagement Metrics
# ------------------------------------------------------------

ENGAGEMENT_METRICS = [
    "Number_of_Sessions",
    "Total_Session_Duration_ms",
    "Total_Traffic_Bytes"
]

APPLICATION_COLUMNS = [
    "Social Media_Total_Bytes",
    "Google_Total_Bytes",
    "Email_Total_Bytes",
    "Youtube_Total_Bytes",
    "Netflix_Total_Bytes",
    "Gaming_Total_Bytes",
    "Other_Total_Bytes"
]


# ------------------------------------------------------------
# 3. Load Customer Data
# ------------------------------------------------------------

def load_customer_data():

    df = pd.read_csv(DATA_PATH)

    print("\nCustomer Data Loaded Successfully!")
    print("Dataset Shape:", df.shape)
    print("Unique Customers:", df["MSISDN/Number"].nunique())

    return df


# ------------------------------------------------------------
# 4. Prepare Engagement Metrics
# ------------------------------------------------------------

def prepare_engagement_metrics(df):

    engagement_data = df[
        ["MSISDN/Number"] + ENGAGEMENT_METRICS
    ].copy()

    engagement_data = engagement_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    engagement_data = engagement_data.dropna(
        subset=ENGAGEMENT_METRICS
    )

    print("\nEngagement Metrics Prepared!")
    print("Shape:", engagement_data.shape)

    return engagement_data


# ------------------------------------------------------------
# 5. Top 10 Engaged Customers
# ------------------------------------------------------------

def get_top_engaged_customers(engagement_data):

    top_customers = {}

    for metric in ENGAGEMENT_METRICS:

        top_10 = (
            engagement_data
            .nlargest(10, metric)
            [["MSISDN/Number", metric]]
        )

        top_customers[metric] = top_10

        output_name = metric.lower() + "_top10.csv"

        top_10.to_csv(
            OUTPUT_DIR / output_name,
            index=False
        )

        print(f"\nTop 10 Customers by {metric}:")
        print(top_10)

    return top_customers


# ------------------------------------------------------------
# 6. Normalize Engagement Metrics
# ------------------------------------------------------------

def normalize_engagement_metrics(engagement_data):

    scaler = MinMaxScaler()

    normalized_values = scaler.fit_transform(
        engagement_data[ENGAGEMENT_METRICS]
    )

    normalized_columns = [
        "Sessions_Normalized",
        "Duration_Normalized",
        "Traffic_Normalized"
    ]

    normalized_df = pd.DataFrame(
        normalized_values,
        columns=normalized_columns,
        index=engagement_data.index
    )

    engagement_normalized_df = pd.concat(
        [
            engagement_data[["MSISDN/Number"]],
            normalized_df
        ],
        axis=1
    )

    print("\nEngagement Metrics Normalized!")
    print(engagement_normalized_df.head())

    return engagement_normalized_df
# LOG TRANSFORMED HISTOGRAM

plt.figure(figsize=(11, 6))

sns.histplot(
    data=customer_summary,
    x='Log_Total_Traffic_Bytes',
    
    bins=50,
    kde=True,
    color='#457B9D',
    edgecolor='white',
    linewidth=0.4
)

plt.title(
    'Log-Transformed Customer Traffic Distribution',
    pad=15
)

plt.xlabel('Log10(Total Traffic Bytes)')
plt.ylabel('Number of Customers')

plt.tight_layout()

plt.savefig(
    '../visuals/graph_name.png',
    dpi=300,
    bbox_inches='tight',
    facecolor='white'
)
plt.show()

# ------------------------------------------------------------
# 7. KMeans Clustering (K=3)
# ------------------------------------------------------------

def perform_kmeans_clustering(
    engagement_data,
    engagement_normalized_df
):

    features = [
        "Sessions_Normalized",
        "Duration_Normalized",
        "Traffic_Normalized"
    ]

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(
        engagement_normalized_df[features]
    )

    engagement_clustered = engagement_data.copy()

    engagement_clustered["Engagement_Cluster"] = (
        cluster_labels
    )

    print("\nKMeans Clustering Completed!")

    print("\nCluster Distribution:")
    print(
        engagement_clustered["Engagement_Cluster"]
        .value_counts()
        .sort_index()
    )

    return engagement_clustered, kmeans


# ------------------------------------------------------------
# 8. Cluster Summary
# ------------------------------------------------------------

def get_cluster_summary(engagement_clustered):

    cluster_summary = (
        engagement_clustered
        .groupby("Engagement_Cluster")
        [ENGAGEMENT_METRICS]
        .agg(["min", "max", "mean", "sum"])
    )

    cluster_summary.to_csv(
        REPORT_DIR / "engagement_cluster_summary.csv"
    )

    print("\nEngagement Cluster Summary:")
    print(cluster_summary)

    return cluster_summary


# ------------------------------------------------------------
# 9. Top 10 Users per Application
# ------------------------------------------------------------

def get_top_application_users(df):

    top_application_users = {}

    for app_column in APPLICATION_COLUMNS:

        top_10 = (
            df.nlargest(10, app_column)
            [["MSISDN/Number", app_column]]
        )

        top_application_users[app_column] = top_10

        file_name = (
            app_column.replace(" ", "_")
            .replace("/", "_")
            .replace("(", "")
            .replace(")", "")
            + "_top10.csv"
        )

        top_10.to_csv(
            OUTPUT_DIR / file_name,
            index=False
        )

        print(f"\nTop 10 Users - {app_column}:")
        print(top_10)

    return top_application_users


# ------------------------------------------------------------
# 10. Top 3 Most Used Applications
# ------------------------------------------------------------

def get_top_applications(df):

    application_traffic = (
        df[APPLICATION_COLUMNS]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    application_traffic.columns = [
        "Application",
        "Total_Traffic_Bytes"
    ]

    top_3_applications = application_traffic.head(3)

    top_3_applications.to_csv(
        OUTPUT_DIR / "top_3_applications.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=top_3_applications,
        x="Application",
        y="Total_Traffic_Bytes",
        color="#2A9D8F"
    )

    plt.title("Top 3 Most Used Applications")
    plt.xlabel("Application")
    plt.ylabel("Total Traffic (Bytes)")
    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "top_3_applications.png",
        dpi=300
    )

    plt.close()

    print("\nTop 3 Most Used Applications:")
    print(top_3_applications)

    return top_3_applications


# ------------------------------------------------------------
# 11. Elbow Method
# ------------------------------------------------------------

def perform_elbow_analysis(engagement_normalized_df):

    features = [
        "Sessions_Normalized",
        "Duration_Normalized",
        "Traffic_Normalized"
    ]

    X = engagement_normalized_df[features]

    inertia_values = []

    k_values = range(1, 11)

    for k in k_values:

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(X)

        inertia_values.append(
            model.inertia_
        )

    elbow_results = pd.DataFrame({
        "K": list(k_values),
        "Inertia": inertia_values
    })

    elbow_results.to_csv(
        REPORT_DIR / "engagement_elbow_results.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        elbow_results["K"],
        elbow_results["Inertia"],
        marker="o"
    )

    plt.title("Elbow Method - Optimal K")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")

    plt.xticks(list(k_values))
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "engagement_elbow_method.png",
        dpi=300
    )

    plt.close()

    print("\nElbow Analysis Results:")
    print(elbow_results)

    return elbow_results


# ------------------------------------------------------------
# 12. Save Final Engagement Dataset
# ------------------------------------------------------------

def save_engagement_outputs(
    customer_data,
    engagement_clustered
):

    # Keep all original customer summary columns
    final_engagement_data = customer_data.merge(
        engagement_clustered[
            ["MSISDN/Number", "Engagement_Cluster"]
        ],
        on="MSISDN/Number",
        how="inner"
    )

    output_path = (
        OUTPUT_DIR / "customer_engagement_clustered.csv"
    )

    final_engagement_data.to_csv(
        output_path,
        index=False
    )

    print("\nEngagement Dataset Saved Successfully!")
    print("Location:", output_path)
    print("Shape:", final_engagement_data.shape)

    return final_engagement_data

# ------------------------------------------------------------
# 13. Main Execution
# ------------------------------------------------------------

if __name__ == "__main__":

    # Step 1: Load customer data
    df = load_customer_data()

    # Step 2: Prepare engagement metrics
    engagement_data = prepare_engagement_metrics(df)

    # Step 3: Top 10 engaged customers
    top_customers = get_top_engaged_customers(
        engagement_data
    )

    # Step 4: Normalize metrics
    engagement_normalized_df = (
        normalize_engagement_metrics(engagement_data)
    )

    # Step 5: KMeans clustering
    engagement_clustered, kmeans_model = (
        perform_kmeans_clustering(
            engagement_data,
            engagement_normalized_df
        )
    )

    # Step 6: Cluster summary
    cluster_summary = get_cluster_summary(
        engagement_clustered
    )

    # Step 7: Top 10 users per application
    top_application_users = get_top_application_users(df)

    # Step 8: Top 3 applications
    top_3_applications = get_top_applications(df)

    # Step 9: Elbow analysis
    elbow_results = perform_elbow_analysis(
        engagement_normalized_df
    )

    # Step 10: Save final output
    final_engagement_data = save_engagement_outputs(
    df,
    engagement_clustered
)
    print("\n======================================")
    print("USER ENGAGEMENT ANALYSIS COMPLETED!")
    print("======================================")