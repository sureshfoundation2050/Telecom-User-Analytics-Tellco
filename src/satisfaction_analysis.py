# ============================================================
# PROJECT: USER ANALYTICS IN TELECOMMUNICATION INDUSTRY
# TASK 4: SATISFACTION ANALYSIS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

# ------------------------------------------------------------
# 1. Project Paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

ENGAGEMENT_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "customer_engagement_clustered.csv"
)

EXPERIENCE_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "customer_experience.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
VISUAL_DIR = PROJECT_DIR / "visuals"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. Feature Definitions
# ------------------------------------------------------------

ENGAGEMENT_FEATURES = [
    "Number_of_Sessions",
    "Total_Session_Duration_ms",
    "Total_Traffic_Bytes"
]

EXPERIENCE_FEATURES = [
    "Average_TCP_Retransmission",
    "Average_RTT",
    "Average_Throughput"
]


# ------------------------------------------------------------
# 3. Load Engagement and Experience Data
# ------------------------------------------------------------

def load_satisfaction_data():

    engagement_df = pd.read_csv(ENGAGEMENT_PATH)

    experience_df = pd.read_csv(EXPERIENCE_PATH)

    print("\nEngagement Data Shape:", engagement_df.shape)
    print("Experience Data Shape:", experience_df.shape)

    satisfaction_df = engagement_df.merge(
        experience_df,
        on="MSISDN/Number",
        how="inner"
    )

    print("\nSatisfaction Dataset Merged Successfully!")
    print("Merged Shape:", satisfaction_df.shape)

    return satisfaction_df


# ------------------------------------------------------------
# 4. Calculate Engagement Distance and Score
# ------------------------------------------------------------

def calculate_engagement_score(satisfaction_df):

    scaler = MinMaxScaler()

    engagement_scaled = scaler.fit_transform(
        satisfaction_df[ENGAGEMENT_FEATURES]
    )

    engagement_scaled_df = pd.DataFrame(
        engagement_scaled,
        columns=ENGAGEMENT_FEATURES,
        index=satisfaction_df.index
    )

    # Least engaged cluster from Task 2
    least_engaged_cluster = 2

    cluster_labels = satisfaction_df[
        "Engagement_Cluster"
    ]

    least_engaged_centroid = (
        engagement_scaled_df.loc[
            cluster_labels == least_engaged_cluster
        ].mean().values
    )

    engagement_distances = np.linalg.norm(
        engagement_scaled - least_engaged_centroid,
        axis=1
    )

    satisfaction_df["Engagement_Distance"] = (
        engagement_distances
    )

    print("\nEngagement Distance Calculated!")

    return satisfaction_df


# ------------------------------------------------------------
# 5. Calculate Experience Distance and Score
# ------------------------------------------------------------

def calculate_experience_score(satisfaction_df):

    experience_data = satisfaction_df[
        EXPERIENCE_FEATURES
    ].copy()

    # Log transformation for TCP
    experience_data["Average_TCP_Retransmission"] = (
        np.log1p(
            experience_data["Average_TCP_Retransmission"]
        )
    )

    # Median imputation
    imputer = SimpleImputer(
        strategy="median"
    )

    experience_imputed = imputer.fit_transform(
        experience_data
    )

    # Standardization
    scaler = StandardScaler()

    experience_scaled = scaler.fit_transform(
        experience_imputed
    )

    # Worst experience cluster identified in Task 3
    worst_experience_cluster = 2

    cluster_labels = satisfaction_df[
        "Experience_Cluster"
    ]

    worst_experience_centroid = (
        experience_scaled[
            cluster_labels.values == worst_experience_cluster
        ].mean(axis=0)
    )

    experience_distances = np.linalg.norm(
        experience_scaled - worst_experience_centroid,
        axis=1
    )

    satisfaction_df["Experience_Distance"] = (
        experience_distances
    )

    print("\nExperience Distance Calculated!")

    return satisfaction_df


# ------------------------------------------------------------
# 6. Generate Satisfaction Scores
# ------------------------------------------------------------

def generate_satisfaction_scores(satisfaction_df):

    score_scaler = MinMaxScaler(
        feature_range=(0, 100)
    )

    satisfaction_df[
        ["Engagement_Score", "Experience_Score"]
    ] = score_scaler.fit_transform(
        satisfaction_df[
            [
                "Engagement_Distance",
                "Experience_Distance"
            ]
        ]
    )

    satisfaction_df["Satisfaction_Score"] = (
        satisfaction_df["Engagement_Score"]
        + satisfaction_df["Experience_Score"]
    ) / 2

    print("\nSatisfaction Scores Generated!")

    print(
        satisfaction_df[
            [
                "Engagement_Score",
                "Experience_Score",
                "Satisfaction_Score"
            ]
        ].describe()
    )

    return satisfaction_df


# ------------------------------------------------------------
# 7. Top 10 Satisfied Customers
# ------------------------------------------------------------

def get_top_satisfied_customers(satisfaction_df):

    top_10 = (
        satisfaction_df
        .nlargest(10, "Satisfaction_Score")
        [
            [
                "MSISDN/Number",
                "Engagement_Score",
                "Experience_Score",
                "Satisfaction_Score"
            ]
        ]
    )

    top_10.to_csv(
        REPORT_DIR / "top_10_satisfied_customers.csv",
        index=False
    )

    print("\nTop 10 Satisfied Customers:")
    print(top_10)

    return top_10


# ------------------------------------------------------------
# 8. Regression Model - Satisfaction Score Prediction
# ------------------------------------------------------------

def train_satisfaction_regression(satisfaction_df):

    print("\nTraining Linear Regression Model...")

    # Independent Variables
    features = [
        "Number_of_Sessions",
        "Total_Session_Duration_ms",
        "Total_Traffic_Bytes",
        "Average_TCP_Retransmission",
        "Average_RTT",
        "Average_Throughput"
    ]

    # Check required columns
    missing_features = [
        col for col in features
        if col not in satisfaction_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Input Features
    X = satisfaction_df[features]

    # Target Variable
    y = satisfaction_df["Satisfaction_Score"]

    # Linear Regression Pipeline
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", LinearRegression())
    ])

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Model Training
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Model Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    regression_results = pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "R2 Score"],
        "Value": [mae, mse, rmse, r2]
    })

    print("\nLinear Regression Model Results:")
    print(regression_results)

    # Save Regression Results
    regression_results.to_csv(
        REPORT_DIR / "regression_model_results.csv",
        index=False
    )

    print("\nRegression Model Training Completed!")

    return model, regression_results


# ------------------------------------------------------------
# 9. Satisfaction Clustering (K=2)
# ------------------------------------------------------------

def perform_satisfaction_clustering(satisfaction_df):

    features = [
        "Engagement_Score",
        "Experience_Score"
    ]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        satisfaction_df[features]
    )

    kmeans = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(
        X_scaled
    )

    satisfaction_df["Satisfaction_Cluster"] = (
        cluster_labels
    )

    print("\nSatisfaction Clustering Completed!")

    print("\nCluster Distribution:")
    print(
        satisfaction_df[
            "Satisfaction_Cluster"
        ].value_counts().sort_index()
    )

    return satisfaction_df, kmeans


# ------------------------------------------------------------
# 10. Cluster-wise Satisfaction Summary
# ------------------------------------------------------------

def get_satisfaction_cluster_summary(satisfaction_df):

    cluster_summary = (
        satisfaction_df
        .groupby("Satisfaction_Cluster")
        .agg(
            Customer_Count=(
                "MSISDN/Number", "nunique"
            ),
            Average_Engagement_Score=(
                "Engagement_Score", "mean"
            ),
            Average_Experience_Score=(
                "Experience_Score", "mean"
            ),
            Average_Satisfaction_Score=(
                "Satisfaction_Score", "mean"
            )
        )
    )

    cluster_summary.to_csv(
        REPORT_DIR / "satisfaction_cluster_summary.csv"
    )

    print("\nSatisfaction Cluster Summary:")
    print(cluster_summary)

    # Visualization
    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=cluster_summary.reset_index(),
        x="Satisfaction_Cluster",
        y="Average_Satisfaction_Score",
        color="#2A9D8F"
    )

    plt.title("Average Satisfaction Score by Cluster")
    plt.xlabel("Satisfaction Cluster")
    plt.ylabel("Average Satisfaction Score")

    plt.tight_layout()

    plt.savefig(
        VISUAL_DIR / "task4_satisfaction_clusters.png",
        dpi=300
    )

    plt.close()

    return cluster_summary


# ------------------------------------------------------------
# 11. Export Final Customer Satisfaction Table
# ------------------------------------------------------------

def save_final_satisfaction_data(satisfaction_df):

    final_columns = [
        "MSISDN/Number",
        "Engagement_Score",
        "Experience_Score",
        "Satisfaction_Score",
        "Satisfaction_Cluster"
    ]

    final_df = satisfaction_df[
        final_columns
    ].copy()

    output_path = (
        OUTPUT_DIR / "final_customer_satisfaction.csv"
    )

    final_df.to_csv(
        output_path,
        index=False
    )

    print("\nFinal Satisfaction Dataset Saved!")
    print("Location:", output_path)
    print("Shape:", final_df.shape)

    return final_df


# ------------------------------------------------------------
# 12. Main Execution
# ------------------------------------------------------------

if __name__ == "__main__":

    # Step 1: Load and merge datasets
    satisfaction_df = load_satisfaction_data()

    # Step 2: Calculate Engagement Distance
    satisfaction_df = calculate_engagement_score(
        satisfaction_df
    )

    # Step 3: Calculate Experience Distance
    satisfaction_df = calculate_experience_score(
        satisfaction_df
    )

    # Step 4: Generate Satisfaction Scores
    satisfaction_df = generate_satisfaction_scores(
        satisfaction_df
    )

    # Step 5: Get Top 10 Satisfied Customers
    top_10 = get_top_satisfied_customers(
        satisfaction_df
    )

    # Step 6: Train Linear Regression Model
    regression_model, regression_results = train_satisfaction_regression(
        satisfaction_df
    )

    # Step 7: Satisfaction Clustering (K=2)
    satisfaction_df, kmeans = perform_satisfaction_clustering(
        satisfaction_df
    )

    # Step 8: Generate Cluster Summary
    cluster_summary = get_satisfaction_cluster_summary(
        satisfaction_df
    )

    # Step 9: Export Final Customer Satisfaction Table
    final_df = save_final_satisfaction_data(
        satisfaction_df
    )

    # Final Completion Message
    print("\n======================================")
    print("SATISFACTION ANALYSIS COMPLETED!")
    print("======================================")