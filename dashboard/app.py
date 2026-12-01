# ============================================================
# TELECOM USER ANALYTICS DASHBOARD
# Project: TellCo - Telecom User Analytics
# ============================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ------------------------------------------------------------
# 1. Page Configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="TellCo | User Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)


# ------------------------------------------------------------
# 2. Project Paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"

FILES = {
    "overview": DATA_DIR / "telecom_cleaned.csv",
    "customer": DATA_DIR / "customer_summary.csv",
    "engagement": DATA_DIR / "customer_engagement_clustered.csv",
    "experience": DATA_DIR / "customer_experience.csv",
    "satisfaction": DATA_DIR / "final_customer_satisfaction.csv"
}


# ------------------------------------------------------------
# 3. Professional Theme
# ------------------------------------------------------------

NAVY = "#264653"
TEAL = "#2A9D8F"
GOLD = "#E9C46A"


st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: #F7F9FB;
    }}

    h1, h2, h3 {{
        color: {NAVY};
    }}

    div[data-testid="stMetric"] {{
        background-color: white;
        border: 1px solid #E5E7EB;
        padding: 15px;
        border-radius: 10px;
    }}

    div[data-testid="stMetricValue"] {{
        color: {TEAL};
    }}

    section[data-testid="stSidebar"] {{
        background-color: #EAF1F4;
    }}
    </style>
    """,
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# 4. Load Data
# ------------------------------------------------------------

@st.cache_data
def load_data():

    data = {}

    for key, path in FILES.items():

        if path.exists():
            data[key] = pd.read_csv(path)
        else:
            data[key] = None

    return data


data = load_data()


# ------------------------------------------------------------
# 5. Dashboard Header
# ------------------------------------------------------------

st.title("📊 TellCo – Telecom User Analytics")

st.markdown(
    """
    **Customer Overview | Engagement | Experience | Satisfaction**

    An analytical dashboard to understand customer behaviour,
    network experience and satisfaction patterns.
    """
)

st.divider()


# ------------------------------------------------------------
# 6. Sidebar Navigation
# ------------------------------------------------------------

st.sidebar.title("📌 Dashboard Navigation")

page = st.sidebar.radio(
    "Select Analysis Section",
    [
        "Executive Overview",
        "User Overview",
        "User Engagement",
        "Experience Analytics",
        "Satisfaction Analysis"
    ]
)


# ------------------------------------------------------------
# 7. Helper Function
# ------------------------------------------------------------

def show_missing_file(message):

    st.error(message)
    st.info(
        "Please run the corresponding Python analysis module "
        "and check the data/processed folder."
    )


def show_dataframe(df):

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    st.header("Executive Overview")

    customer_df = data["customer"]
    engagement_df = data["engagement"]
    experience_df = data["experience"]
    satisfaction_df = data["satisfaction"]

    if all(
        item is not None
        for item in [
            customer_df,
            engagement_df,
            experience_df,
            satisfaction_df
        ]
    ):

        total_customers = customer_df[
            "MSISDN/Number"
        ].nunique()

        total_sessions = customer_df[
            "Number_of_Sessions"
        ].sum()

        total_traffic = customer_df[
            "Total_Traffic_Bytes"
        ].sum()

        average_satisfaction = satisfaction_df[
            "Satisfaction_Score"
        ].mean()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

        col2.metric(
            "Total Sessions",
            f"{total_sessions:,}"
        )

        col3.metric(
            "Total Traffic",
            f"{total_traffic / 1e12:.2f} TB"
        )

        col4.metric(
            "Average Satisfaction",
            f"{average_satisfaction:.2f}"
        )

        st.subheader("Customer Engagement Distribution")

        engagement_counts = (
            engagement_df["Engagement_Cluster"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            engagement_counts,
            color=TEAL
        )

        st.subheader("Satisfaction Cluster Distribution")

        satisfaction_counts = (
            satisfaction_df["Satisfaction_Cluster"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            satisfaction_counts,
            color=GOLD
        )

    else:
        show_missing_file(
            "One or more required CSV files are missing."
        )


# ============================================================
# PAGE 2: USER OVERVIEW
# ============================================================

elif page == "User Overview":

    st.header("User Overview Analysis")

    customer_df = data["customer"]
    telecom_df = data["overview"]

    if customer_df is not None:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Unique Customers",
            f"{customer_df['MSISDN/Number'].nunique():,}"
        )

        col2.metric(
            "Average Sessions",
            f"{customer_df['Number_of_Sessions'].mean():.2f}"
        )

        col3.metric(
            "Average Customer Traffic",
            f"{customer_df['Total_Traffic_Bytes'].mean() / 1e6:.2f} MB"
        )

        st.subheader("Top 10 Handsets")

        if telecom_df is not None:

            top_handsets = (
                telecom_df["Handset Type"]
                .fillna("Unknown")
                .replace("undefined", "Unknown")
                .value_counts()
                .head(10)
            )

            st.bar_chart(
                top_handsets,
                color=TEAL
            )

            st.subheader("Top 3 Manufacturers")

            manufacturers = (
                telecom_df["Handset Manufacturer"]
                .fillna("Unknown")
                .replace("undefined", "Unknown")
                .value_counts()
            )

            manufacturers = manufacturers[
                manufacturers.index != "Unknown"
            ].head(3)

            st.bar_chart(
                manufacturers,
                color=GOLD
            )

        st.subheader("Application Traffic")

        app_columns = [
            "Social Media_Total_Bytes",
            "Google_Total_Bytes",
            "Email_Total_Bytes",
            "Youtube_Total_Bytes",
            "Netflix_Total_Bytes",
            "Gaming_Total_Bytes",
            "Other_Total_Bytes"
        ]

        available_apps = [
            col for col in app_columns
            if col in customer_df.columns
        ]

        if available_apps:

            app_traffic = (
                customer_df[available_apps]
                .sum()
                .sort_values(ascending=False)
            )

            app_traffic.index = [
                name.replace("_Total_Bytes", "")
                for name in app_traffic.index
            ]

            st.bar_chart(
                app_traffic,
                color=NAVY
            )

    else:
        show_missing_file(
            "customer_summary.csv not found."
        )


# ============================================================
# PAGE 3: USER ENGAGEMENT
# ============================================================

elif page == "User Engagement":

    st.header("User Engagement Analysis")

    engagement_df = data["engagement"]

    if engagement_df is not None:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Customers",
            f"{len(engagement_df):,}"
        )

        col2.metric(
            "Average Sessions",
            f"{engagement_df['Number_of_Sessions'].mean():.2f}"
        )

        col3.metric(
            "Average Traffic",
            f"{engagement_df['Total_Traffic_Bytes'].mean() / 1e6:.2f} MB"
        )

        st.subheader("Engagement Cluster Distribution")

        cluster_counts = (
            engagement_df["Engagement_Cluster"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            cluster_counts,
            color=TEAL
        )

        st.subheader("Engagement Cluster Summary")

        cluster_summary = (
            engagement_df
            .groupby("Engagement_Cluster")
            .agg(
                Customer_Count=("MSISDN/Number", "nunique"),
                Average_Sessions=("Number_of_Sessions", "mean"),
                Average_Duration=("Total_Session_Duration_ms", "mean"),
                Average_Traffic=("Total_Traffic_Bytes", "mean")
            )
            .reset_index()
        )

        show_dataframe(cluster_summary)

        st.subheader("Top 10 Highly Engaged Customers")

        top_customers = (
            engagement_df
            .nlargest(10, "Total_Traffic_Bytes")
            [
                [
                    "MSISDN/Number",
                    "Number_of_Sessions",
                    "Total_Traffic_Bytes",
                    "Engagement_Cluster"
                ]
            ]
        )

        show_dataframe(top_customers)

    else:
        show_missing_file(
            "customer_engagement_clustered.csv not found."
        )


# ============================================================
# PAGE 4: EXPERIENCE ANALYTICS
# ============================================================

elif page == "Experience Analytics":

    st.header("Network Experience Analytics")

    experience_df = data["experience"]

    if experience_df is not None:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Customers",
            f"{len(experience_df):,}"
        )

        col2.metric(
            "Average RTT",
            f"{experience_df['Average_RTT'].mean():.2f} ms"
        )

        col3.metric(
            "Average Throughput",
            f"{experience_df['Average_Throughput'].mean():.2f} kbps"
        )

        st.subheader("Experience Cluster Distribution")

        cluster_counts = (
            experience_df["Experience_Cluster"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            cluster_counts,
            color=GOLD
        )

        st.subheader("Experience Cluster Summary")

        cluster_summary = (
            experience_df
            .groupby("Experience_Cluster")
            .agg(
                Customer_Count=("MSISDN/Number", "nunique"),
                Average_TCP=("Average_TCP_Retransmission", "mean"),
                Average_RTT=("Average_RTT", "mean"),
                Average_Throughput=("Average_Throughput", "mean")
            )
            .reset_index()
        )

        show_dataframe(cluster_summary)

        st.subheader("Top 10 Handsets by Customer Count")

        handset_summary = (
            experience_df["Handset Type"]
            .value_counts()
            .head(10)
        )

        st.bar_chart(
            handset_summary,
            color=TEAL
        )

    else:
        show_missing_file(
            "customer_experience.csv not found."
        )


# ============================================================
# PAGE 5: SATISFACTION ANALYSIS
# ============================================================

elif page == "Satisfaction Analysis":

    st.header("Customer Satisfaction Analysis")

    satisfaction_df = data["satisfaction"]

    if satisfaction_df is not None:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Customers",
            f"{len(satisfaction_df):,}"
        )

        col2.metric(
            "Average Satisfaction Score",
            f"{satisfaction_df['Satisfaction_Score'].mean():.2f}"
        )

        col3.metric(
            "Highest Satisfaction Score",
            f"{satisfaction_df['Satisfaction_Score'].max():.2f}"
        )

        st.subheader("Satisfaction Cluster Distribution")

        cluster_counts = (
            satisfaction_df["Satisfaction_Cluster"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            cluster_counts,
            color=GOLD
        )

        st.subheader("Average Satisfaction by Cluster")

        cluster_summary = (
            satisfaction_df
            .groupby("Satisfaction_Cluster")
            .agg(
                Customer_Count=("MSISDN/Number", "nunique"),
                Average_Engagement_Score=("Engagement_Score", "mean"),
                Average_Experience_Score=("Experience_Score", "mean"),
                Average_Satisfaction_Score=("Satisfaction_Score", "mean")
            )
            .reset_index()
        )

        show_dataframe(cluster_summary)

        st.subheader("Top 10 Satisfied Customers")

        top_10 = (
            satisfaction_df
            .nlargest(10, "Satisfaction_Score")
        )

        show_dataframe(top_10)

        csv_data = satisfaction_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Satisfaction Data",
            data=csv_data,
            file_name="final_customer_satisfaction.csv",
            mime="text/csv"
        )

    else:
        show_missing_file(
            "final_customer_satisfaction.csv not found."
        )


# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#264653;">
        <b>TellCo Telecom User Analytics Project</b><br>
        Prepared by: Suresh Kumar<br>
        Data Analysis | Machine Learning | Streamlit Dashboard
    </div>
    """,
    unsafe_allow_html=True
)