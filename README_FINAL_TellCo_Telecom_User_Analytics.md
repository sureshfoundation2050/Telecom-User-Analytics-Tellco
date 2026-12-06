# TellCo Telecom User Analytics & Customer Experience

**Prepared by:** Suresh Kumar  
**Organization:** Nexthikes IT Solutions  
**Project:** Project 5 — TellCo Telecom User Analytics

## 1. Project Overview
This project analyzes TellCo telecom session-level data to understand customer usage, engagement, network experience, and an analytical satisfaction proxy. The workflow covers data preparation, exploratory analysis, customer-level aggregation, segmentation, non-circular regression, MySQL storage, and an interactive Streamlit dashboard.

This is an analytical assessment of the supplied dataset, not a full financial valuation. It does not establish actual customer sentiment, churn, or future revenue.

## 2. Dataset
- Session records retained after removing one non-customer summary row: **150,000**
- Raw data columns: **55**
- Identifiable customers used in customer-level analysis: **106,856**
- Distinct handset types observed: **1,396**

## 3. Project Tasks and Findings

### Task 1 — User Overview and EDA
- Customer, handset, manufacturer, usage, and traffic overview.
- Univariate and bivariate analysis, correlation analysis, and PCA.
- IQR-based outlier detection on 12 numerical EDA measures. Identified outliers were replaced with the corresponding non-outlier mean; missing values in the EDA copy were filled with column means.
- Customer deciles were calculated using **Total Session Duration (ms)**, not total traffic.
- Application traffic totals are interpreted cautiously because they do not reconcile with total download plus upload traffic in the supplied data.

### Task 2 — User Engagement
Engagement uses number of sessions, total session duration, and total traffic. Metrics were normalized before K-Means clustering. Selected segmentation (**K = 3**):
- Low engagement: **81,163 customers (75.96%)**
- Medium engagement: **21,645 customers (20.26%)**
- High engagement: **4,048 customers (3.79%)**

Cluster labels are interpretations of metric profiles; numeric IDs have no inherent order.

### Task 3 — Experience Analytics
Customer-level TCP retransmission, RTT, and throughput metrics were analyzed, including handset-level comparisons and K-Means segmentation (**K = 3**):
- Cluster 0: **18,002 customers**
- Cluster 1: **15,849 customers**
- Cluster 2: **73,005 customers**

Zero and extreme network measurements are data-quality flags and should be validated before operational decisions.

### Task 4 — Satisfaction Analysis
Engagement and experience distances are converted into analytical scores. Satisfaction Score is the average of Engagement Score and Experience Score. K-Means segmentation (**K = 2**):
- Cluster 0: **95,944 customers (89.79%)**, average constructed score **1.28**
- Cluster 1: **10,912 customers (10.21%)**, average constructed score **6.35**

**Limitation:** Satisfaction Scores are analytical proxies derived from usage and network metrics, not survey ratings or direct customer feedback.

## 4. Non-Circular Regression
The selected Linear Regression model predicts **Total Session Duration (ms)** using **Number of Sessions** as its sole predictor. It does not use Engagement Score or Experience Score to predict Satisfaction Score.

| Metric | Test-set result |
|---|---:|
| Train/test split | 80:20 |
| MAE | 71,527.53 ms |
| MSE | 15,012,132,921.23 ms² |
| RMSE | 122,524.01 ms |
| R² | 0.4158 (41.58%) |

An exploratory multi-feature model using sessions and network metrics achieved a weaker R² of **0.0040**. The one-predictor model is reported as the selected regression result. Regression is separate from the satisfaction proxy and does **not** predict customer satisfaction.

## 5. MySQL Database and Verification
- Database: `telecom_user_analytics`
- Final table: `final_customer_satisfaction`
- Total records: **106,856**
- Unique customer IDs: **106,856**
- Duplicate customer IDs: **0**

Columns: `customer_id`, `engagement_score`, `experience_score`, `satisfaction_score`, `satisfaction_cluster`.

The final table was checked using record-count, distinct-customer, sample-row, and duplicate checks. A clean backup was verified before restoring one row per customer. The notebook import routine skips importing if the destination table is non-empty. The final export routine is read-only and verifies counts before creating `final_customer_satisfaction_mysql_verified.csv`.

Recommended SQL evidence: table structure (`DESCRIBE`), total and distinct counts, sample `SELECT ... LIMIT 10`, and duplicate check (`GROUP BY ... HAVING COUNT(*) > 1`) showing zero rows. Do not publish database credentials.

## 6. Dashboard and Repository
- **Live Streamlit Dashboard:** https://telecom-user-analytics-tellco.streamlit.app/
- **GitHub Repository:** https://github.com/sureshfoundation2050/Telecom-User-Analytics-Tellco

Dashboard sections: Executive Overview, User Overview, User Engagement, Experience Analytics, and Satisfaction Analysis.

## 7. Tools
Python, Jupyter Notebook, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, MySQL Server, MySQL Workbench, Streamlit, Git, and GitHub.

## 8. Final Submission Files
- `Telecom_User_Analytics_Final_Submission_READY.ipynb`
- `TellCo_Telecom_User_Analytics_Final_Submission_20_Slides_READY.pptx`
- `README_FINAL_TellCo_Telecom_User_Analytics.md`
- `final_customer_satisfaction.csv`
- `final_customer_satisfaction_mysql_verified.csv`
- MySQL evidence screenshots (table structure, counts, sample rows, zero-duplicate check)

## 9. Conclusion
The project provides a structured view of customer usage, engagement, and observed network experience. Segmentation can identify groups for further investigation and targeted service improvement. Before business or investment decisions, findings should be validated using customer surveys, complaints, churn history, financial metrics, and reconciled network/application measurements.
