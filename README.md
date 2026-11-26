# AICIC Integrated Operations: Business Centre & Student Finance Intelligence System

An end-to-end Machine Learning and AI Engineering decision-support system built for **AICIC** to reconcile Business Centre POS receipts against daily physical consumable inventory, flag suspicious stock shrinkage, forecast short-term revenue demand, and predict student tuition defaults prior to due dates.

---

## System Architecture

```text
+-----------------------+       +-------------------------+       +-----------------------+
|   Data Layer (CSVs)   | ----> |  ML & Analytics Layer   | ----> |  Production Serving   |
| - transactions.csv    |       | - Random Forest Clf     |       | - FastAPI REST API    |
| - inventory_logs.csv  |       | - Isolation Forest      |       | - OAuth2 / JWT Auth   |
| - student_finance.csv |       | - Time-Series Regressor |       | - Pydantic Validation |
+-----------------------+       | - K-Means (k=3)         |       | - Streamlit 3-Tab UI  |
                                +-------------------------+       +-----------------------+