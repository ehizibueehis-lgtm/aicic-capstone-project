import os
from datetime import datetime
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_USER = os.getenv("API_USERNAME", "aicic_staff")
DEFAULT_PASS = os.getenv("API_PASSWORD", "aicic2026password")

ROOT_DIR = Path(__file__).resolve().parent.parent
TXN_PATH = ROOT_DIR / "data/processed/cleaned_transactions.csv"
MERGED_PATH = ROOT_DIR / "data/processed/merged_daily_operations.csv"
STU_PATH = ROOT_DIR / "data/processed/cleaned_student_finance.csv"
CHARTS_DIR = ROOT_DIR / "charts"

st.set_page_config(
    page_title="AICIC Operations & Financial Intelligence",
    page_icon="📊",
    layout="wide",
)

if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "staff_user" not in st.session_state:
    st.session_state.staff_user = None


def login_api(username: str, password: str) -> tuple[bool, str]:
    try:
        resp = requests.post(
            f"{API_BASE_URL}/token",
            data={"username": username, "password": password},
            timeout=5,
        )
        if resp.status_code == 200:
            st.session_state.access_token = resp.json()["access_token"]
            st.session_state.staff_user = username
            return True, "Authenticated"
        return False, resp.json().get("detail", "Invalid credentials")
    except requests.exceptions.ConnectionError:
        return False, "Cannot connect to FastAPI server. Ensure uvicorn is running on port 8000."


def auth_headers() -> dict:
    return {"Authorization": f"Bearer {st.session_state.access_token}"}


# --- Sidebar: Staff JWT Login & System Status ---
with st.sidebar:
    st.title("AICIC Staff Portal")
    st.caption("Integrated Operations & Finance System")
    st.divider()

    if st.session_state.access_token is None:
        st.subheader("Staff Sign-In (JWT)")
        with st.form("login_form"):
            user_input = st.text_input("Username", value=DEFAULT_USER)
            pass_input = st.text_input("Password", type="password", value=DEFAULT_PASS)
            submitted = st.form_submit_button("Sign In to API", use_container_width=True)
            if submitted:
                ok, msg = login_api(user_input, pass_input)
                if ok:
                    st.success("JWT token acquired.")
                    st.rerun()
                else:
                    st.error(msg)
    else:
        st.success(f"Logged in as: **{st.session_state.staff_user}**")
        st.caption("Bearer JWT token active")
        if st.button("Log Out", use_container_width=True):
            st.session_state.access_token = None
            st.session_state.staff_user = None
            st.rerun()

    st.divider()
    st.markdown("**Connected Endpoints:**")
    st.code("POST /token\nPOST /detect_anomaly\nPOST /predict_overdue\nGET  /forecast_sales", language="text")


st.title("AICIC Integrated Operations & Financial Intelligence System")

if st.session_state.access_token is None:
    st.info("Sign in via the left sidebar to unlock live ML predictions, anomaly audits, and forecasts.")
    st.stop()

# Load live CSV data stores
df_txn = pd.read_csv(TXN_PATH)
df_merged = pd.read_csv(MERGED_PATH)
df_stu = pd.read_csv(STU_PATH)

tab1, tab2, tab3 = st.tabs([
    "1. Business Centre POS & Inventory",
    "2. Student Finance & Lab Access",
    "3. Executive Analytics & Forecasts",
])

# ==============================================================================
# TAB 1: BUSINESS CENTRE POS & INVENTORY
# ==============================================================================
with tab1:
    st.subheader("Daily Walk-In POS & Consumables Reconciliation")

    col_pos, col_inv = st.columns(2)

    # Left: Record New POS Transaction
    with col_pos:
        st.markdown("#### Record Walk-In POS Receipt")
        service_prices = {
            "Printing (B&W)": 50.0,
            "Photocopying": 30.0,
            "Printing (Color)": 150.0,
            "Spiral Binding": 500.0,
            "Lamination": 200.0,
        }
        with st.form("pos_form"):
            srv_type = st.selectbox("Service Type", list(service_prices.keys()))
            qty = st.number_input("Quantity (Pages / Units)", min_value=1, max_value=5000, value=20)
            pay_method = st.radio("Payment Method", ["Cash", "Transfer"], horizontal=True)
            txn_date = st.date_input("Date", value=datetime(2026, 11, 26))
            submit_txn = st.form_submit_button("Save POS Transaction", use_container_width=True)

            if submit_txn:
                unit_price = service_prices[srv_type]
                total_amt = round(qty * unit_price, 2)
                new_id = f"TXN-{len(df_txn) + 1001}"
                now_dt = datetime.now()
                new_row = pd.DataFrame([{
                    "TransactionID": new_id,
                    "Date": txn_date.strftime("%Y-%m-%d"),
                    "Time": now_dt.strftime("%H:%M:%S"),
                    "ServiceType": srv_type,
                    "Quantity": int(qty),
                    "UnitPrice": unit_price,
                    "TotalAmount": total_amt,
                    "PaymentMethod": pay_method,
                }])
                df_txn = pd.concat([df_txn, new_row], ignore_index=True)
                df_txn.to_csv(TXN_PATH, index=False)
                st.success(f"Recorded {new_id}: {qty}x {srv_type} = ₦{total_amt:,.2f} ({pay_method})")

    # Right: Live Isolation Forest Anomaly Audit
    with col_inv:
        st.markdown("#### End-of-Day Stock Audit & Anomaly Detector")
        with st.form("anomaly_form"):
            audit_date = st.date_input("Audit Date", value=datetime(2026, 11, 26))
            item_name = st.selectbox(
                "Consumable Item",
                ["A4 Paper (Sheets)", "Black Toner (Grams)", "Binding Covers & Rings", "Lamination Pouches"],
            )
            recorded_qty = st.number_input("Recorded POS Service Quantity", min_value=0.0, value=450.0, step=10.0)
            physical_used = st.number_input("Actual Physical Stock Used", min_value=0.0, value=635.0, step=10.0)
            cash_ratio = st.slider("Daily Cash Revenue Share", min_value=0.0, max_value=1.0, value=0.88, step=0.02)
            unit_cost = st.number_input("Unit Replacement Cost (₦)", min_value=1.0, value=15.0)
            run_audit = st.form_submit_button("Run Isolation Forest Audit", use_container_width=True)

            if run_audit:
                payload = {
                    "date": audit_date.strftime("%Y-%m-%d"),
                    "item_name": item_name,
                    "recorded_service_quantity": recorded_qty,
                    "used_quantity": physical_used,
                    "cash_revenue_ratio": cash_ratio,
                    "unit_cost": unit_cost,
                }
                res = requests.post(f"{API_BASE_URL}/detect_anomaly", json=payload, headers=auth_headers(), timeout=5)
                if res.status_code == 200:
                    data = res.json()
                    if data["is_anomaly"]:
                        st.error(data["alert_message"])
                    else:
                        st.success(data["alert_message"])
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Discrepancy Ratio", f"{data['discrepancy_ratio']:.2f}x")
                    m2.metric("Unaccounted Units", f"{data['unaccounted_usage']:.0f}")
                    m3.metric("Anomaly Score", f"{data['anomaly_score']:.4f}")
                else:
                    st.error(f"API Error ({res.status_code}): {res.text}")

    st.divider()
    st.markdown("#### Latest Stock Levels & Historical Flagged Discrepancies")
    latest_date = df_merged["Date"].max()
    latest_stock = df_merged[df_merged["Date"] == latest_date][
        ["ItemID", "ItemName", "StartingStock", "UsedQuantity", "RemainingStock", "UnitCost"]
    ]
    st.caption(f"Latest Logged Stock Snapshot ({latest_date}):")
    st.dataframe(latest_stock, use_container_width=True, hide_index=True)

    high_disc = df_merged[(df_merged["ItemID"] == "ITM-01") & (df_merged["DiscrepancyRatio"] > 1.25)][
        ["Date", "RecordedServiceQuantity", "UsedQuantity", "UnaccountedUsage", "DiscrepancyRatio", "CashRevenueRatio", "EstimatedLossNaira"]
    ].sort_values("Date", ascending=False)
    st.caption(f"Historical High-Discrepancy A4 Paper Days ({len(high_disc)} flagged):")
    st.dataframe(high_disc, use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 2: STUDENT FINANCE & LAB ACCESS
# ==============================================================================
with tab2:
    st.subheader("Tuition Installment Ledger & Default Risk Scoring")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Enrolled Students", len(df_stu))
    k2.metric("Overdue Accounts", int(df_stu["Overdue"].sum()))
    k3.metric("Lab Access Eligible", int((df_stu["AccessEligible"] == "Yes").sum()))
    k4.metric("Total Outstanding Fees", f"₦{df_stu['Balance'].sum():,.0f}")

    st.divider()
    col_pay, col_risk = st.columns(2)

    # Left: Record Installment Payment
    with col_pay:
        st.markdown("#### Record Student Installment Payment")
        student_options = df_stu["StudentID"] + " — " + df_stu["Name"] + " (" + df_stu["Course"] + ")"
        selected_label = st.selectbox("Select Student", student_options)
        selected_id = selected_label.split(" — ")[0]
        stu_row = df_stu[df_stu["StudentID"] == selected_id].iloc[0]

        st.info(
            f"**Current Balance:** ₦{stu_row['Balance']:,.2f} | "
            f"**Deposit Ratio:** {stu_row['DepositRatio']:.0%} | "
            f"**Lab Access:** {stu_row['AccessEligible']}"
        )

        with st.form("installment_form"):
            pay_amount = st.number_input(
                "Installment Payment Amount (₦)",
                min_value=0.0,
                max_value=float(max(0.0, stu_row["Balance"])),
                value=float(min(20000.0, max(0.0, stu_row["Balance"]))),
                step=5000.0,
            )
            submit_pay = st.form_submit_button("Post Payment & Update Ledger", use_container_width=True)

            if submit_pay and pay_amount > 0:
                idx = df_stu[df_stu["StudentID"] == selected_id].index[0]
                new_deposit = round(float(df_stu.loc[idx, "DepositPaid"]) + pay_amount, 2)
                total_fee = float(df_stu.loc[idx, "TotalFee"])
                new_balance = round(max(0.0, total_fee - new_deposit), 2)
                new_inst = int(df_stu.loc[idx, "InstallmentsPaid"]) + 1
                new_ratio = round(new_deposit / total_fee, 4)

                df_stu.loc[idx, "DepositPaid"] = new_deposit
                df_stu.loc[idx, "Balance"] = new_balance
                df_stu.loc[idx, "InstallmentsPaid"] = new_inst
                df_stu.loc[idx, "DepositRatio"] = new_ratio
                df_stu.loc[idx, "DaysSinceLastPayment"] = 0
                df_stu.loc[idx, "AvgInstallmentAmount"] = round(new_deposit / new_inst, 2)
                if new_balance == 0 or new_ratio >= 0.50:
                    df_stu.loc[idx, "AccessEligible"] = "Yes"
                if new_balance == 0:
                    df_stu.loc[idx, "Overdue"] = 0

                df_stu.to_csv(STU_PATH, index=False)
                st.success(f"Updated {selected_id}: New Balance = ₦{new_balance:,.2f} | Lab Access = {df_stu.loc[idx, 'AccessEligible']}")
                st.rerun()

    # Right: Interactive ML Overdue Risk Predictor
    with col_risk:
        st.markdown("#### Interactive Overdue Risk & Lab-Access Evaluator")
        with st.form("overdue_predict_form"):
            p_course = st.selectbox(
                "Course",
                ["AI & Machine Learning", "Data Analytics", "Web Development", "UI/UX Design"],
                index=["AI & Machine Learning", "Data Analytics", "Web Development", "UI/UX Design"].index(stu_row["Course"]),
            )
            p_total = st.number_input("Total Tuition Fee (₦)", min_value=50000.0, value=float(stu_row["TotalFee"]), step=10000.0)
            p_deposit = st.number_input("Total Deposit Paid (₦)", min_value=0.0, value=float(stu_row["DepositPaid"]), step=5000.0)
            p_inst = st.number_input("Installments Paid", min_value=1, max_value=6, value=int(stu_row["InstallmentsPaid"]))
            p_prev_ovd = st.number_input("Previous Overdue Count", min_value=0, max_value=10, value=int(stu_row["PreviousOverdueCount"]))
            p_days_last = st.number_input("Days Since Last Payment", min_value=0, max_value=365, value=int(stu_row["DaysSinceLastPayment"]))
            predict_btn = st.form_submit_button("Predict Overdue Risk via FastAPI", use_container_width=True)

            if predict_btn:
                req_payload = {
                    "student_id": selected_id,
                    "name": stu_row["Name"],
                    "course": p_course,
                    "total_fee": p_total,
                    "deposit_paid": p_deposit,
                    "installments_paid": p_inst,
                    "previous_overdue_count": p_prev_ovd,
                    "days_since_last_payment": p_days_last,
                }
                res = requests.post(f"{API_BASE_URL}/predict_overdue", json=req_payload, headers=auth_headers(), timeout=5)
                if res.status_code == 200:
                    pred = res.json()
                    r1, r2 = st.columns(2)
                    r1.metric("Overdue Probability", f"{pred['overdue_probability']:.1%}")
                    r2.metric("Risk Classification", pred["risk_label"])
                    st.write(f"**Behavioral Cluster:** {pred['payment_segment']}")
                    st.write(f"**Lab Access Action:** {pred['lab_access_recommendation']}")
                    if pred["reminder_queued"]:
                        st.warning("Automated fee reminder logged via FastAPI BackgroundTasks.")
                else:
                    st.error(f"API Error ({res.status_code}): {res.text}")

    st.divider()
    st.markdown("#### Searchable Student Finance Ledger")
    search_q = st.text_input("Filter by Student ID, Name, or Course", placeholder="e.g., Amina or Data Analytics")
    filtered_stu = df_stu.copy()
    if search_q:
        mask = (
            filtered_stu["StudentID"].str.contains(search_q, case=False, na=False)
            | filtered_stu["Name"].str.contains(search_q, case=False, na=False)
            | filtered_stu["Course"].str.contains(search_q, case=False, na=False)
        )
        filtered_stu = filtered_stu[mask]

    st.dataframe(
        filtered_stu[
            ["StudentID", "Name", "Course", "TotalFee", "DepositPaid", "Balance", "DepositRatio", "PreviousOverdueCount", "AccessEligible"]
        ],
        use_container_width=True,
        hide_index=True,
    )


# ==============================================================================
# TAB 3: EXECUTIVE ANALYTICS & FORECASTS
# ==============================================================================
with tab3:
    st.subheader("Revenue Demand Forecasting & Model Explainability")

    horizon = st.slider("Select Forecast Horizon (Days)", min_value=7, max_value=30, value=14)
    fc_res = requests.get(f"{API_BASE_URL}/forecast_sales", params={"days": horizon}, headers=auth_headers(), timeout=5)

    if fc_res.status_code == 200:
        fc_data = fc_res.json()
        fc_df = pd.DataFrame(fc_data["forecasts"])

        st.metric(
            f"Projected {horizon}-Day Business Centre Revenue",
            f"₦{fc_data['total_predicted_revenue']:,.2f}",
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fc_df["date"], y=fc_df["upper_bound"],
            mode="lines", line=dict(width=0), showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=fc_df["date"], y=fc_df["lower_bound"],
            mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(217, 95, 2, 0.18)", name="90% Confidence Band"
        ))
        fig.add_trace(go.Scatter(
            x=fc_df["date"], y=fc_df["predicted_revenue"],
            mode="lines+markers", name="Predicted Daily Revenue (₦)",
            line=dict(color="#d95f02", width=3)
        ))
        fig.update_layout(
            title=f"Next {horizon}-Day Business Centre Revenue Forecast",
            xaxis_title="Date",
            yaxis_title="Predicted Revenue (₦)",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("View Daily Forecast Breakdown Table"):
            st.dataframe(fc_df, use_container_width=True, hide_index=True)
    else:
        st.error("Unable to fetch forecast from FastAPI.")

    st.divider()
    st.markdown("#### Model Explainability & Customer Segmentation Insights")

    def show_chart_if_exists(filename: str, caption: str):
        path = CHARTS_DIR / filename
        if path.exists():
            st.image(str(path), caption=caption)
        else:
            st.warning(f"Chart not found: `{filename}`.")

    c1, c2 = st.columns(2)
    with c1:
        show_chart_if_exists("overdue_feature_importance.png", "Overdue Risk Drivers (Random Forest & Logistic Regression)")
    with c2:
        show_chart_if_exists("student_clusters.png", "K-Means Student Payment Segmentation (k = 3)")

    c3, c4 = st.columns(2)
    with c3:
        show_chart_if_exists("inventory_discrepancy_anomalies.png", "A4 Paper Physical Stock vs. POS Recorded Sales")
    with c4:
        show_chart_if_exists("cash_ratio_vs_discrepancy.png", "Cash Concentration vs. Discrepancy Ratio")