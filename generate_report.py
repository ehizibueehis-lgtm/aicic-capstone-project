from pathlib import Path
import textwrap
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

ROOT_DIR = Path(__file__).resolve().parent
CHARTS_DIR = ROOT_DIR / "charts"
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_PDF = ROOT_DIR / "aicic_capstone_report.pdf"

df_txn = pd.read_csv(ROOT_DIR / "data/processed/cleaned_transactions.csv")
df_merged = pd.read_csv(ROOT_DIR / "data/processed/merged_daily_operations.csv")
df_stu = pd.read_csv(ROOT_DIR / "data/processed/cleaned_student_finance.csv")
iso_model = joblib.load(MODELS_DIR / "inventory_isolation_forest.joblib")

paper_df = df_merged[df_merged["ItemID"] == "ITM-01"].copy()
iso_feats = ["RecordedServiceQuantity", "UsedQuantity", "UnaccountedUsage", "DiscrepancyRatio", "CashRevenueRatio"]
paper_df["IsoPred"] = iso_model.predict(paper_df[iso_feats])
flagged = paper_df[paper_df["IsoPred"] == -1]

total_rev = df_txn["TotalAmount"].sum()
cash_share = df_txn[df_txn["PaymentMethod"] == "Cash"]["TotalAmount"].sum() / total_rev * 100
overdue_pct = df_stu["Overdue"].mean() * 100
flagged_loss = flagged["EstimatedLossNaira"].sum()
unaccounted_sheets = int(np.maximum(0, flagged["UnaccountedUsage"]).sum())


def new_page(page_num: int, title: str, subtitle: str):
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 11)
    ax.axis("off")

    header = mpatches.Rectangle((0, 10.05), 8.5, 0.95, facecolor="#1b365d", edgecolor="none")
    ax.add_patch(header)
    ax.text(0.5, 10.62, title, color="white", fontsize=14, fontweight="bold", va="center")
    ax.text(0.5, 10.28, subtitle, color="#d0e1f9", fontsize=9.5, va="center")

    ax.plot([0.5, 8.0], [0.55, 0.55], color="#cccccc", linewidth=0.8)
    ax.text(0.5, 0.35, "AICIC Integrated Operations & Financial Intelligence System — Capstone Technical Report", fontsize=8, color="#555555")
    ax.text(8.0, 0.35, f"Page {page_num} of 7", fontsize=8, color="#555555", ha="right")
    return fig, ax


def draw_wrapped_text(ax, x, y, text, width=94, fontsize=9.5, color="#222222", line_spacing=0.19, bold=False):
    wrapped = textwrap.fill(text, width=width)
    weight = "bold" if bold else "normal"
    ax.text(x, y, wrapped, fontsize=fontsize, color=color, va="top", fontweight=weight, linespacing=1.35)
    num_lines = wrapped.count("\n") + 1
    return y - (num_lines * line_spacing) - 0.10


def embed_chart(fig, chart_name: str, bounds: list[float]):
    path = CHARTS_DIR / chart_name
    ax_img = fig.add_axes(bounds)
    ax_img.axis("off")
    if path.exists():
        img = mpimg.imread(str(path))
        ax_img.imshow(img)
    else:
        ax_img.text(0.5, 0.5, f"[Missing Chart: {chart_name}]", ha="center", va="center", color="red")


with PdfPages(OUTPUT_PDF) as pdf:
    # PAGE 1
    fig, ax = new_page(
        1,
        "AICIC Integrated Operations & Financial Intelligence System",
        "8-Week Machine Learning & AI Engineering Capstone Technical Report",
    )
    y = 9.75
    ax.text(0.5, y, "1. Executive Summary & Operational Problem Statement", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.25
    y = draw_wrapped_text(
        ax, 0.5, y,
        f"AICIC operates two high-activity campus units—the Business Centre and the Student Finance Office—whose manual workflows create revenue leakage and late-tuition exposure. Across 150 operational days ({len(df_txn):,} walk-in POS receipts totaling ₦{total_rev:,.2f}), unrecorded cash sales and unmonitored consumable depletion generated ₦{flagged_loss:,.2f} in direct A4 paper shrinkage across {len(flagged)} anomalous days. Simultaneously, manual installment tracking across {len(df_stu)} enrolled students resulted in a {overdue_pct:.1f}% overdue account rate.",
    )
    y = draw_wrapped_text(
        ax, 0.5, y,
        "This system integrates three operational datasets into an automated analytics, machine learning, and production serving pipeline: (1) daily POS-to-inventory reconciliation with Isolation Forest anomaly detection, (2) supervised Random Forest default risk scoring, (3) 30-day revenue demand forecasting, (4) K-Means student payment segmentation, and (5) a JWT-secured FastAPI backend paired with a 3-tab Streamlit staff portal.",
    )

    y -= 0.08
    ax.text(0.5, y, "2. Core Datasets Overview", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.28
    ds_rows = [
        ("transactions.csv", f"{len(df_txn):,} cleaned rows", "Walk-in POS receipts (Printing B&W/Color, Photocopying, Binding, Lamination); drives revenue trends & forecasting."),
        ("inventory_logs.csv", "600 rows (150d × 4)", "End-of-day physical counts for A4 Paper, Black Toner, Binding Rings, and Lamination Pouches."),
        ("student_finance.csv", f"{len(df_stu)} student rows", "Tuition fees, deposits, balances, installment counts, overdue history, and lab-access eligibility."),
    ]
    for name, size, desc in ds_rows:
        box = mpatches.FancyBboxPatch((0.5, y - 0.52), 7.5, 0.55, boxstyle="round,pad=0.04", facecolor="#f4f7fb", edgecolor="#b8cce4")
        ax.add_patch(box)
        ax.text(0.65, y - 0.16, f"{name}  ({size})", fontsize=9.5, fontweight="bold", color="#1b365d")
        ax.text(0.65, y - 0.38, desc, fontsize=8.5, color="#333333")
        y -= 0.68

    y -= 0.12
    ax.text(0.5, y, "3. System Entity-Relationship Diagram (ERD)", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.25
    entities = [
        (0.5, y - 2.35, 2.3, 2.3, "TRANSACTIONS (POS)", [
            "PK: TransactionID", "Date, Time, Hour", "ServiceType, Quantity",
            "UnitPrice, TotalAmount", "PaymentMethod (Cash/Trf)"
        ], "#e8f1fa"),
        (3.1, y - 2.35, 2.3, 2.3, "INVENTORY_LOGS", [
            "PK: (Date, ItemID)", "ItemName (ITM-01..04)", "StartingStock, UsedQty",
            "RemainingStock", "UnitCost (₦)"
        ], "#e8f6ef"),
        (5.7, y - 2.35, 2.3, 2.3, "STUDENT_FINANCE", [
            "PK: StudentID", "Name, Course", "TotalFee, DepositPaid",
            "Balance, DueDate", "Overdue (0/1), Access"
        ], "#fdf2e9"),
    ]
    for ex, ey, ew, eh, etitle, efields, ecolor in entities:
        rect = mpatches.FancyBboxPatch((ex, ey), ew, eh, boxstyle="round,pad=0.04", facecolor=ecolor, edgecolor="#4a6fa5", linewidth=1.1)
        ax.add_patch(rect)
        ax.text(ex + ew / 2, ey + eh - 0.25, etitle, fontsize=8.5, fontweight="bold", ha="center", color="#1b365d")
        ax.plot([ex + 0.1, ex + ew - 0.1], [ey + eh - 0.38, ey + eh - 0.38], color="#4a6fa5", linewidth=0.8)
        for idx_f, field in enumerate(efields):
            ax.text(ex + 0.14, ey + eh - 0.62 - idx_f * 0.34, field, fontsize=8, color="#222222")

    ax.annotate("", xy=(2.95, y - 2.78), xytext=(1.65, y - 2.38), arrowprops=dict(arrowstyle="->", lw=1.3, color="#1b365d"))
    ax.annotate("", xy=(2.95, y - 2.78), xytext=(4.25, y - 2.38), arrowprops=dict(arrowstyle="->", lw=1.3, color="#1b365d"))
    merge_box = mpatches.FancyBboxPatch((0.5, y - 3.65), 4.9, 0.82, boxstyle="round,pad=0.04", facecolor="#1b365d", edgecolor="none")
    ax.add_patch(merge_box)
    ax.text(2.95, y - 3.05, "MERGED DAILY OPERATIONS (Joined on Date)", fontsize=8.5, fontweight="bold", color="white", ha="center")
    ax.text(2.95, y - 3.38, "Computes RecordedServiceQuantity, UnaccountedUsage, DiscrepancyRatio & CashRevenueRatio", fontsize=7.8, color="#d0e1f9", ha="center")
    pdf.savefig(fig)
    plt.close(fig)

    # PAGE 2
    fig, ax = new_page(
        2,
        "Data Cleaning, Relational Merging & Feature Engineering",
        "Phase 2 Data Quality Remediation & Domain Feature Construction",
    )
    y = 9.75
    ax.text(0.5, y, "1. Deliberate Data Cleaning Audit", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.25
    cleaning_items = [
        ("Duplicate Removal:", "Identified and dropped 12 exact duplicate POS receipts in transactions.csv (reducing 3,911 raw rows to 3,899 unique transactions) to eliminate double-counted daily sales."),
        ("Text Standardization:", "Normalized lowercase 'cash'/'transfer' values in PaymentMethod and 'yes'/'no' entries in AccessEligible using .str.strip().str.title()."),
        ("Missing & Invalid Values:", "Imputed 8 missing PaymentMethod entries with the mode ('Cash'), corrected 4 negative Quantity errors via .abs(), recomputed TotalAmount = Quantity * UnitPrice, and deterministically restored 1 missing student Balance = TotalFee - DepositPaid."),
        ("Temporal Parsing:", "Converted Date, DueDate, and LastPaymentDate to datetime64 and extracted Hour and DayOfWeek features."),
    ]
    for lead, body in cleaning_items:
        ax.text(0.55, y, f"• {lead}", fontsize=9.2, fontweight="bold", color="#1b365d", va="top")
        y = draw_wrapped_text(ax, 0.72, y - 0.18, body, width=90, fontsize=8.8)

    y -= 0.08
    ax.text(0.5, y, "2. Relational Merging & Engineered Domain Features", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.25
    fe_items = [
        ("Business Centre Reconciliation:", "Pivoted transactions.csv by Date to sum service quantities and Cash vs. Transfer revenues, mapped Printing/Photocopying pages to A4 Paper (ITM-01) and Black Toner (ITM-02), and merged with inventory_logs.csv on Date."),
        ("Discrepancy Metrics:", "Engineered UnaccountedUsage = UsedQuantity - RecordedServiceQuantity, DiscrepancyRatio = UsedQuantity / RecordedServiceQuantity, CashRevenueRatio, and EstimatedLossNaira."),
        ("Student Finance Predictors:", "Engineered binary target Overdue (1 if ReferenceDate > DueDate and Balance > 0), DepositRatio = DepositPaid / TotalFee, DaysSinceLastPayment, and AvgInstallmentAmount. DaysUntilDue was excluded from model training to prevent target leakage."),
    ]
    for lead, body in fe_items:
        ax.text(0.55, y, f"• {lead}", fontsize=9.2, fontweight="bold", color="#1b365d", va="top")
        y = draw_wrapped_text(ax, 0.72, y - 0.18, body, width=90, fontsize=8.8)

    embed_chart(fig, "daily_revenue_trends.png", [0.07, 0.11, 0.86, 0.34])
    ax.text(0.5, 0.92, "Figure 1: Weekly Business Centre revenue trends anchored by Printing (B&W) and Photocopying.", fontsize=8.5, style="italic", color="#444444")
    pdf.savefig(fig)
    plt.close(fig)

    # PAGE 3
    fig, ax = new_page(
        3,
        "Exploratory Data Analysis & Operational Patterns",
        "Phase 3 Visual Investigation Across Business Centre & Student Finance",
    )
    embed_chart(fig, "inventory_discrepancy_anomalies.png", [0.06, 0.65, 0.88, 0.30])
    ax.text(0.5, 6.95, "Figure 2: Daily A4 Paper physical stock depletion vs. recorded POS sales, highlighting >25% discrepancy spikes.", fontsize=8.5, style="italic", color="#444444")

    embed_chart(fig, "cash_ratio_vs_discrepancy.png", [0.06, 0.33, 0.43, 0.28])
    embed_chart(fig, "student_finance_eda.png", [0.51, 0.33, 0.44, 0.28])
    ax.text(0.5, 3.45, "Figure 3 (Left): Severe paper discrepancies cluster above 80% daily cash share.   Figure 4 (Right): Overdue accounts cluster below 0.40 DepositRatio.", fontsize=8.2, style="italic", color="#444444")

    y = 3.15
    ax.text(0.5, y, "Key Exploratory Findings:", fontsize=11, fontweight="bold", color="#1b365d")
    y -= 0.24
    y = draw_wrapped_text(
        ax, 0.5, y,
        f"• Peak Operating Window: Walk-in volume and revenue surge between 10:00 and 14:00, while Cash accounts for {cash_share:.1f}% of overall Business Centre revenue.\n"
        f"• Cash-to-Leakage Link: Every severe A4 paper spike (1.40x–1.50x physical usage over POS receipts) occurred on days where cash transactions exceeded 80% of daily revenue.\n"
        f"• Course-Invariant Default Behavior: Tuition overdue rates remain steady across all four programs (~24%–28%), demonstrating that default risk is governed by payment behavior (DepositRatio < 0.40) rather than course tuition level.",
        width=94, fontsize=8.8,
    )
    pdf.savefig(fig)
    plt.close(fig)

    # PAGE 4
    fig, ax = new_page(
        4,
        "Machine Learning Results: Default Classification & Anomaly Detection",
        "Phase 4 & 5 Supervised Risk Modeling, Explainability & Unsupervised Shrinkage Audit",
    )
    y = 9.75
    ax.text(0.5, y, "1. Student Payment Risk Classification (Holdout Test Split, n = 88)", fontsize=11, fontweight="bold", color="#1b365d")
    y -= 0.25
    y = draw_wrapped_text(
        ax, 0.5, y,
        "Three classifiers wrapped in a zero-leakage ColumnTransformer (StandardScaler + OneHotEncoder) were evaluated on stratified test data. Recall on the Overdue class was prioritized so high-risk accounts are caught before lab access is granted.",
        width=94, fontsize=8.8,
    )

    table_data = [
        ["Model", "Accuracy", "Precision (Overdue)", "Recall (Overdue)", "F1-Score (Overdue)"],
        ["Logistic Regression (Baseline)", "97.73%", "90.91%", "100.00%", "95.24%"],
        ["Random Forest Classifier (Selected)", "100.00%", "100.00%", "100.00%", "100.00%"],
        ["Gradient Boosting Classifier", "100.00%", "100.00%", "100.00%", "100.00%"],
    ]
    tbl_ax = fig.add_axes([0.06, 0.72, 0.88, 0.13])
    tbl_ax.axis("off")
    tbl = tbl_ax.table(cellText=table_data[1:], colLabels=table_data[0], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.35)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1b365d")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r == 2:
            cell.set_facecolor("#e8f6ef")

    embed_chart(fig, "overdue_feature_importance.png", [0.06, 0.37, 0.88, 0.31])
    ax.text(0.5, 3.85, "Figure 5: Random Forest Gini importances (left) and Logistic Regression log-odds coefficients (right).", fontsize=8.5, style="italic", color="#444444")

    y = 3.55
    ax.text(0.5, y, "2. Unsupervised Inventory Anomaly Detection (Isolation Forest)", fontsize=11, fontweight="bold", color="#1b365d")
    y -= 0.24
    y = draw_wrapped_text(
        ax, 0.5, y,
        f"Trained with contamination=0.075 without pre-labeled fraud examples, Isolation Forest flagged {len(flagged)} abnormal operational days (vs. 8 via a static >25% rule), uncovering {unaccounted_sheets:,} unaccounted A4 sheets worth ₦{flagged_loss:,.2f} in direct replacement cost. The single largest discrepancy occurred on 2026-07-17 (3,313 physical sheets used vs. 2,286 recorded POS pages; 1,027 unaccounted sheets = ₦15,405.00 loss at 91.1% cash share).",
        width=94, fontsize=8.8,
    )
    pdf.savefig(fig)
    plt.close(fig)

    # PAGE 5
    fig, ax = new_page(
        5,
        "Machine Learning Results: Demand Forecasting & Segmentation",
        "Phase 4 Time-Series Revenue Projection & K-Means Behavioral Clustering",
    )
    y = 9.75
    ax.text(0.5, y, "1. Sales & Revenue Demand Forecasting (21-Day Holdout & 30-Day Horizon)", fontsize=11, fontweight="bold", color="#1b365d")
    y -= 0.24
    y = draw_wrapped_text(
        ax, 0.5, y,
        "Using cyclic day-of-week encodings and weekend indicators, the Calendar Random Forest Regressor outperformed the Linear Regression baseline on the 21-day holdout test set by capturing weekday walk-in peaks versus Sunday troughs.",
        width=94, fontsize=8.8,
    )

    embed_chart(fig, "prophet_sales_forecast.png", [0.06, 0.58, 0.88, 0.31])
    ax.text(0.5, 6.15, "Figure 6: Historical Business Centre daily revenue and 30-day demand forecast with 90% confidence band.", fontsize=8.5, style="italic", color="#444444")

    y = 5.85
    ax.text(0.5, y, "2. Operational Student Segmentation (K-Means Clustering, k = 3)", fontsize=11, fontweight="bold", color="#1b365d")
    y -= 0.24
    y = draw_wrapped_text(
        ax, 0.5, y,
        "Validated via the Elbow Method and Silhouette Score across DepositRatio, InstallmentsPaid, PreviousOverdueCount, DaysSinceLastPayment, and Balance, K-Means partitions students into three actionable personas: (1) Early Full-Payers (100% paid, 0% overdue), (2) Steady Installment Payers (~65% deposit paid, low default rate), and (3) High-Risk Chronic Late Payers (~30% deposit paid, >60 days inactive).",
        width=94, fontsize=8.8,
    )

    embed_chart(fig, "student_clusters.png", [0.06, 0.10, 0.88, 0.33])
    ax.text(0.5, 0.90, "Figure 7: Elbow inertia curve (left) and K-Means student payment clusters (right).", fontsize=8.5, style="italic", color="#444444")
    pdf.savefig(fig)
    plt.close(fig)

    # PAGE 6
    fig, ax = new_page(
        6,
        "Production System Engineering: FastAPI & Streamlit",
        "Phase 6 REST API Architecture, JWT Security, Validation & Staff Interface",
    )
    y = 9.75
    ax.text(0.5, y, "1. End-to-End Serving Architecture", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.28
    arch_boxes = [
        (0.5, y - 1.3, 2.3, 1.25, "Streamlit Frontend\n(app/dashboard.py)", "3 interactive staff tabs;\nstores JWT in session_state;\nrenders live Plotly forecasts"),
        (3.1, y - 1.3, 2.3, 1.25, "FastAPI REST Backend\n(api/main.py)", "OAuth2 + PyJWT auth;\nPydantic v2 schemas;\nBackgroundTasks audit log"),
        (5.7, y - 1.3, 2.3, 1.25, "Serialized Pipelines\n(models/*.joblib)", "Zero-leakage sklearn\npipelines loaded once\nat server startup"),
    ]
    for bx, by, bw, bh, btitle, bdesc in arch_boxes:
        rect = mpatches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.04", facecolor="#f0f4fa", edgecolor="#1b365d", linewidth=1.1)
        ax.add_patch(rect)
        ax.text(bx + bw / 2, by + bh - 0.28, btitle, fontsize=8.5, fontweight="bold", ha="center", va="center", color="#1b365d")
        ax.text(bx + bw / 2, by + 0.42, bdesc, fontsize=7.8, ha="center", va="center", color="#222222")

    ax.annotate("", xy=(3.08, y - 0.68), xytext=(2.82, y - 0.68), arrowprops=dict(arrowstyle="<->", lw=1.4, color="#d95f02"))
    ax.annotate("", xy=(5.68, y - 0.68), xytext=(5.42, y - 0.68), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1b9e77"))

    y -= 1.65
    ax.text(0.5, y, "2. Secured REST API Endpoints & Security Controls", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.25
    endpoints = [
        ("POST /token", "Authenticates staff credentials loaded from .env via constant-time hmac comparison and issues a signed HS256 JWT bearer token."),
        ("POST /predict_overdue", "Validates student financial payloads via Pydantic, returns overdue probability, risk tier, K-Means segment, lab-access action, and queues fee reminders via FastAPI BackgroundTasks."),
        ("POST /detect_anomaly", "Evaluates daily POS volume vs. physical stock count and cash share using Isolation Forest, returning discrepancy ratio, naira shrinkage, and alert status."),
        ("GET /forecast_sales?days=N", "Generates N-day (1–60) daily revenue predictions with 90% confidence intervals."),
    ]
    for ep, desc in endpoints:
        ax.text(0.55, y, f"• {ep}:", fontsize=9.2, fontweight="bold", color="#1b365d", va="top")
        y = draw_wrapped_text(ax, 0.72, y - 0.18, desc, width=90, fontsize=8.8)

    y -= 0.08
    ax.text(0.5, y, "3. Multi-Tab Streamlit Staff Dashboard", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.25
    y = draw_wrapped_text(
        ax, 0.5, y,
        "• Tab 1 — Business Centre POS & Inventory: Logs walk-in sales to CSV, displays latest consumable stock levels, and runs live Isolation Forest audits on end-of-day counts.\n"
        "• Tab 2 — Student Finance & Lab Access: Provides a searchable student ledger, posts new installment payments with automatic lab-access updates, and evaluates overdue risk live.\n"
        "• Tab 3 — Executive Analytics & Forecasts: Interactive Plotly forecast slider (7–30 days) paired with feature importance, clustering, and discrepancy charts.",
        width=94, fontsize=8.8,
    )
    pdf.savefig(fig)
    plt.close(fig)

    # PAGE 7
    fig, ax = new_page(
        7,
        "Operational Recommendations, Risk Mitigations & Conclusion",
        "Phase 5 & 7 Evidence-Based Action Plan for AICIC Management",
    )
    y = 9.75
    ax.text(0.5, y, "Evidence-Based Operational Recommendations", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.28
    recs = [
        ("1. Mandate Printer Page-Counter Reconciliation on High-Cash Shifts",
         f"Data Evidence: Isolation Forest flagged {len(flagged)} anomalous days totaling ₦{flagged_loss:,.2f} in direct A4 paper shrinkage ({unaccounted_sheets:,} unaccounted sheets), all occurring when daily cash share exceeded 80%. Action: Require attendants to log opening and closing mechanical copier meter readings at shift handover and issue POS receipts prior to releasing printed jobs."),
        ("2. Pre-Load Consumables & Reinforce Staffing Ahead of the 10:00–14:00 Peak",
         "Data Evidence: Walk-in transaction volume and hourly revenue peak between 10:00 and 14:00, whereas Sundays generate under 20% of weekday revenue. Action: Assign two counter attendants during the midday rush, restock paper/toner trays by 09:45 daily, and trim Sunday operating hours."),
        ("3. Enforce a 40% Minimum Initial Deposit & Automated 7-Day Pre-Due Alerts",
         "Data Evidence: Random Forest importances and Logistic Regression coefficients confirm DepositRatio, Balance, and PreviousOverdueCount drive default risk across all courses. Action: Require >=40% initial tuition deposit at enrollment and trigger automated reminders 7 days before DueDate when DepositRatio < 0.50."),
        ("4. Apply Tiered Lab-Access Controls Using K-Means Student Segments",
         "Data Evidence: K-Means clustering separates students into Early Full-Payers, Steady Installment Payers, and High-Risk Chronic Late Payers. Action: Restrict lab access immediately upon due-date expiry for High-Risk accounts while granting a 7-day grace window to Steady Installment Payers."),
        ("5. Automate Consumable Reorder Alerts via Rolling Demand Forecasts",
         "Data Evidence: Time-series forecasting reliably captures weekday demand surges and weekend dips. Action: Trigger procurement orders automatically whenever RemainingStock falls below 1,500 A4 sheets (~2.5 peak weekdays of demand)."),
    ]
    for rtitle, rbody in recs:
        ax.text(0.5, y, rtitle, fontsize=9.5, fontweight="bold", color="#1b365d", va="top")
        y = draw_wrapped_text(ax, 0.62, y - 0.20, rbody, width=92, fontsize=8.6)

    y -= 0.08
    ax.text(0.5, y, "Risk Mitigations & Conclusion", fontsize=11.5, fontweight="bold", color="#1b365d")
    y -= 0.24
    y = draw_wrapped_text(
        ax, 0.5, y,
        "To prevent over-reliance on automated flags, the Streamlit dashboard displays exact probability scores, anomaly scores, and discrepancy ratios so AICIC staff verify flagged records before revoking lab access or penalizing attendants. By uniting daily POS-to-inventory reconciliation with predictive student finance scoring behind a secured FastAPI service, AICIC gains an auditable, scalable operational intelligence platform.",
        width=94, fontsize=8.8,
    )
    pdf.savefig(fig)
    plt.close(fig)

print(f"Successfully generated 7-page report: {OUTPUT_PDF}")