from datetime import datetime
from pathlib import Path
import csv
import joblib
import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, status
from fastapi.security import OAuth2PasswordRequestForm

from api.auth import authenticate_staff, create_access_token, get_current_staff
from api.schemas import (
    DailyForecastItem,
    InventoryAnomalyRequest,
    InventoryAnomalyResponse,
    SalesForecastResponse,
    StudentOverdueRequest,
    StudentOverdueResponse,
    TokenResponse,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
AUDIT_LOG_PATH = ROOT_DIR / "data/processed/api_audit_log.csv"

app = FastAPI(
    title="AICIC Operations & Financial Intelligence API",
    description="JWT-secured ML decision-support backend for Business Centre reconciliation and Student Finance risk.",
    version="1.0.0",
)

# Load trained ML artifacts at startup
overdue_pipeline = joblib.load(MODELS_DIR / "overdue_classifier_pipeline.joblib")
iso_forest_pipeline = joblib.load(MODELS_DIR / "inventory_isolation_forest.joblib")
forecaster_bundle = joblib.load(MODELS_DIR / "sales_forecaster_prophet.joblib")
cluster_bundle = joblib.load(MODELS_DIR / "student_kmeans_cluster.joblib")


def write_audit_event(event_type: str, entity_id: str, detail: str) -> None:
    """Background task that logs API predictions and automated reminder triggers."""
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = AUDIT_LOG_PATH.exists()
    with open(AUDIT_LOG_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "EventType", "EntityID", "Detail"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), event_type, entity_id, detail])


@app.get("/", tags=["Health"])
def health_check():
    return {"status": "online", "service": "AICIC Intelligence API"}


@app.post("/token", response_model=TokenResponse, tags=["Authentication"])
def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    if not authenticate_staff(form_data.username, form_data.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect staff username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(subject=form_data.username)
    return TokenResponse(access_token=token)


@app.post("/predict_overdue", response_model=StudentOverdueResponse, tags=["Student Finance"])
def predict_overdue(
    payload: StudentOverdueRequest,
    background_tasks: BackgroundTasks,
    staff_user: str = Depends(get_current_staff),
):
    balance = max(0.0, payload.total_fee - payload.deposit_paid)
    deposit_ratio = payload.deposit_paid / payload.total_fee
    avg_installment = payload.deposit_paid / max(1, payload.installments_paid)

    features_df = pd.DataFrame([{
        "TotalFee": payload.total_fee,
        "DepositPaid": payload.deposit_paid,
        "Balance": balance,
        "InstallmentsPaid": payload.installments_paid,
        "PreviousOverdueCount": payload.previous_overdue_count,
        "DepositRatio": deposit_ratio,
        "DaysSinceLastPayment": payload.days_since_last_payment,
        "AvgInstallmentAmount": avg_installment,
        "Course": payload.course,
    }])

    overdue_prob = float(overdue_pipeline.predict_proba(features_df)[0][1])

    # Determine segment via K-Means model
    cluster_df = features_df[cluster_bundle["features"]]
    cluster_id = int(cluster_bundle["pipeline"].predict(cluster_df)[0])
    segment_name = cluster_bundle["persona_map"].get(cluster_id, "Standard Payer")

    if overdue_prob >= 0.65:
        risk_label = "High Risk"
        lab_rec = "Hold / Revoke Lab Access — Immediate Payment Required"
    elif overdue_prob >= 0.35:
        risk_label = "Moderate Risk"
        lab_rec = "Provisional Lab Access — Send 7-Day Installment Reminder"
    else:
        risk_label = "Low Risk"
        lab_rec = "Grant Full Lab Access"

    reminder_queued = overdue_prob >= 0.35
    if reminder_queued:
        background_tasks.add_task(
            write_audit_event,
            "FEE_REMINDER_QUEUED",
            payload.student_id,
            f"User={staff_user} | Student={payload.name} | Prob={overdue_prob:.2%} | Action={lab_rec}",
        )
    else:
        background_tasks.add_task(
            write_audit_event,
            "OVERDUE_CHECK",
            payload.student_id,
            f"User={staff_user} | Student={payload.name} | Prob={overdue_prob:.2%} | Cleared",
        )

    return StudentOverdueResponse(
        student_id=payload.student_id,
        name=payload.name,
        overdue_probability=round(overdue_prob, 4),
        risk_label=risk_label,
        payment_segment=segment_name,
        lab_access_recommendation=lab_rec,
        reminder_queued=reminder_queued,
    )


@app.post("/detect_anomaly", response_model=InventoryAnomalyResponse, tags=["Business Centre"])
def detect_anomaly(
    payload: InventoryAnomalyRequest,
    background_tasks: BackgroundTasks,
    staff_user: str = Depends(get_current_staff),
):
    unaccounted = payload.used_quantity - payload.recorded_service_quantity
    discrepancy_ratio = (
        payload.used_quantity / payload.recorded_service_quantity
        if payload.recorded_service_quantity > 0
        else 1.0
    )
    est_loss = round(max(0.0, unaccounted) * payload.unit_cost, 2)

    iso_df = pd.DataFrame([{
        "RecordedServiceQuantity": payload.recorded_service_quantity,
        "UsedQuantity": payload.used_quantity,
        "UnaccountedUsage": unaccounted,
        "DiscrepancyRatio": discrepancy_ratio,
        "CashRevenueRatio": payload.cash_revenue_ratio,
    }])

    pred = int(iso_forest_pipeline.predict(iso_df)[0])
    score = float(iso_forest_pipeline.decision_function(iso_df)[0])
    is_anomaly = pred == -1

    if is_anomaly:
        alert_msg = (
            f"ANOMALY FLAGGED: {unaccounted:.0f} unaccounted units "
            f"({discrepancy_ratio:.2f}x ratio, ~₦{est_loss:,.2f} loss). Audit printer counter & cash log."
        )
    else:
        alert_msg = "NORMAL USAGE: Stock depletion aligns within expected operational variance."

    background_tasks.add_task(
        write_audit_event,
        "INVENTORY_AUDIT",
        payload.date,
        f"User={staff_user} | Item={payload.item_name} | Anomaly={is_anomaly} | Score={score:.4f}",
    )

    return InventoryAnomalyResponse(
        date=payload.date,
        item_name=payload.item_name,
        is_anomaly=is_anomaly,
        anomaly_score=round(score, 4),
        unaccounted_usage=round(unaccounted, 2),
        discrepancy_ratio=round(discrepancy_ratio, 4),
        estimated_loss_naira=est_loss,
        alert_message=alert_msg,
    )


@app.get("/forecast_sales", response_model=SalesForecastResponse, tags=["Business Centre"])
def forecast_sales(
    days: int = Query(default=14, ge=1, le=60, description="Number of days to forecast"),
    staff_user: str = Depends(get_current_staff),
):
    model = forecaster_bundle["model"]
    origin_date = pd.Timestamp(forecaster_bundle["origin_date"])
    last_date = pd.Timestamp(forecaster_bundle["last_history_date"])
    feature_cols = forecaster_bundle["feature_cols"]
    resid_std = forecaster_bundle["resid_std"]

    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=days, freq="D")
    df_fut = pd.DataFrame({"ds": future_dates})
    df_fut["day_index"] = (df_fut["ds"] - origin_date).dt.days
    df_fut["dayofweek"] = df_fut["ds"].dt.dayofweek
    df_fut["is_weekend"] = (df_fut["dayofweek"] >= 5).astype(int)
    df_fut["is_sunday"] = (df_fut["dayofweek"] == 6).astype(int)
    df_fut["day_of_month"] = df_fut["ds"].dt.day
    df_fut["dow_sin"] = np.sin(2 * np.pi * df_fut["dayofweek"] / 7.0)
    df_fut["dow_cos"] = np.cos(2 * np.pi * df_fut["dayofweek"] / 7.0)

    preds = model.predict(df_fut[feature_cols])
    lowers = np.maximum(0.0, preds - 1.645 * resid_std)
    uppers = preds + 1.645 * resid_std

    items = []
    for dt, pred, low, high in zip(future_dates, preds, lowers, uppers):
        items.append(
            DailyForecastItem(
                date=dt.strftime("%Y-%m-%d"),
                day_name=dt.strftime("%A"),
                predicted_revenue=round(float(pred), 2),
                lower_bound=round(float(low), 2),
                upper_bound=round(float(high), 2),
            )
        )

    return SalesForecastResponse(
        horizon_days=days,
        total_predicted_revenue=round(float(np.sum(preds)), 2),
        forecasts=items,
    )