from typing import List
from pydantic import BaseModel, Field


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class StudentOverdueRequest(BaseModel):
    student_id: str = Field(default="STU-NEW", example="STU-002")
    name: str = Field(default="Student", example="Amina Bello")
    course: str = Field(..., example="Data Analytics")
    total_fee: float = Field(..., gt=0, example=120000.0)
    deposit_paid: float = Field(..., ge=0, example=40000.0)
    installments_paid: int = Field(..., ge=1, example=1)
    previous_overdue_count: int = Field(..., ge=0, example=2)
    days_since_last_payment: int = Field(..., ge=0, example=65)


class StudentOverdueResponse(BaseModel):
    student_id: str
    name: str
    overdue_probability: float
    risk_label: str
    payment_segment: str
    lab_access_recommendation: str
    reminder_queued: bool


class InventoryAnomalyRequest(BaseModel):
    date: str = Field(..., example="2026-11-26")
    item_name: str = Field(default="A4 Paper (Sheets)", example="A4 Paper (Sheets)")
    recorded_service_quantity: float = Field(..., ge=0, example=450.0)
    used_quantity: float = Field(..., ge=0, example=640.0)
    cash_revenue_ratio: float = Field(..., ge=0.0, le=1.0, example=0.88)
    unit_cost: float = Field(default=15.0, gt=0, example=15.0)


class InventoryAnomalyResponse(BaseModel):
    date: str
    item_name: str
    is_anomaly: bool
    anomaly_score: float
    unaccounted_usage: float
    discrepancy_ratio: float
    estimated_loss_naira: float
    alert_message: str


class DailyForecastItem(BaseModel):
    date: str
    day_name: str
    predicted_revenue: float
    lower_bound: float
    upper_bound: float


class SalesForecastResponse(BaseModel):
    horizon_days: int
    total_predicted_revenue: float
    forecasts: List[DailyForecastItem]