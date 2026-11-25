import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from faker import Faker

# Set seeds for full reproducibility
np.random.seed(42)
random.seed(42)
fake = Faker()
Faker.seed(42)

os.makedirs("data/raw", exist_ok=True)


def generate_business_centre_data(start_date="2026-07-01", num_days=150):
    """Generates transactions.csv and synchronized inventory_logs.csv."""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    dates = [start + timedelta(days=i) for i in range(num_days)]

    services = [
        {"name": "Printing (B&W)", "price": 50.0, "qty_range": (5, 120), "weight": 0.42},
        {"name": "Photocopying", "price": 30.0, "qty_range": (10, 200), "weight": 0.30},
        {"name": "Printing (Color)", "price": 150.0, "qty_range": (2, 40), "weight": 0.12},
        {"name": "Spiral Binding", "price": 500.0, "qty_range": (1, 6), "weight": 0.08},
        {"name": "Lamination", "price": 200.0, "qty_range": (1, 10), "weight": 0.08},
    ]
    service_names = [s["name"] for s in services]
    service_weights = [s["weight"] for s in services]
    service_map = {s["name"]: s for s in services}

    # Plant 11 anomaly days where high cash ratio aligns with paper/toner leakage
    anomaly_days = set(random.sample(range(10, num_days - 5), 11))

    transactions = []
    daily_recorded_usage = {}
    txn_counter = 1001

    for day_idx, current_date in enumerate(dates):
        date_str = current_date.strftime("%Y-%m-%d")
        weekday = current_date.weekday()  # 0=Mon ... 6=Sun

        if weekday < 5:
            n_txns = np.random.randint(26, 38)
        elif weekday == 5:
            n_txns = np.random.randint(14, 22)
        else:
            n_txns = np.random.randint(4, 9)

        is_anomaly_day = day_idx in anomaly_days
        cash_prob = 0.88 if is_anomaly_day else np.random.uniform(0.52, 0.72)

        paper_pages = 0
        bw_pages = 0
        bindings = 0
        laminations = 0

        for _ in range(n_txns):
            srv_name = np.random.choice(service_names, p=service_weights)
            srv = service_map[srv_name]
            qty = int(np.random.randint(srv["qty_range"][0], srv["qty_range"][1] + 1))
            unit_price = srv["price"]
            total_amount = round(qty * unit_price, 2)

            # Peak walk-in hours between 10:00 and 15:00
            hour = int(np.random.choice(
                range(8, 18),
                p=[0.06, 0.09, 0.14, 0.15, 0.14, 0.13, 0.11, 0.08, 0.06, 0.04]
            ))
            minute = np.random.randint(0, 60)
            second = np.random.randint(0, 60)
            time_str = f"{hour:02d}:{minute:02d}:{second:02d}"

            pay_method = "Cash" if np.random.rand() < cash_prob else "Transfer"

            if srv_name in ["Printing (B&W)", "Photocopying"]:
                paper_pages += qty
                bw_pages += qty
            elif srv_name == "Printing (Color)":
                paper_pages += qty
            elif srv_name == "Spiral Binding":
                bindings += qty
            elif srv_name == "Lamination":
                laminations += qty

            transactions.append({
                "TransactionID": f"TXN-{txn_counter}",
                "Date": date_str,
                "Time": time_str,
                "ServiceType": srv_name,
                "Quantity": qty,
                "UnitPrice": unit_price,
                "TotalAmount": total_amount,
                "PaymentMethod": pay_method,
            })
            txn_counter += 1

        daily_recorded_usage[date_str] = {
            "paper": paper_pages,
            "toner": max(1, int(round(bw_pages * 0.09))),
            "binding": bindings,
            "lamination": laminations,
            "is_anomaly": is_anomaly_day,
        }

    df_txn = pd.DataFrame(transactions)

    # Inject minor realistic data-quality issues for Phase 2 cleaning
    dirty_idx = np.random.choice(df_txn.index, size=45, replace=False)
    df_txn.loc[dirty_idx[:18], "PaymentMethod"] = "cash"
    df_txn.loc[dirty_idx[18:30], "PaymentMethod"] = "transfer"
    df_txn.loc[dirty_idx[30:38], "PaymentMethod"] = np.nan
    df_txn.loc[dirty_idx[38:42], "Quantity"] = -df_txn.loc[dirty_idx[38:42], "Quantity"]
    df_txn = pd.concat([df_txn, df_txn.sample(12, random_state=42)], ignore_index=True)

    # Build daily inventory_logs.csv (150 days x 4 items = 600 rows)
    items = [
        {"id": "ITM-01", "name": "A4 Paper (Sheets)", "stock": 5000, "reorder_pt": 1500, "restock": 5000, "cost": 15.0},
        {"id": "ITM-02", "name": "Black Toner (Grams)", "stock": 1000, "reorder_pt": 250, "restock": 1000, "cost": 120.0},
        {"id": "ITM-03", "name": "Binding Covers & Rings", "stock": 200, "reorder_pt": 40, "restock": 200, "cost": 150.0},
        {"id": "ITM-04", "name": "Lamination Pouches", "stock": 300, "reorder_pt": 60, "restock": 300, "cost": 80.0},
    ]

    inventory_rows = []
    for current_date in dates:
        date_str = current_date.strftime("%Y-%m-%d")
        rec = daily_recorded_usage[date_str]

        for item in items:
            if item["stock"] < item["reorder_pt"]:
                item["stock"] += item["restock"]

            starting_stock = item["stock"]

            if item["id"] == "ITM-01":
                base_used = rec["paper"]
                if rec["is_anomaly"]:
                    used_qty = int(round(base_used * np.random.uniform(1.38, 1.65)))
                else:
                    used_qty = int(round(base_used * np.random.uniform(1.01, 1.04)))
            elif item["id"] == "ITM-02":
                base_used = rec["toner"]
                mult = np.random.uniform(1.35, 1.60) if rec["is_anomaly"] else np.random.uniform(1.00, 1.05)
                used_qty = max(1, int(round(base_used * mult)))
            elif item["id"] == "ITM-03":
                used_qty = rec["binding"] + (1 if np.random.rand() < 0.08 else 0)
            else:
                used_qty = rec["lamination"] + (1 if np.random.rand() < 0.08 else 0)

            used_qty = min(used_qty, starting_stock)
            remaining_stock = starting_stock - used_qty
            item["stock"] = remaining_stock

            inventory_rows.append({
                "Date": date_str,
                "ItemID": item["id"],
                "ItemName": item["name"],
                "StartingStock": starting_stock,
                "UsedQuantity": used_qty,
                "RemainingStock": remaining_stock,
                "UnitCost": item["cost"],
            })

    df_inv = pd.DataFrame(inventory_rows)
    return df_txn, df_inv


def generate_student_finance_data(n_students=350, reference_date="2026-11-25"):
    """Generates student_finance.csv with 3 behavioral payment clusters."""
    ref_dt = datetime.strptime(reference_date, "%Y-%m-%d")

    first_names = [
        "Chinedu", "Amina", "Chukwudi", "Ngozi", "Oluwaseun", "Fatima", "Emeka",
        "Zainab", "Tunde", "Chioma", "Ibrahim", "Amarachi", "Babatunde", "Kemi",
        "Uchenna", "Halima", "Segun", "Ifunanya", "Musa", "Obianuju", "Femi",
        "Hauwa", "Kelechi", "Adaeze", "Yusuf", "Chidinma", "Damilola", "Sadiq"
    ]
    last_names = [
        "Okafor", "Bello", "Eze", "Nwosu", "Adeyemi", "Abubakar", "Okonkwo",
        "Suleiman", "Ogunleye", "Nnamdi", "Danjuma", "Obi", "Balogun", "Adebayo",
        "Ibe", "Garba", "Fashola", "Onyeka", "Umar", "Chukwu", "Ajayi", "Lawal"
    ]

    courses = {
        "AI & Machine Learning": 150000.0,
        "Data Analytics": 120000.0,
        "Web Development": 130000.0,
        "UI/UX Design": 100000.0,
    }
    course_list = list(courses.keys())

    # Include the 4 benchmark records from the project brief
    records = [
        {
            "StudentID": "STU-001", "Name": "Chinedu Okafor", "Course": "AI & Machine Learning",
            "TotalFee": 150000.0, "DepositPaid": 90000.0, "Balance": 60000.0,
            "DueDate": "2026-10-15", "LastPaymentDate": "2026-09-20",
            "InstallmentsPaid": 2, "PreviousOverdueCount": 0, "AccessEligible": "Yes"
        },
        {
            "StudentID": "STU-002", "Name": "Amina Bello", "Course": "Data Analytics",
            "TotalFee": 120000.0, "DepositPaid": 40000.0, "Balance": 80000.0,
            "DueDate": "2026-09-30", "LastPaymentDate": "2026-08-15",
            "InstallmentsPaid": 1, "PreviousOverdueCount": 2, "AccessEligible": "No"
        },
        {
            "StudentID": "STU-003", "Name": "Chukwudi Eze", "Course": "Web Development",
            "TotalFee": 130000.0, "DepositPaid": 130000.0, "Balance": 0.0,
            "DueDate": "2026-10-10", "LastPaymentDate": "2026-09-10",
            "InstallmentsPaid": 3, "PreviousOverdueCount": 0, "AccessEligible": "Yes"
        },
        {
            "StudentID": "STU-004", "Name": "Ngozi Nwosu", "Course": "UI/UX Design",
            "TotalFee": 100000.0, "DepositPaid": 30000.0, "Balance": 70000.0,
            "DueDate": "2026-09-25", "LastPaymentDate": "2026-08-05",
            "InstallmentsPaid": 1, "PreviousOverdueCount": 1, "AccessEligible": "No"
        },
    ]

    for idx in range(5, n_students + 1):
        name = f"{fake.random_element(first_names)} {fake.random_element(last_names)}"
        course = fake.random_element(course_list)
        total_fee = courses[course]

        # 3 natural student segments: Full Payers (35%), Steady Installments (40%), High-Risk (25%)
        segment = np.random.choice(["full", "steady", "high_risk"], p=[0.35, 0.40, 0.25])

        if segment == "full":
            deposit_paid = total_fee
            installments = int(np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2]))
            prev_overdue = 0
            due_offset = int(np.random.randint(-30, 45))
            last_pay_offset = int(np.random.randint(-75, -15))
        elif segment == "steady":
            ratio = np.random.choice([0.50, 0.60, 0.70, 0.75, 0.80])
            deposit_paid = round(total_fee * ratio, 2)
            installments = int(np.random.choice([2, 3]))
            prev_overdue = int(np.random.choice([0, 1], p=[0.85, 0.15]))
            due_offset = int(np.random.randint(5, 45))
            last_pay_offset = int(np.random.randint(-35, -3))
        else:
            ratio = np.random.choice([0.20, 0.25, 0.30, 0.35, 0.40])
            deposit_paid = round(total_fee * ratio, 2)
            installments = 1
            prev_overdue = int(np.random.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
            due_offset = int(np.random.randint(-55, -2))
            last_pay_offset = int(np.random.randint(-95, -40))

        balance = round(total_fee - deposit_paid, 2)
        due_date = (ref_dt + timedelta(days=due_offset)).strftime("%Y-%m-%d")
        last_pay_date = (ref_dt + timedelta(days=last_pay_offset)).strftime("%Y-%m-%d")

        is_overdue = (due_offset < 0) and (balance > 0)
        access_eligible = "No" if (is_overdue or (deposit_paid / total_fee) < 0.40) else "Yes"

        records.append({
            "StudentID": f"STU-{idx:03d}",
            "Name": name,
            "Course": course,
            "TotalFee": total_fee,
            "DepositPaid": deposit_paid,
            "Balance": balance,
            "DueDate": due_date,
            "LastPaymentDate": last_pay_date,
            "InstallmentsPaid": installments,
            "PreviousOverdueCount": prev_overdue,
            "AccessEligible": access_eligible,
        })

    df_stu = pd.DataFrame(records)
    # Inject minor formatting/missing flaws for Phase 2 cleaning
    df_stu.loc[14, "AccessEligible"] = "yes"
    df_stu.loc[29, "AccessEligible"] = "no"
    df_stu.loc[42, "Balance"] = np.nan

    return df_stu


if __name__ == "__main__":
    df_transactions, df_inventory = generate_business_centre_data()
    df_students = generate_student_finance_data()

    df_transactions.to_csv("data/raw/transactions.csv", index=False)
    df_inventory.to_csv("data/raw/inventory_logs.csv", index=False)
    df_students.to_csv("data/raw/student_finance.csv", index=False)

    print("Datasets generated successfully:")
    print(f" - data/raw/transactions.csv    : {df_transactions.shape[0]} rows, {df_transactions.shape[1]} cols")
    print(f" - data/raw/inventory_logs.csv  : {df_inventory.shape[0]} rows, {df_inventory.shape[1]} cols")
    print(f" - data/raw/student_finance.csv : {df_students.shape[0]} rows, {df_students.shape[1]} cols")