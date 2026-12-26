import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

from part_a_ingest import ingest
from schema_check import SCHEMA, validate_record

MISS = {"", "NA", "null", "None"}
COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
        "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
        "signup_date_invalid"]

os.makedirs("outputs", exist_ok=True)
os.makedirs("data/clean", exist_ok=True)
plans = pd.read_csv("data/plans.csv")
raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)

# ---------- audit ----------
def miss(col):
    return int(raw[col].str.strip().isin(MISS).sum())


ten = pd.to_numeric(raw["tenure_months"], errors="coerce")
chg = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
tot = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
pid = raw["plan_id"].str.strip()
dedup = raw.drop_duplicates()
audit = [
    ("rows", len(raw)),
    ("exact_duplicate_rows", int(raw.duplicated().sum())),
    ("key_duplicate_rows_after_exact", int(dedup["subscriber_id"].duplicated().sum())),
    ("missing_tenure_months", miss("tenure_months")),
    ("missing_monthly_charges_inr", miss("monthly_charges_inr")),
    ("missing_support_calls_30d", miss("support_calls_30d")),
    ("missing_plan_id", miss("plan_id")),
    ("contract_distinct_raw", int(raw["contract"].nunique())),
    ("city_distinct_raw", int(raw["city"].nunique())),
    ("tenure_out_of_range", int(((ten < 1) | (ten > 72)).sum())),
    ("monthly_charges_not_positive", int((chg <= 0).sum())),
    ("billing_total_mismatch", int((ten.between(1, 72) & (chg > 0) & (tot != ten * chg)).sum())),
    ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], format="%Y-%m-%d", errors="coerce").isna().sum())),
    ("unknown_plan_id", int(((pid != "") & ~pid.isin(plans["plan_id"])).sum())),
]
pd.DataFrame(audit, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)


# ---------- validation ----------
def validate_df(df, stage):
    counts, bad = {}, 0
    for rec in df.to_dict("records"):
        v = validate_record(rec, SCHEMA)
        if v:
            bad += 1
        for pair in v:
            counts[pair] = counts.get(pair, 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad))
    return rows


val = validate_df(raw, "raw")


# ---------- cleaning ----------
def clean_subscribers(raw_df, plans_df):
    df = raw_df.copy()
    log = {}
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].mask(df[c].isin(MISS), np.nan)
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = df["contract"].str.lower().str.replace(" ", "-").replace({"mnth-to-month": "month-to-month"})
    df["city"] = df["city"].str.title()
    n0 = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_dropped"] = n0 - len(df)
    n1 = len(df)
    df = df.sort_values("last_updated", kind="stable").drop_duplicates("subscriber_id", keep="last")
    log["stale_key_duplicates_dropped"] = n1 - len(df)
    ok = df["plan_id"].isin(plans_df["plan_id"])
    rejected = []
    for r in df[~ok].itertuples():
        rejected.append(("subscriber", r.subscriber_id, "missing_plan_id" if pd.isna(r.plan_id) else "unknown_plan_id"))
    df = df[ok].copy()
    log["rejected_subscribers"] = len(rejected)
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    d = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = d.isna()
    df["signup_date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = (df["total_billed_inr"] != expected_total) & ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c]).astype(int)
    log["imputed_tenure_months"] = int(df["tenure_months_imputed"].sum())
    log["imputed_monthly_charges_inr"] = int(df["monthly_charges_inr_imputed"].sum())
    log["imputed_support_calls_30d"] = int(df["support_calls_30d_imputed"].sum())
    log["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())
    log["signup_date_invalid_flagged"] = int(df["signup_date_invalid"].sum())
    df = df.sort_values("subscriber_id").reset_index(drop=True)[COLS]
    return df, log, rejected


def run():
    subs_, log_, rej_ = clean_subscribers(raw, plans)
    subs_.to_csv("data/clean/subscribers.csv", index=False)
    h = hashlib.sha256(open("data/clean/subscribers.csv", "rb").read()).hexdigest()
    return subs_, log_, rej_, h


subs, log, rejected, hash1 = run()
_, _, _, hash2 = run()

# ---------- tickets ----------
all_tickets = ingest()
known = all_tickets["subscriber_id"].isin(subs["subscriber_id"])
for t in all_tickets.loc[~known, "ticket_id"]:
    rejected.append(("ticket", t, "orphan_subscriber"))
tk = all_tickets[known].copy()
tk["created_at"] = pd.to_datetime(tk["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
tk = tk.sort_values("ticket_id")[["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
                                  "city", "agent_id", "resolution_hours", "text"]]
tk.to_csv("data/clean/tickets.csv", index=False)

# ---------- usage ----------
use = pd.read_csv("data/monthly_usage.csv")
keep = use["subscriber_id"].isin(subs["subscriber_id"])
for r in use[~keep].itertuples():
    rejected.append(("monthly_usage", r.subscriber_id + "|" + r.month, "orphan_subscriber"))
use[keep].to_csv("data/clean/monthly_usage.csv", index=False)

pd.DataFrame(sorted(rejected), columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)

log["subscribers_out"] = len(subs)
log["tickets_out"] = len(tk)
log["usage_rows_out"] = int(keep.sum())
log["rejected_tickets"] = int((~known).sum())
log["rejected_usage_rows"] = int((~keep).sum())
log["sha256_run1"] = hash1
log["sha256_run2"] = hash2
json.dump(log, open("outputs/clean_log.json", "w"), indent=1)

val += validate_df(pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False), "clean")
pd.DataFrame(val, columns=["stage", "field", "rule", "violations"]).to_csv("outputs/validation_report.csv", index=False)

# ---------- imputation experiment ----------
base = subs[~subs["monthly_charges_inr_imputed"]].reset_index(drop=True)
idx = random.Random(7).sample(range(len(base)), 200)
hidden = base.loc[idx]
rest = base.drop(idx)
truth = hidden["monthly_charges_inr"]
plan_med = rest.groupby("plan_id")["monthly_charges_inr"].median()
experiment = [
    ("global_mean", (truth - rest["monthly_charges_inr"].mean()).abs().mean()),
    ("global_median", (truth - rest["monthly_charges_inr"].median()).abs().mean()),
    ("plan_median", (truth - hidden["plan_id"].map(plan_med)).abs().mean()),
]
pd.DataFrame([(a, round(float(b), 2)) for a, b in experiment], columns=["strategy", "mae_inr"]).to_csv(
    "outputs/imputation_experiment.csv", index=False)
print(open("outputs/clean_log.json").read())
