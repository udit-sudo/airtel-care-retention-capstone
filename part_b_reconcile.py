# SQLite rounds a half away from zero, while pandas rounds a half to the even digit, so the two engines can
# differ by 0.01 on an exact half. Numeric columns are therefore compared with abs(a - b) <= 0.01 + 1e-9.
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

shutil.copy("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
text = open("queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
Q = {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}
con = sqlite3.connect("data/care.db")
subs = pd.read_csv("data/clean/subscribers.csv")
plans = pd.read_csv("data/plans.csv")
tk = pd.read_csv("data/clean/tickets.csv")
use = pd.read_csv("data/clean/monthly_usage.csv")

unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+", "", Q["q01_filter"])
n_unpaged = len(pd.read_sql_query(unpaged, con))
open("outputs/q01_unpaged_rows.txt", "w").write(str(n_unpaged) + "\n")


def p02():
    g = subs.groupby("plan_id").agg(subscribers=("churned", "size"), avg=("monthly_charges_inr", "mean"),
                                    ch=("churned", "sum")).reset_index()
    return pd.DataFrame({"plan_id": g["plan_id"], "subscribers": g["subscribers"],
                         "avg_charges_inr": g["avg"].round(2),
                         "churn_rate_pct": (100.0 * g["ch"] / g["subscribers"]).round(2)})


def p03():
    c = subs.groupby("plan_id").size().rename("subscribers").reset_index()
    d = plans.merge(c, on="plan_id", how="left")
    d["subscribers"] = d["subscribers"].fillna(0).astype(int)
    return d[["plan_id", "plan_name", "subscribers"]]


def p05():
    b = set(tk[tk["category"] == "billing"]["subscriber_id"])
    r = set(tk[tk["category"] == "router"]["subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(b) + len(r), "n_union": len(b | r),
                          "n_intersect": len(b & r), "n_billing_only": len(b - r)}])


def p07():
    s = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).reset_index(drop=True)
    g = s.groupby("city")["monthly_charges_inr"]
    s["row_num"] = s.groupby("city").cumcount() + 1
    s["rnk"] = g.rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = g.transform("mean").round(2)
    return s[s["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)


def p08():
    u = use.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev"] = g.shift(1)
    u["avg3"] = g.transform(lambda x: x.rolling(3, min_periods=1).mean())
    o = u[u["month"] == "2026-10"]
    return pd.DataFrame({"subscriber_id": o["subscriber_id"], "usage_oct_gb": o["data_gb"], "usage_sep_gb": o["prev"],
                         "usage_change_pct": (100.0 * (o["data_gb"] - o["prev"]) / o["prev"]).round(2),
                         "usage_3m_avg_gb": o["avg3"].round(2)}).reset_index(drop=True)


dcon = duckdb.connect()
dcon.register("subscribers", subs)
dcon.register("monthly_usage", use)


def duck(q):
    return dcon.execute(Q[q]).df()


def sql(q):
    return pd.read_sql_query(Q[q], con)


def same(a, b):
    if a.shape != b.shape:
        return False
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.isclose(a[c].astype(float), b[c].astype(float), atol=0.01 + 1e-9, rtol=0, equal_nan=True).all():
                return False
        elif not (a[c].astype(str) == b[c].astype(str)).all():
            return False
    return True


rec = []
for q, f in [("q02_plan_summary", p02), ("q03_plan_leftjoin", p03), ("q05_set_operations", p05),
             ("q07_top_per_city", p07), ("q08_usage_trend", p08)]:
    a, b = sql(q), f()
    rec.append((q, "pandas", len(a), len(b), bool(same(a, b))))
a, b = sql("q07_top_per_city"), duck("q07_top_per_city")
rec.append(("q07_top_per_city", "duckdb", len(a), len(b), bool(same(a, b))))
pd.DataFrame(rec, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
    "outputs/sql_pandas_reconciliation.csv", index=False)

timing = []
for q, pf in [("q07_top_per_city", p07), ("q08_usage_trend", p08)]:
    for eng, fn in [("sqlite", lambda q=q: sql(q)), ("pandas", pf), ("duckdb", lambda q=q: duck(q))]:
        t0 = time.perf_counter()
        fn()
        timing.append((eng, q, round(time.perf_counter() - t0, 4)))
pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)
print(pd.read_csv("outputs/sql_pandas_reconciliation.csv"))
