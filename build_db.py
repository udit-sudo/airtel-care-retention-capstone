import os
import sqlite3

import pandas as pd

if os.path.exists("data/care.db"):
    os.remove("data/care.db")
con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")
con.executescript(open("schema.sql", encoding="utf-8").read())
con.execute("PRAGMA foreign_keys = ON")


def load(table, df, cols):
    data = df[cols].astype(object).where(df[cols].notna(), None)
    sql = "INSERT INTO %s (%s) VALUES (%s)" % (table, ",".join(cols), ",".join("?" * len(cols)))
    con.executemany(sql, data.values.tolist())


plans = pd.read_csv("data/plans.csv")
load("plans", plans, list(plans.columns))
agents = pd.read_csv("data/agents.csv")
load("agents", agents, list(agents.columns))
subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
SC = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
      "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned"]
load("subscribers", subs, SC)
tickets = pd.read_csv("data/clean/tickets.csv")
load("tickets", tickets, list(tickets.columns))
usage = pd.read_csv("data/clean/monthly_usage.csv")
load("monthly_usage", usage, list(usage.columns))
con.commit()

counts = []
for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
    counts.append((t, con.execute("SELECT COUNT(*) FROM " + t).fetchone()[0]))
pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)

SUB_SQL = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
           "monthly_charges_inr, autopay, retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?)")


def sub(sid="S9001", name="Test User", phone="9000000001", plan="P01"):
    return (sid, name, phone, "Delhi", plan, "one-year", 12, 299, 1, 0, 0)


existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
TICKET_SQL = ("INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, text) "
              "VALUES ('T9999','S9999','2026-08-02T10:00:00','billing','app','Low','Delhi','A01','x')")
tests = [
    ("fk_unknown_plan", SUB_SQL, sub(plan="P99")),
    ("pk_duplicate", SUB_SQL, sub(sid="S0001")),
    ("unique_phone", SUB_SQL, sub(phone=existing_phone)),
    ("not_null_name", SUB_SQL, sub(name=None)),
    ("fk_unknown_subscriber", TICKET_SQL, ()),
]
results = []
for name, sql, args in tests:
    try:
        con.execute(sql, args)
        results.append((name, False, ""))
    except sqlite3.IntegrityError as e:
        results.append((name, True, str(e)))
    con.rollback()

con.execute(SUB_SQL, sub())
country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9001'").fetchone()
results.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
con.rollback()
pd.DataFrame(results, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)
print(pd.read_csv("outputs/db_counts.csv"))
