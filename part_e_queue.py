import json

import pandas as pd

res = pd.read_csv("outputs/extraction_results.csv")
res = res[res["status"] == "accepted"]
tk = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
scores = pd.read_csv("outputs/churn_scores.csv")
feat = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]
d = res.merge(tk, on="ticket_id").merge(scores, on="subscriber_id").merge(feat, on="subscriber_id")
d["u"] = d["urgency"].map({"urgent": 0, "normal": 1, "low": 2})
d["r"] = d["risk_band"].map({"High": 0, "Medium": 1, "Low": 2})
q_urgency = d.sort_values(["u", "created_at", "ticket_id"]).head(25)
q_risk = d.sort_values(["u", "r", "created_at", "ticket_id"]).head(25)
q_risk[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
    "outputs/priority_queue.csv", index=False)


def churn_rate(q):
    return float(q.drop_duplicates("subscriber_id")["churned"].mean())


base_rate = float(feat["churned"].mean())
json.dump({"base_churn_rate": round(base_rate, 4),
           "urgency_only_distinct_subscribers": int(q_urgency["subscriber_id"].nunique()),
           "urgency_only_churn_rate": round(churn_rate(q_urgency), 4),
           "risk_aware_distinct_subscribers": int(q_risk["subscriber_id"].nunique()),
           "risk_aware_churn_rate": round(churn_rate(q_risk), 4),
           "risk_aware_lift": round(churn_rate(q_risk) / base_rate, 2),
           "urgency_only_low_band_tickets": int((q_urgency["risk_band"] == "Low").sum())},
          open("outputs/queue_evaluation.json", "w"), indent=1)
print(open("outputs/queue_evaluation.json").read())
