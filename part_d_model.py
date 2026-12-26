import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("outputs/subscriber_features.csv")
df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
NUM = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d", "avg_resolution_hours",
       "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
X = pd.get_dummies(df[NUM + ["line", "contract"]], columns=["line", "contract"], drop_first=True).astype(float)
y = df["churned"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def dump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda v: v.item())


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def LR(**kw):
    return LogisticRegression(max_iter=1000, random_state=42, **kw)


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=42)


# ---- 1. split and baseline
base = {"train_rows": len(Xtr), "test_rows": len(Xte), "train_churners": int(ytr.sum()), "test_churners": int(yte.sum()),
        "lazy_accuracy": round(1 - float(yte.mean()), 4), "lazy_recall": 0}

# ---- 2. leakage hunt
def single_auc(v):
    a = roc_auc_score(y, v)
    return max(a, 1 - a)


scan = [(f, single_auc(df[f].fillna(df[f].median()))) for f in NUM]
scan.append(("retention_offer_declined", single_auc(df["retention_offer_declined"])))
scan.append(("cancellation_reason", single_auc(df["cancellation_reason"].notna().astype(int))))
pd.DataFrame([(f, round(a, 4), bool(a >= 0.90)) for f, a in scan],
             columns=["feature", "single_feature_auc", "flagged"]).to_csv("outputs/leakage_scan.csv", index=False)


def lr_variant(Xa):
    a, b, c, d = train_test_split(Xa, y, test_size=0.2, random_state=42, stratify=y)
    p = pipe(LR()).fit(a, c)
    co = np.abs(p[-1].coef_[0])
    other = np.delete(co, co.argmax())
    return round(roc_auc_score(d, p.predict_proba(b)[:, 1]), 4), round(float(co.max()), 4), round(float(np.median(other)), 4)


Xl = X.copy()
Xl["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
Xl["cancellation_reason"] = df["cancellation_reason"].notna().astype(float)
pd.DataFrame([("clean",) + lr_variant(X), ("with_leaks",) + lr_variant(Xl)],
             columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"]).to_csv(
    "outputs/leakage_model_comparison.csv", index=False)

# ---- 3. model families
models = {"lr": LR()}
for k in (3, 5, 7, 9, 11):
    models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=42)
models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=42)
models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
for n_est in (10, 20, 50, 100):
    models["rf_%d" % n_est] = RandomForestClassifier(n_estimators=n_est, random_state=42)
models["gb_lr0.1"] = GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)
models["gb_lr0.5"] = GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)

rows = []
for name, m in models.items():
    r = cross_validate(pipe(m), Xtr, ytr, cv=cv(), scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
    am, asd = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
    rows.append((name, r["test_f1"].mean(), r["test_f1"].std(ddof=1), am, asd, am - 2 * asd, am + 2 * asd,
                 r["test_accuracy"].mean(), r["train_accuracy"].mean(), r["fit_time"].mean()))
pd.DataFrame(rows, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
                            "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"]).round(4).to_csv(
    "outputs/model_comparison.csv", index=False)

# ---- 4. imbalance
imp = SimpleImputer(strategy="median").fit(Xtr)
sc = StandardScaler().fit(imp.transform(Xtr))
Ztr = sc.transform(imp.transform(Xtr))
Zte = sc.transform(imp.transform(Xte))
Zs, ys = SMOTE(random_state=42).fit_resample(Ztr, ytr)
base["smote_train_rows"] = len(ys)
base["smote_train_churners"] = int(ys.sum())
dump(base, "outputs/split_and_baseline.json")

fits = {"none": LR().fit(Ztr, ytr),
        "class_weight_balanced": LR(class_weight="balanced").fit(Ztr, ytr),
        "smote": LR().fit(Zs, ys)}
rows = []
for name, m in fits.items():
    proba = m.predict_proba(Zte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    rows.append((name, accuracy_score(yte, pred), precision_score(yte, pred), recall_score(yte, pred),
                 f1_score(yte, pred), roc_auc_score(yte, proba)))
pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4).to_csv(
    "outputs/imbalance_comparison.csv", index=False)

# ---- 5. threshold by money
proba = fits["none"].predict_proba(Zte)[:, 1]
yv = yte.values
rows = []
for i in range(13):
    t = round(0.10 + 0.05 * i, 2)
    flag = proba >= t
    tp = int((flag & (yv == 1)).sum())
    fp = int((flag & (yv == 0)).sum())
    fn = int((~flag & (yv == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    rows.append((t, tp, fp, fn, round(prec, 4), round(rec, 4), round(f1, 4), tp * 0.35 * 4800 - (tp + fp) * 500))
th = pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])
th.to_csv("outputs/threshold_table.csv", index=False)
best = th.loc[th["net_value_inr"].idxmax()]
f1_best = th.loc[th["f1"].round(3).idxmax()]
net_doubled = th["tp"] * 0.35 * 4800 - (th["tp"] + th["fp"]) * 1000
T = float(best["threshold"])
dump({"threshold": T, "net_value_inr": float(best["net_value_inr"]),
      "f1_optimal_threshold": float(f1_best["threshold"]), "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"]),
      "doubled_cost_best_threshold": float(th.loc[net_doubled.idxmax(), "threshold"]),
      "doubled_cost_net_value_inr": float(net_doubled.max())}, "outputs/chosen_threshold.json")

# ---- 6. coefficients and scores for everyone
pd.DataFrame({"feature": X.columns, "coefficient": fits["none"].coef_[0].round(4)}).to_csv(
    "outputs/lr_coefficients.csv", index=False)
oof = cross_val_predict(pipe(LR()), X, y, cv=cv(), method="predict_proba")[:, 1].round(4)
band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band}).to_csv(
    "outputs/churn_scores.csv", index=False)
grp = pd.Series(y.values).groupby(band)
dump({"oof_roc_auc": round(roc_auc_score(y, oof), 4), "threshold": T,
      "rows_per_band": {k: int(v) for k, v in grp.size().items()},
      "churn_rate_per_band": {k: round(float(v), 4) for k, v in grp.mean().items()}}, "outputs/churn_scores_summary.json")
print(open("outputs/chosen_threshold.json").read())
print(open("outputs/churn_scores_summary.json").read())
