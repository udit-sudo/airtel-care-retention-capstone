import json

import numpy as np
import pandas as pd
from scipy import stats

tk = pd.read_csv("data/clean/tickets.csv")
cl = tk.dropna(subset=["resolution_hours"])
x = cl["resolution_hours"]
vals = x.values
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def r4(v):
    return round(float(v), 4)


# ---- 1. descriptives and outliers
q1, q3 = x.quantile(0.25), x.quantile(0.75)
iqr = q3 - q1
pd.DataFrame([("n", len(x)), ("mean", r4(x.mean())), ("median", r4(x.median())), ("std_sample", r4(x.std(ddof=1))),
              ("std_population", r4(x.std(ddof=0))), ("skew", r4(x.skew())), ("q1", r4(q1)), ("q3", r4(q3))],
             columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)
out = [("IQR", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
z = (x - x.mean()) / x.std(ddof=0)
out.append(("zscore", 3, int((z.abs() > 3).sum())))
pd.DataFrame(out, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)

# ---- 2. sampling and central limit theorem
pop_city = cl["city"].value_counts(normalize=True)


def tvd(s):
    return 0.5 * pop_city.sub(s["city"].value_counts(normalize=True), fill_value=0).abs().sum()


samples = {
    "srs": cl.sample(400, random_state=7),
    "stratified": cl.groupby("city", group_keys=False).sample(frac=400 / len(cl), random_state=7),
    "convenience": cl.sort_values(["city", "ticket_id"]).head(400),
}
rows = []
for name, s in samples.items():
    rows.append((name, len(s), r4(abs(s["resolution_hours"].mean() - x.mean())), r4(tvd(s))))
pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"]).to_csv("outputs/sampling.csv", index=False)

rng = np.random.default_rng(42)
means = np.array([rng.choice(vals, size=50, replace=True).mean() for _ in range(500)])
se = x.std(ddof=0) / np.sqrt(50)
json.dump({"empirical_sd_of_means": r4(means.std(ddof=1)), "theoretical_se": r4(se),
           "ratio": r4(means.std(ddof=1) / se), "skew_of_means": r4(pd.Series(means).skew()),
           "skew_of_population": r4(x.skew())}, open("outputs/clt.json", "w"), indent=1)

# ---- 3. hypothesis tests
tests = []


def add(tid, desc, stat, df, p):
    tests.append((tid, desc, r4(stat), df, float(p), "reject_H0" if p < 0.05 else "fail_to_reject_H0"))


n = len(x)
t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
add("T1", "one-sample: mean resolution = 24 hours", t1, n - 1, 2 * stats.t.sf(abs(t1), n - 1))

weekday = pd.to_datetime(cl["created_at"]).dt.dayofweek.values < 5
a, b = vals[weekday], vals[~weekday]
t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
df2 = len(a) + len(b) - 2
add("T2", "two-sample: weekday vs weekend mean", t2, df2, 2 * stats.t.sf(abs(t2), df2))

ag = pd.read_csv("data/agents.csv")
d = (ag["hours_before"] - ag["hours_after"]).values
t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
add("T3", "paired: agents before minus after = 0", t3, len(d) - 1, 2 * stats.t.sf(abs(t3), len(d) - 1))

mt = cl[cl["city"].isin(METROS)]
F, p4 = stats.f_oneway(*[g["resolution_hours"].values for _, g in mt.groupby("city")])
add("T4", "one-way ANOVA: equal mean across 4 metros", F, 3, p4)

chi, p5, dof, _ = stats.chi2_contingency(pd.crosstab(mt["city"], mt["channel"]))
add("T5", "chi-square: channel mix independent of city", chi, dof, p5)
pd.DataFrame(tests, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]).to_csv(
    "outputs/hypothesis_tests.csv", index=False)

# ---- 4. confidence intervals and error rates
ci = []
for city, g in mt.groupby("city"):
    h = g["resolution_hours"]
    m = h.mean()
    w = stats.t.ppf(0.975, len(h) - 1) * h.std(ddof=1) / np.sqrt(len(h))
    ci.append((city, len(h), round(m, 2), round(m - w, 2), round(m + w, 2)))
pd.DataFrame(ci, columns=["city", "n", "mean", "ci_low", "ci_high"]).to_csv("outputs/confidence_intervals.csv", index=False)

er = []
for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    pop = vals - vals.mean() + true_mean
    g = np.random.default_rng(11)
    crit = stats.t.ppf(0.975, size - 1)
    rejected = 0
    for _ in range(2000):
        s = g.choice(pop, size=size, replace=True)
        tstat = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))
        if abs(tstat) > crit:
            rejected += 1
    er.append((true_mean, size, rejected / 2000))
pd.DataFrame(er, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv("outputs/error_rates.csv", index=False)
print(pd.read_csv("outputs/hypothesis_tests.csv"))
