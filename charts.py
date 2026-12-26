import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    d = tickets.dropna(subset=["resolution_hours"])
    m = d[d["city"].isin(METROS)].groupby("city")["resolution_hours"].mean()
    fig, ax = plt.subplots()
    ax.bar(m.index, m.values)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title("%s is slowest at %.1f hours on average" % (m.idxmax(), m.max()))
    return fig


def chart_resolution_hist(tickets):
    x = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots()
    ax.hist(x, bins=30)
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title("Median is %.1f hours but the tail runs past %d" % (x.median(), x.quantile(0.99)))
    return fig


def chart_corr_heatmap(features):
    c = features.corr(numeric_only=True)
    top = c["churned"].drop("churned").abs().idxmax()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)))
    ax.set_xticklabels(c.columns, rotation=90)
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels(c.columns)
    fig.colorbar(im, ax=ax)
    ax.set_title("Churn is most correlated with %s (%.2f)" % (top, c.loc[top, "churned"]))
    return fig
