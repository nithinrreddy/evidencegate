"""Recreate the descriptive risk-coverage figure from frozen predictions."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "results/official_test_predictions.csv"
PLOT = ROOT / "results/official_risk_coverage.png"

def make_plot():
    data = pd.read_csv(PREDICTIONS)
    data = data.loc[data["policy"].eq("Global")].copy()
    assert len(data) == 875 and data["id"].is_unique
    assert data["target"].isin([0, 1]).all()
    assert data["probability"].between(0, 1).all()
    assert data["threshold"].nunique() == 1
    threshold = data["threshold"].iloc[0]
    # Group equal scores together so each plotted point is a realizable threshold.
    grouped = data.groupby("probability", sort=True)["target"].agg(["sum", "count"])
    accepted = grouped["count"].cumsum()
    coverage = 100 * accepted / len(data)
    risk = 100 * grouped["sum"].cumsum() / accepted
    selected = data.loc[data["probability"] <= threshold]
    actual_coverage = 100 * len(selected) / len(data)
    actual_risk = 100 * selected["target"].mean()
    assert len(selected) == 595 and selected["target"].sum() == 48

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.plot(coverage, risk, color="#355fd4", linewidth=2,
            label="Frozen detector")
    ax.axhline(100 * data["target"].mean(), linestyle="--", color="#667389",
               label="Accept everything (18.29%)")
    ax.scatter(actual_coverage, actual_risk, color="#167b61", s=65, zorder=4,
               label=f"Frozen policy ({actual_coverage:.0f}% coverage, {actual_risk:.2f}% risk)")
    ax.set(xlim=(0, 100), ylim=(0, None),
           xlabel="Accepted responses (% coverage)",
           ylabel="Observed hallucination rate (%)",
           title="EvidenceGate | Official held-out QA test (n=875)")
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(PLOT, dpi=180, facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    make_plot()
