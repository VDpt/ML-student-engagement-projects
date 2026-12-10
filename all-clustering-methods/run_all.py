"""Run the eight lecture clustering methods on the same student dataset."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "algorithms"))
from all_methods import METHODS

FEATURES = ["attendance_rate", "assignment_submission_rate", "platform_sessions_per_week"]


def score_clusters(x, labels):
    labels = pd.Series(labels)
    keep = labels != -1
    useful = labels[keep]
    if len(useful) < 3 or useful.nunique() < 2 or useful.nunique() >= len(useful):
        return float("nan")
    return float(silhouette_score(x[keep], useful))


def main():
    data_path = ROOT / "data" / "students.csv"
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    df = pd.read_csv(data_path)
    missing = set(["student_id", *FEATURES]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    numeric = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("The selected features contain missing or non-numeric values.")
    x = StandardScaler().fit_transform(numeric)
    summary = []

    for filename, (name, method) in METHODS.items():
        extra = ""
        outcome = method(x)
        if isinstance(outcome, tuple):
            labels, extra = outcome
        else:
            labels = outcome
        labels = pd.Series(labels, index=df.index, dtype=int)
        result = df.copy()
        result["cluster"] = labels
        result.to_csv(results_dir / f"{filename}.csv", index=False)
        score = score_clusters(x, labels.to_numpy())
        cluster_count = len(set(labels) - {-1})
        noise_count = int((labels == -1).sum())
        summary.append({
            "algorithm": name,
            "clusters_excluding_noise": cluster_count,
            "noise_records": noise_count,
            "silhouette_excluding_noise": round(score, 3) if score == score else None,
            "parameters": extra,
        })
        print(f"{name}: clusters={cluster_count}, noise={noise_count}, silhouette={score:.3f}" if score == score else f"{name}: clusters={cluster_count}, noise={noise_count}, silhouette=n/a")

        fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor="#F4F7F5")
        ax.set_facecolor("#F4F7F5")
        ax.scatter(df["attendance_rate"], df["platform_sessions_per_week"],
                             c=labels, cmap="tab10", s=28, alpha=0.82, edgecolors="white", linewidths=0.25)
        ax.set_title(name, color="#18324B", weight="bold")
        ax.set_xlabel("Attendance rate (%)"); ax.set_ylabel("Platform sessions per week")
        ax.grid(alpha=0.18); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(results_dir / f"{filename}.png", dpi=160, facecolor="#F4F7F5"); plt.close(fig)

    comparison = pd.DataFrame(summary)
    comparison.to_csv(results_dir / "algorithm_comparison.csv", index=False)
    print("\nComparison table:")
    print(comparison.to_string(index=False))
    print("\nAll methods used the same records and the same three standardized features.")


if __name__ == "__main__":
    main()
