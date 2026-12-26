import pandas as pd
from sklearn.metrics import roc_auc_score

test = pd.read_csv("data/processed/test_predictions.csv")

def top5_scores(score_col):
    """Har saal 5% sabse risky cells chuno aur dekho kitne sahi nikle."""
    top = (
        test.sort_values(score_col, ascending=False, kind="stable")
        .groupby("year")
        .head(810)  # 16200 ka 5%
    )
    recall = top["target"].sum() / test["target"].sum()
    precision = top["target"].mean()
    return recall, precision

results = []
for name, col in [("Baseline", "avg_so_far"), ("ML Model", "risk")]:
    recall, precision = top5_scores(col)
    results.append(
        {
            "model": name,
            "roc_auc": roc_auc_score(test["target"], test[col]),
            "top5_recall_%": recall * 100,
            "top5_precision_%": precision * 100,
        }
    )

results = pd.DataFrame(results).round(3)
results.to_csv("reports/metrics.csv", index=False)
print(results.to_string(index=False))