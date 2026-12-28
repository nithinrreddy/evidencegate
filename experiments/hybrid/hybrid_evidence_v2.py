import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

# 1. Load predictions from both models
v1 = pd.read_csv(
    "results/validation_predictions.csv",
    dtype={"id": str, "source_id": str}
)

v2 = pd.read_csv(
    "results/v2_distilbert/validation_predictions.csv",
    dtype={"id": str, "source_id": str}
)

# 2. Merge predictions using response ID
df = v1.merge(
    v2,
    on="id",
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)

# 3. Verify both models evaluated the same examples
assert len(df) == len(v1) == len(v2) == 971
assert (df["target_v1"] == df["target_v2"]).all()
assert (df["source_id_v1"] == df["source_id_v2"]).all()

print("Prediction alignment verified!")

# 4. Extract actual labels and predicted scores
y = df["target_v1"]

lr_scores = df["evidence_only_score"]

bert_scores = df["distilbert_score"]

# 5. Test different model weights
results = []

for alpha in [0, 0.25, 0.50, 0.75, 1]:

    scores = (
        (1 - alpha) * lr_scores
        + alpha * bert_scores
    )

    predictions = (scores >= 0.5).astype(int)

    results.append({
        "lr_weight": 1 - alpha,
        "distilbert_weight": alpha,
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions, average="macro"
        ),
        "roc_auc": roc_auc_score(y, scores)
    })

# 6. Display and save results
results_df = pd.DataFrame(results)

print("\n===== HYBRID COMPARISON =====")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "results/v2_distilbert/hybrid_evidence_comparison.csv",
    index=False
)