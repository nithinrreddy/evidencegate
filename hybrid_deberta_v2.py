import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score
)


# 1. Load predictions from both models
classical = pd.read_csv(
    "results/validation_predictions.csv",
    dtype={"id": str, "source_id": str}
)

deberta = pd.read_csv(
    "results/v2_deberta/validation_predictions.csv",
    dtype={"id": str, "source_id": str}
)


# 2. Align predictions using response IDs
df = classical.merge(
    deberta,
    on="id",
    suffixes=("_classical", "_deberta"),
    validate="one_to_one"
)


# 3. Verify dataset alignment
assert len(df) == len(classical) == len(deberta) == 971

assert (
    df["target_classical"] == df["target_deberta"]
).all()

assert (
    df["source_id_classical"] == df["source_id_deberta"]
).all()

print("Prediction alignment verified!")
print("Validation examples:", len(df))


# 4. Extract true labels and prediction scores
y_true = df["target_classical"]

classical_scores = df["combined_score"]
deberta_scores = df["deberta_score"]


# 5. Compare different model weights
results = []

for i in range(11):

    classical_weight = i / 10
    deberta_weight = 1 - classical_weight

    hybrid_scores = (
        classical_weight * classical_scores
        + deberta_weight * deberta_scores
    )

    predictions = (hybrid_scores >= 0.5).astype(int)

    results.append({
        "classical_weight": classical_weight,
        "deberta_weight": deberta_weight,
        "accuracy": accuracy_score(y_true, predictions),
        "macro_f1": f1_score(
            y_true, predictions, average="macro"
        ),
        "roc_auc": roc_auc_score(
            y_true, hybrid_scores
        ),
        "average_precision": average_precision_score(
            y_true, hybrid_scores
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        )
    })


# 6. Display and save results
results_df = pd.DataFrame(results)

print("\n===== HYBRID COMPARISON =====\n")

print(
    results_df.round(4).to_string(index=False)
)

print("\n===== BEST ROC AUC =====\n")

print(
    results_df.loc[results_df["roc_auc"].idxmax()]
)

results_df.to_csv(
    "results/v2_deberta/hybrid_comparison.csv",
    index=False
)

print("\nResults saved successfully!")