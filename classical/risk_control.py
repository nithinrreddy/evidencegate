
import json

import joblib
import numpy as np
import pandas as pd

from scipy.stats import beta

from classical.baseline import (
    load_dataset,
    RESULTS_DIR,
)

from classical.calibration import (
    transform_features,
    MODEL_DIR,
    select_threshold,
)

# ==================== CONFIGURATION ====================

TARGET_RISK = 0.10
CONFIDENCE = 0.95

MIN_ACCEPTED = 20

# Fixed candidate grid
THRESHOLDS = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.60,
    1.00,
]


# ==================== CONFIDENCE BOUND ====================

def upper_confidence_bound(
    errors,
    total,
    alpha
):

    if total == 0:
        return 1.0

    if errors == total:
        return 1.0

    return float(
        beta.ppf(
            1 - alpha,
            errors + 1,
            total - errors,
        )
    )


# ==================== PREDICTION ====================

def predict_risk(df, checkpoint):

    X = transform_features(
        df,
        checkpoint["vectorizer"],
        checkpoint["scaler"],
    )

    logits = checkpoint[
        "model"
    ].decision_function(X).reshape(-1, 1)

    return checkpoint[
        "calibrator"
    ].predict_proba(logits)[:, 1]


# ==================== CONSERVATIVE THRESHOLD ====================

def conservative_threshold(
    df,
    alpha
):

    y = df["target"].to_numpy()

    probabilities = df[
        "probability"
    ].to_numpy()

    best_threshold = -1.0
    best_coverage = 0.0

    for threshold in THRESHOLDS:

        accepted = probabilities <= threshold

        total = int(accepted.sum())

        if total < MIN_ACCEPTED:
            continue

        errors = int(y[accepted].sum())

        upper_bound = upper_confidence_bound(
            errors,
            total,
            alpha,
        )

        coverage = total / len(y)

        if (
            upper_bound <= TARGET_RISK
            and coverage > best_coverage
        ):

            best_threshold = float(threshold)
            best_coverage = float(coverage)

    return best_threshold


# ==================== EVALUATION ====================

def evaluate_policy(
    df,
    name,
    thresholds
):

    output = df.copy()

    output["threshold"] = output[
        "model"
    ].map(thresholds).fillna(-1.0)

    output["accepted"] = (
        output["probability"]
        <= output["threshold"]
    )

    output["policy"] = name

    rows = []

    for generator, group in output.groupby(
        "model"
    ):

        accepted = group[group["accepted"]]

        count = len(accepted)

        errors = int(
            accepted["target"].sum()
        )

        rows.append({
            "policy": name,
            "generator": generator,
            "responses": len(group),
            "accepted": count,
            "abstained": len(group) - count,
            "coverage": count / len(group),
            "hallucinations": errors,
            "accepted_risk": (
                errors / count
                if count > 0 else np.nan
            ),
        })

    accepted = output[output["accepted"]]

    total = len(accepted)

    errors = int(
        accepted["target"].sum()
    )

    rows.append({
        "policy": name,
        "generator": "ALL",
        "responses": len(output),
        "accepted": total,
        "abstained": len(output) - total,
        "coverage": total / len(output),
        "hallucinations": errors,
        "accepted_risk": (
            errors / total
            if total > 0 else np.nan
        ),
    })

    return pd.DataFrame(rows), output


# ==================== MAIN ====================

def main():

    print("=" * 65)
    print("EvidenceGate - Experiment 05")
    print("Generator-Aware Statistical Risk Control")
    print("=" * 65)

    df = load_dataset()

    df["id"] = df["id"].astype(str)

    splits = pd.read_csv(
        RESULTS_DIR / "calibration_splits.csv",
        dtype={"id": str},
    )

    df = df.merge(
        splits[["id", "partition"]],
        on="id",
        validate="one_to_one",
    )

    policy = df[
        df["partition"] == "policy"
    ].copy()

    validation = df[
        df["partition"] == "validation"
    ].copy()

    assert not (
        set(policy["source_id"])
        & set(validation["source_id"])
    )

    # Statistical bounds require independent
    # source units within each generator.
    assert not policy.duplicated(
        ["source_id", "model"]
    ).any(), (
        "Multiple responses per source-generator pair"
    )

    checkpoint = joblib.load(
        MODEL_DIR / "evidencegate.joblib"
    )

    policy["probability"] = predict_risk(
        policy,
        checkpoint
    )

    validation["probability"] = predict_risk(
        validation,
        checkpoint
    )

    generators = sorted(
        policy["model"].unique()
    )

    # Bonferroni adjustment for all
    # generator-threshold comparisons
    n_comparisons = (
        len(generators) * len(THRESHOLDS)
    )

    alpha = (
        (1 - CONFIDENCE)
        / n_comparisons
    )

    global_thresholds = {
        generator: float(
            checkpoint["threshold"]
        )
        for generator in generators
    }

    empirical_thresholds = {}
    conservative_thresholds = {}

    for generator in generators:

        group = policy[
            policy["model"] == generator
        ]

        # Empirical risk threshold
        empirical_thresholds[generator] = (
            select_threshold(
                group["target"],
                group["probability"]
            )
        )

        # Confidence-bound threshold
        conservative_thresholds[generator] = (
            conservative_threshold(
                group,
                alpha
            )
        )

        print("\nGenerator:", generator)

        print("Policy samples:", len(group))

        print(
            "Empirical threshold:",
            round(
                empirical_thresholds[generator],
                4
            )
        )

        print(
            "Conservative threshold:",
            conservative_thresholds[generator]
        )

    policy_configs = {
        "Global": global_thresholds,
        "Generator Specific": empirical_thresholds,
        "Conservative": conservative_thresholds,
    }

    all_results = []
    all_predictions = []

    for name, thresholds in policy_configs.items():

        result, predictions = evaluate_policy(
            validation,
            name,
            thresholds,
        )

        all_results.append(result)

        all_predictions.append(
            predictions[
                [
                    "id",
                    "source_id",
                    "model",
                    "target",
                    "probability",
                    "threshold",
                    "accepted",
                    "policy",
                ]
            ]
        )

    results = pd.concat(
        all_results,
        ignore_index=True
    )

    print("\nPER-GENERATOR RESULTS")

    print(
        results.round(4)
        .to_string(index=False)
    )

    print("\nOVERALL POLICY COMPARISON")

    print(
        results[
            results["generator"] == "ALL"
        ].round(4).to_string(index=False)
    )

    results.to_csv(
        RESULTS_DIR / "risk_control_comparison.csv",
        index=False,
    )

    pd.concat(
        all_predictions,
        ignore_index=True
    ).to_csv(
        RESULTS_DIR / "risk_control_predictions.csv",
        index=False,
    )

    with open(
        RESULTS_DIR / "generator_policy.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump({
            "target_risk": TARGET_RISK,
            "confidence": CONFIDENCE,
            "candidate_thresholds": THRESHOLDS,
            "adjusted_alpha": alpha,
            "policies": policy_configs,
            "unknown_generator_threshold": -1.0,
        }, f, indent=2)

    print("\nResults and policy configurations saved.")
    print("Official test set not evaluated.")


if __name__ == "__main__":
    main()
