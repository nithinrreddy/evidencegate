
import json

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from classical.baseline import (
    load_dataset,
    RESULTS_DIR,
    SEED,
)

from classical.calibration import (
    group_split,
    fit_features,
    transform_features,
    select_threshold,
    expected_calibration_error,
    risk_at_half_coverage,
)

# ==================== EVALUATION ====================

def evaluate(
    generator,
    method,
    y,
    probabilities,
    threshold
):

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    accepted = probabilities <= threshold

    return {
        "generator": generator,
        "method": method,
        "responses": len(y),
        "prevalence": float(y.mean()),
        "roc_auc": roc_auc_score(
            y, probabilities
        ),
        "average_precision": average_precision_score(
            y, probabilities
        ),
        "brier_score": brier_score_loss(
            y, probabilities
        ),
        "ece": expected_calibration_error(
            y, probabilities
        ),
        "risk_at_50_coverage": risk_at_half_coverage(
            y, probabilities
        ),
        "threshold": float(threshold),
        "policy_coverage": float(accepted.mean()),
        "policy_accepted": int(accepted.sum()),
        "policy_risk": (
            float(y[accepted].mean())
            if accepted.any()
            else np.nan
        ),
    }


# ==================== TRAINING ====================

def train_detector(fit, calibration, policy):

    X_fit, vectorizer, scaler = fit_features(fit)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
    )

    model.fit(
        X_fit,
        fit["target"]
    )

    # Probability calibration
    X_cal = transform_features(
        calibration,
        vectorizer,
        scaler
    )

    cal_logits = model.decision_function(
        X_cal
    ).reshape(-1, 1)

    calibrator = LogisticRegression(
        max_iter=1000,
        random_state=SEED,
    )

    calibrator.fit(
        cal_logits,
        calibration["target"]
    )

    # Independent policy selection
    X_policy = transform_features(
        policy,
        vectorizer,
        scaler,
    )

    policy_logits = model.decision_function(
        X_policy
    ).reshape(-1, 1)

    policy_probabilities = (
        calibrator.predict_proba(
            policy_logits
        )[:, 1]
    )

    threshold = select_threshold(
        policy["target"],
        policy_probabilities,
    )

    return (
        model,
        vectorizer,
        scaler,
        calibrator,
        threshold,
    )


# ==================== INFERENCE ====================

def predict(
    df,
    model,
    vectorizer,
    scaler,
    calibrator
):

    X = transform_features(
        df,
        vectorizer,
        scaler,
    )

    logits = model.decision_function(
        X
    ).reshape(-1, 1)

    return calibrator.predict_proba(
        logits
    )[:, 1]


# ==================== MAIN ====================

def main():

    print("=" * 65)
    print("EvidenceGate - Experiment 04")
    print("Cross-Generator Generalization")
    print("=" * 65)

    df = load_dataset()

    development, validation = group_split(
        df,
        test_size=0.20,
        seed=SEED,
    )

    fit, remaining = group_split(
        development,
        test_size=0.30,
        seed=43,
    )

    calibration, policy = group_split(
        remaining,
        test_size=0.50,
        seed=44,
    )

    seen_sources = set()

    for partition in [
        fit,
        calibration,
        policy,
        validation,
    ]:

        sources = set(partition["source_id"])

        assert not (
            seen_sources & sources
        ), "Source leakage detected!"

        seen_sources.update(sources)

    # Reference predictions from Experiment 03
    pooled = pd.read_csv(
        RESULTS_DIR / "calibrated_predictions.csv",
        dtype={"id": str},
    )

    with open(
        RESULTS_DIR / "policy_config.json",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    pooled_threshold = config["threshold"]

    validation["id"] = validation["id"].astype(str)

    validation = validation.merge(
        pooled[
            [
                "id",
                "calibrated_probability"
            ]
        ],
        on="id",
        how="left",
        validate="one_to_one",
    )

    assert validation[
        "calibrated_probability"
    ].notna().all()

    generators = sorted(
        df["model"].unique()
    )

    all_results = []
    all_predictions = []

    for generator in generators:

        print("\n" + "=" * 65)
        print("UNSEEN GENERATOR:", generator)
        print("=" * 65)

        # Remove the selected LLM from ALL
        # fitting, calibration and policy data
        fit_unseen = fit[
            fit["model"] != generator
        ].copy()

        calibration_unseen = calibration[
            calibration["model"] != generator
        ].copy()

        policy_unseen = policy[
            policy["model"] != generator
        ].copy()

        evaluation = validation[
            validation["model"] == generator
        ].copy()

        assert generator not in set(
            fit_unseen["model"]
        )

        assert generator not in set(
            calibration_unseen["model"]
        )

        assert generator not in set(
            policy_unseen["model"]
        )

        assert not (
            set(fit_unseen["source_id"])
            & set(evaluation["source_id"])
        )

        if evaluation["target"].nunique() < 2:

            print("Skipping: only one class")
            continue

        print("Training rows:", len(fit_unseen))
        print("Evaluation rows:", len(evaluation))

        print(
            "Hallucination prevalence:",
            round(
                evaluation["target"].mean(),
                4
            )
        )

        (
            model,
            vectorizer,
            scaler,
            calibrator,
            threshold,
        ) = train_detector(
            fit_unseen,
            calibration_unseen,
            policy_unseen,
        )

        unseen_probabilities = predict(
            evaluation,
            model,
            vectorizer,
            scaler,
            calibrator,
        )

        pooled_probabilities = evaluation[
            "calibrated_probability"
        ].to_numpy()

        y = evaluation["target"].to_numpy()

        for method, scores, selected_threshold in [
            (
                "Pooled",
                pooled_probabilities,
                pooled_threshold,
            ),
            (
                "Unseen Generator",
                unseen_probabilities,
                threshold,
            ),
        ]:

            result = evaluate(
                generator,
                method,
                y,
                scores,
                selected_threshold,
            )

            all_results.append(result)

            print("\n" + method)

            print(
                f"ROC AUC: "
                f"{result['roc_auc']:.4f}"
            )

            print(
                f"Average precision: "
                f"{result['average_precision']:.4f}"
            )

            print(
                f"Calibration error: "
                f"{result['ece']:.4f}"
            )

            print(
                f"Risk at 50% coverage: "
                f"{result['risk_at_50_coverage']:.2%}"
            )

            print(
                f"Policy coverage: "
                f"{result['policy_coverage']:.2%}"
            )

            print(
                f"Policy risk: "
                f"{result['policy_risk']:.2%}"
            )

            for response_id, source_id, label, score in zip(
                evaluation["id"],
                evaluation["source_id"],
                y,
                scores,
            ):

                all_predictions.append({
                    "id": response_id,
                    "source_id": source_id,
                    "generator": generator,
                    "method": method,
                    "target": int(label),
                    "probability": float(score),
                    "threshold": float(
                        selected_threshold
                    ),
                    "accepted": bool(
                        score <= selected_threshold
                    ),
                })

    results = pd.DataFrame(all_results)

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print(
        results[
            [
                "generator",
                "method",
                "roc_auc",
                "average_precision",
                "risk_at_50_coverage",
                "policy_coverage",
                "policy_risk"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nMacro averages across generators:")

    print(
        results.groupby("method")[
            [
                "roc_auc",
                "average_precision",
                "brier_score",
                "ece",
                "risk_at_50_coverage",
            ]
        ].mean().round(4)
    )

    results.to_csv(
        RESULTS_DIR / "generator_generalization.csv",
        index=False,
    )

    pd.DataFrame(all_predictions).to_csv(
        RESULTS_DIR / "generator_predictions.csv",
        index=False,
    )

    print("\nResults saved successfully.")
    print("Official test set not evaluated.")


if __name__ == "__main__":
    main()
