
import hashlib
import json
import subprocess

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    classification_report,
)

from classical.baseline import (
    DATA_DIR,
    RESULTS_DIR,
    SEED,
    read_jsonl,
    load_dataset,
)

from classical.calibration import (
    MODEL_DIR,
    expected_calibration_error,
    risk_at_half_coverage,
)

from classical.risk_control import (
    predict_risk,
    evaluate_policy,
)

# ==================== OFFICIAL TEST DATA ====================

def load_official_test():

    response_path = next(
        DATA_DIR.rglob("response.jsonl")
    )

    source_path = next(
        DATA_DIR.rglob("source_info.jsonl")
    )

    responses = read_jsonl(response_path)
    sources = read_jsonl(source_path)

    responses["source_id"] = (
        responses["source_id"].astype(str)
    )

    sources["source_id"] = (
        sources["source_id"].astype(str)
    )

    train_sources = set(
        responses.loc[
            responses["split"] == "train",
            "source_id"
        ]
    )

    test = responses[
        (responses["split"] == "test")
        & (responses["quality"] == "good")
    ].copy()

    test = test.merge(
        sources[
            [
                "source_id",
                "task_type",
                "source_info"
            ]
        ],
        on="source_id",
        validate="many_to_one",
    )

    test = test[
        test["task_type"] == "QA"
    ].copy()

    assert not (
        train_sources
        & set(test["source_id"])
    ), "Official train-test source overlap detected!"

    test["target"] = test["labels"].apply(
        lambda labels: int(len(labels) > 0)
    )

    test["question"] = test["source_info"].apply(
        lambda x: str(x.get("question", ""))
    )

    test["evidence"] = test["source_info"].apply(
        lambda x: (
            x.get("passages", "")
            if isinstance(
                x.get("passages", ""),
                str
            )
            else json.dumps(
                x.get("passages", ""),
                ensure_ascii=False,
            )
        )
    )

    test["response"] = (
        test["response"].fillna("").astype(str)
    )

    return test.reset_index(drop=True)


# ==================== CLASSIFICATION METRICS ====================

def evaluate_detector(
    name,
    y,
    probabilities
):

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    result = {
        "model": name,
        "accuracy": accuracy_score(
            y, predictions
        ),
        "macro_f1": f1_score(
            y,
            predictions,
            average="macro"
        ),
        "hallucination_f1": f1_score(
            y,
            predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y,
            probabilities
        ),
        "average_precision": average_precision_score(
            y,
            probabilities
        ),
        "brier_score": brier_score_loss(
            y,
            probabilities
        ),
        "ece": expected_calibration_error(
            y,
            probabilities
        ),
        "risk_at_50_coverage": risk_at_half_coverage(
            y,
            probabilities
        ),
    }

    print("\n" + name)
    print("-" * 65)

    print(classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=[
            "No annotated hallucination",
            "Hallucination"
        ],
        zero_division=0,
    ))

    for key, value in result.items():

        if key != "model":

            print(f"{key}: {value:.4f}")

    return result


# ==================== GENERATOR BASELINE ====================

def get_generator_baseline():

    development = load_dataset()

    development["id"] = (
        development["id"].astype(str)
    )

    splits = pd.read_csv(
        RESULTS_DIR / "calibration_splits.csv",
        dtype={"id": str},
    )

    development = development.merge(
        splits[["id", "partition"]],
        on="id",
        validate="one_to_one",
    )

    fit = development[
        development["partition"] == "fit"
    ]

    policy = development[
        development["partition"] == "policy"
    ]

    prevalence = fit.groupby(
        "model"
    )["target"].mean()

    overall = float(
        fit["target"].mean()
    )

    policy_rates = policy.groupby(
        "model"
    )["target"].mean()

    allowed = set(
        policy_rates[
            policy_rates <= 0.10
        ].index
    )

    return prevalence, overall, allowed


# ==================== BOOTSTRAP INTERVALS ====================

def bootstrap_policy_risk(predictions):

    rng = np.random.default_rng(SEED)

    results = []

    for name, df in predictions.groupby(
        "policy"
    ):

        df = df.reset_index(drop=True)

        indices = list(
            df.groupby("source_id").indices.values()
        )

        y = df["target"].to_numpy()

        accepted = df[
            "accepted"
        ].to_numpy(dtype=bool)

        risk_samples = []
        coverage_samples = []

        for _ in range(1000):

            selected = rng.integers(
                0,
                len(indices),
                size=len(indices)
            )

            sampled = np.concatenate([
                indices[i]
                for i in selected
            ])

            mask = accepted[sampled]

            coverage_samples.append(
                mask.mean()
            )

            if mask.any():

                risk_samples.append(
                    y[sampled][mask].mean()
                )

        results.append({
            "policy": name,
            "coverage_ci_lower": np.percentile(
                coverage_samples, 2.5
            ),
            "coverage_ci_upper": np.percentile(
                coverage_samples, 97.5
            ),
            "risk_ci_lower": (
                np.percentile(risk_samples, 2.5)
                if risk_samples else np.nan
            ),
            "risk_ci_upper": (
                np.percentile(risk_samples, 97.5)
                if risk_samples else np.nan
            ),
        })

    return pd.DataFrame(results)


# ==================== REPRODUCIBILITY ====================

def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==================== MAIN ====================

def main():

    print("=" * 65)
    print("EvidenceGate - Experiment 07")
    print("OFFICIAL HELD-OUT TEST EVALUATION")
    print("=" * 65)

    model_path = (
        MODEL_DIR / "evidencegate.joblib"
    )

    policy_path = (
        RESULTS_DIR / "generator_policy.json"
    )

    checkpoint = joblib.load(model_path)

    with open(
        policy_path,
        encoding="utf-8"
    ) as f:

        policy_config = json.load(f)

    test = load_official_test()

    print("\nOfficial test responses:", len(test))
    print("Unique sources:", test["source_id"].nunique())
    print("Train-test source leakage check: PASSED")

    print("\nLabel distribution:")
    print(test["target"].value_counts())

    print(
        "Hallucination prevalence:",
        f"{test['target'].mean():.2%}"
    )

    test["probability"] = predict_risk(
        test,
        checkpoint,
    )

    prevalence, overall, allowed = (
        get_generator_baseline()
    )

    test["generator_score"] = test[
        "model"
    ].map(prevalence).fillna(overall)

    metrics = [
        evaluate_detector(
            "Generator Identity Only",
            test["target"],
            test["generator_score"],
        ),
        evaluate_detector(
            "EvidenceGate Classical",
            test["target"],
            test["probability"],
        ),
    ]

    pd.DataFrame(metrics).to_csv(
        RESULTS_DIR / "official_test_metrics.csv",
        index=False,
    )

    # Evaluate previously frozen policies
    all_results = []
    all_predictions = []

    for name, thresholds in (
        policy_config["policies"].items()
    ):

        result, predictions = evaluate_policy(
            test,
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

    # Generator-only policy comparator
    generator_df = test.copy()

    generator_df["probability"] = (
        generator_df["generator_score"]
    )

    generator_thresholds = {
        generator: (
            1.0 if generator in allowed
            else -1.0
        )
        for generator in test["model"].unique()
    }

    result, predictions = evaluate_policy(
        generator_df,
        "Generator Identity Only",
        generator_thresholds,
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
        ignore_index=True,
    )

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    results.to_csv(
        RESULTS_DIR / "official_test_policies.csv",
        index=False,
    )

    predictions.to_csv(
        RESULTS_DIR / "official_test_predictions.csv",
        index=False,
    )

    intervals = bootstrap_policy_risk(
        predictions
    )

    intervals.to_csv(
        RESULTS_DIR / "official_test_intervals.csv",
        index=False,
    )

    print("\nOVERALL HELD-OUT POLICY RESULTS")

    print(
        results[
            results["generator"] == "ALL"
        ].round(4).to_string(index=False)
    )

    print("\n95% SOURCE-BOOTSTRAP INTERVALS")

    print(
        intervals.round(4).to_string(index=False)
    )

    manifest = {
        "dataset": "RAGTruth",
        "task": "QA",
        "split": "official test",
        "quality_filter": "good",
        "test_responses": len(test),
        "test_sources": test["source_id"].nunique(),
        "model_sha256": sha256_file(model_path),
        "policy_sha256": sha256_file(policy_path),
        "seed": SEED,
    }

    with open(
        RESULTS_DIR / "official_test_manifest.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(manifest, f, indent=2)

    print("\nOfficial test evaluation completed.")
    print("No parameters were fitted on official test data.")
    print("Results saved successfully.")


if __name__ == "__main__":
    main()
