
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    average_precision_score,
    log_loss,
)

from classical.baseline import (
    load_dataset,
    build_features,
    RESULTS_DIR,
    SEED,
)

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET_RISK = 0.10
MIN_ACCEPTED = 50
N_BOOTSTRAPS = 1000


# ==================== GROUP SPLITTING ====================

def group_split(df, test_size, seed):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed,
    )

    left, right = next(
        splitter.split(
            df,
            groups=df["source_id"]
        )
    )

    return (
        df.iloc[left].copy(),
        df.iloc[right].copy(),
    )


# ==================== MODEL FEATURES ====================

def fit_features(df):

    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )

    text = vectorizer.fit_transform(
        df["response"]
    )

    scaler = StandardScaler()

    evidence = scaler.fit_transform(
        build_features(df)
    )

    X = hstack([
        text,
        csr_matrix(evidence)
    ]).tocsr()

    return X, vectorizer, scaler


def transform_features(df, vectorizer, scaler):

    text = vectorizer.transform(
        df["response"]
    )

    evidence = scaler.transform(
        build_features(df)
    )

    return hstack([
        text,
        csr_matrix(evidence)
    ]).tocsr()


# ==================== CALIBRATION ERROR ====================

def expected_calibration_error(
    y, probabilities, n_bins=10
):

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    boundaries = np.linspace(
        0, 1, n_bins + 1
    )

    ece = 0.0

    for i in range(n_bins):

        low = boundaries[i]
        high = boundaries[i + 1]

        if i == n_bins - 1:

            mask = (
                (probabilities >= low)
                & (probabilities <= high)
            )

        else:

            mask = (
                (probabilities >= low)
                & (probabilities < high)
            )

        if mask.sum() == 0:
            continue

        predicted_risk = probabilities[mask].mean()
        observed_risk = y[mask].mean()

        ece += (
            mask.mean()
            * abs(predicted_risk - observed_risk)
        )

    return float(ece)


# ==================== CALIBRATION METRICS ====================

def calibration_metrics(name, y, probabilities):

    result = {
        "model": name,
        "roc_auc": roc_auc_score(
            y, probabilities
        ),
        "average_precision": average_precision_score(
            y, probabilities
        ),
        "brier_score": brier_score_loss(
            y, probabilities
        ),
        "log_loss": log_loss(
            y, probabilities
        ),
        "ece": expected_calibration_error(
            y, probabilities
        ),
    }

    print("\n" + name)

    for key, value in result.items():

        if key != "model":
            print(f"{key}: {value:.4f}")

    return result


# ==================== ABSTENTION THRESHOLD ====================

def select_threshold(y, probabilities):

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    best_threshold = -1.0
    best_coverage = 0.0

    for threshold in np.unique(probabilities):

        accepted = probabilities <= threshold

        count = int(accepted.sum())

        if count < MIN_ACCEPTED:
            continue

        risk = y[accepted].mean()
        coverage = accepted.mean()

        if (
            risk <= TARGET_RISK
            and coverage > best_coverage
        ):

            best_threshold = float(threshold)
            best_coverage = float(coverage)

    return best_threshold


def evaluate_policy(name, y, probabilities, threshold):

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    accepted = probabilities <= threshold

    count = int(accepted.sum())

    risk = (
        float(y[accepted].mean())
        if count > 0 else None
    )

    result = {
        "dataset": name,
        "threshold": float(threshold),
        "total_responses": len(y),
        "accepted_responses": count,
        "abstained_responses": len(y) - count,
        "coverage": float(accepted.mean()),
        "accepted_hallucination_rate": risk,
        "accepted_hallucinations": int(
            y[accepted].sum()
        ),
    }

    print("\n" + name)
    print("-" * 45)

    print("Risk threshold:", round(threshold, 4))
    print("Accepted:", count)
    print("Abstained:", len(y) - count)
    print(f"Coverage: {accepted.mean():.2%}")

    if risk is not None:

        print(
            "Accepted hallucination rate:",
            f"{risk:.2%}"
        )

    else:

        print("Accepted hallucination rate: undefined")

    return result


# ==================== BOOTSTRAP EXPERIMENT ====================

def risk_at_half_coverage(y, scores):

    y = np.asarray(y)
    scores = np.asarray(scores)

    order = np.argsort(
        scores,
        kind="stable"
    )

    accepted = order[
        :max(1, len(y) // 2)
    ]

    return float(y[accepted].mean())


def bootstrap_comparison():

    path = (
        RESULTS_DIR
        / "nli_predictions_full.csv"
    )

    df = pd.read_csv(path)

    group_indices = list(
        df.groupby("source_id").indices.values()
    )

    rng = np.random.default_rng(SEED)

    auc_differences = []
    risk_differences = []

    y = df["target"].to_numpy()

    classical = df[
        "combined_score"
    ].to_numpy()

    hybrid = df[
        "hybrid_score"
    ].to_numpy()

    print("\nRunning source-level bootstrap...")

    for _ in range(N_BOOTSTRAPS):

        chosen = rng.integers(
            0,
            len(group_indices),
            size=len(group_indices)
        )

        indices = np.concatenate([
            group_indices[i]
            for i in chosen
        ])

        sampled_y = y[indices]

        if len(np.unique(sampled_y)) < 2:
            continue

        auc_delta = (
            roc_auc_score(
                sampled_y,
                hybrid[indices]
            )
            - roc_auc_score(
                sampled_y,
                classical[indices]
            )
        )

        risk_delta = (
            risk_at_half_coverage(
                sampled_y,
                hybrid[indices]
            )
            - risk_at_half_coverage(
                sampled_y,
                classical[indices]
            )
        )

        auc_differences.append(auc_delta)
        risk_differences.append(risk_delta)

    results = []

    for metric, values, point in [
        (
            "ROC AUC difference",
            auc_differences,
            roc_auc_score(y, hybrid)
            - roc_auc_score(y, classical),
        ),
        (
            "Risk difference at 50% coverage",
            risk_differences,
            risk_at_half_coverage(y, hybrid)
            - risk_at_half_coverage(y, classical),
        ),
    ]:

        low, high = np.percentile(
            values,
            [2.5, 97.5]
        )

        results.append({
            "metric": metric,
            "difference": float(point),
            "ci_lower": float(low),
            "ci_upper": float(high),
        })

        print("\n" + metric)

        print(f"Hybrid - Classical: {point:.4f}")

        print(
            f"95% bootstrap interval: "
            f"[{low:.4f}, {high:.4f}]"
        )

        if low <= 0 <= high:

            print(
                "Interval includes zero: "
                "difference remains uncertain."
            )

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "bootstrap_comparison.csv",
        index=False,
    )


# ==================== MAIN ====================

def main():

    print("=" * 65)
    print("EvidenceGate - Experiment 03")
    print("Calibration and Selective Answering")
    print("=" * 65)

    df = load_dataset()

    # Reproduce original validation partition
    development, validation = group_split(
        df,
        test_size=0.20,
        seed=SEED,
    )

    # Divide development data into:
    # 70% fitting, 15% calibration, 15% policy selection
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

    partitions = {
        "fit": fit,
        "calibration": calibration,
        "policy": policy,
        "validation": validation,
    }

    seen = set()

    for name, partition in partitions.items():

        sources = set(partition["source_id"])

        assert not (
            seen & sources
        ), "Source leakage detected!"

        seen.update(sources)

        print(
            f"{name}: {len(partition)} responses "
            f"| {len(sources)} sources"
        )

    print("Source leakage check: PASSED")

    # Save the experimental split
    pd.concat([
        partition[["id", "source_id"]].assign(
            partition=name
        )
        for name, partition
        in partitions.items()
    ]).to_csv(
        RESULTS_DIR / "calibration_splits.csv",
        index=False,
    )

    print("\nTraining classical model...")

    X_fit, vectorizer, scaler = fit_features(fit)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED,
    )

    model.fit(
        X_fit,
        fit["target"]
    )

    # Fit Platt calibration on separate sources
    X_cal = transform_features(
        calibration,
        vectorizer,
        scaler,
    )

    calibration_logits = (
        model.decision_function(X_cal)
        .reshape(-1, 1)
    )

    calibrator = LogisticRegression(
        max_iter=1000,
        random_state=SEED,
    )

    calibrator.fit(
        calibration_logits,
        calibration["target"]
    )

    def calibrated_probabilities(X):

        logits = (
            model.decision_function(X)
            .reshape(-1, 1)
        )

        return calibrator.predict_proba(
            logits
        )[:, 1]

    # Choose policy threshold on separate partition
    X_policy = transform_features(
        policy,
        vectorizer,
        scaler,
    )

    policy_probabilities = (
        calibrated_probabilities(X_policy)
    )

    threshold = select_threshold(
        policy["target"],
        policy_probabilities,
    )

    # Evaluate on original validation partition
    X_val = transform_features(
        validation,
        vectorizer,
        scaler,
    )

    raw_probabilities = (
        model.predict_proba(X_val)[:, 1]
    )

    calibrated = calibrated_probabilities(
        X_val
    )

    y_val = validation["target"]

    results = [
        calibration_metrics(
            "Before calibration",
            y_val,
            raw_probabilities
        ),
        calibration_metrics(
            "After calibration",
            y_val,
            calibrated
        ),
    ]

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "calibration_metrics.csv",
        index=False,
    )

    policy_results = [
        evaluate_policy(
            "Policy selection partition",
            policy["target"],
            policy_probabilities,
            threshold,
        ),
        evaluate_policy(
            "Validation partition",
            y_val,
            calibrated,
            threshold,
        ),
    ]

    pd.DataFrame(policy_results).to_csv(
        RESULTS_DIR / "abstention_policy.csv",
        index=False,
    )

    validation_output = pd.DataFrame({
        "id": validation["id"].to_numpy(),
        "source_id": validation["source_id"].to_numpy(),
        "target": y_val.to_numpy(),
        "raw_probability": raw_probabilities,
        "calibrated_probability": calibrated,
        "accepted": calibrated <= threshold,
    })

    validation_output.to_csv(
        RESULTS_DIR / "calibrated_predictions.csv",
        index=False,
    )

    # Save our experimental model and decision policy
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "scaler": scaler,
            "model": model,
            "calibrator": calibrator,
            "threshold": threshold,
            "target_risk": TARGET_RISK,
        },
        MODEL_DIR / "evidencegate.joblib",
    )

    with open(
        RESULTS_DIR / "policy_config.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump({
            "target_risk": TARGET_RISK,
            "threshold": threshold,
            "minimum_accepted": MIN_ACCEPTED,
            "random_seed": SEED,
        }, f, indent=2)

    bootstrap_comparison()

    print("\nModel and results saved.")
    print("Official test set not evaluated.")


if __name__ == "__main__":
    main()
