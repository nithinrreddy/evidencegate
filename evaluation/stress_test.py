
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from classical.baseline import (
    load_dataset,
    RESULTS_DIR,
    SEED,
)

from classical.calibration import (
    MODEL_DIR,
)

from classical.risk_control import (
    predict_risk,
)

TARGET_RISK = 0.10


# ==================== DATA ====================

def load_partitions():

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

    return df


# ==================== EVIDENCE MODIFICATION ====================

def split_passages(text):

    passages = re.findall(
        r"\bpassage\s+\d+\s*:.*?"
        r"(?=\bpassage\s+\d+\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    return passages or [text]


def remove_half(text):

    passages = split_passages(text)

    if len(passages) > 1:

        return " ".join(
            passages[:max(1, len(passages) // 2)]
        )

    words = text.split()

    return " ".join(
        words[:len(words) // 2]
    )


def reverse_passages(text):

    return " ".join(
        reversed(split_passages(text))
    )


# ==================== STRESS TEST ====================

def run_stress_test(validation, checkpoint):

    rng = np.random.default_rng(SEED)

    source_evidence = (
        validation[
            ["source_id", "evidence"]
        ]
        .drop_duplicates("source_id")
        .set_index("source_id")["evidence"]
        .to_dict()
    )

    sources = list(source_evidence.keys())

    shuffled = rng.permutation(sources)

    # Circular assignment guarantees different source
    replacement_map = {
        shuffled[i]: source_evidence[
            shuffled[(i + 1) % len(shuffled)]
        ]
        for i in range(len(shuffled))
    }

    scenarios = {
        "Original Evidence": validation["evidence"],
        "Reordered Passages": validation[
            "evidence"
        ].apply(reverse_passages),
        "Half Evidence Removed": validation[
            "evidence"
        ].apply(remove_half),
        "Different Source": validation[
            "source_id"
        ].map(replacement_map),
        "No Evidence": pd.Series(
            [""] * len(validation),
            index=validation.index,
        ),
    }

    original_scores = predict_risk(
        validation,
        checkpoint,
    )

    threshold = checkpoint["threshold"]

    results = []
    predictions = []

    print("\nEVIDENCE STRESS TEST")
    print("=" * 65)

    for scenario, evidence in scenarios.items():

        modified = validation.copy()

        modified["evidence"] = evidence

        scores = predict_risk(
            modified,
            checkpoint,
        )

        change = scores - original_scores

        originally_accepted = (
            original_scores <= threshold
        )

        now_accepted = scores <= threshold

        newly_abstained = (
            originally_accepted
            & ~now_accepted
        )

        result = {
            "scenario": scenario,
            "responses": len(modified),
            "mean_risk_score": float(scores.mean()),
            "mean_risk_change": float(change.mean()),
            "risk_increased_fraction": float(
                (change > 1e-8).mean()
            ),
            "mean_absolute_change": float(
                np.abs(change).mean()
            ),
            "coverage": float(
                now_accepted.mean()
            ),
            "newly_abstained": int(
                newly_abstained.sum()
            ),
        }

        results.append(result)

        predictions.append(
            pd.DataFrame({
                "id": modified["id"].to_numpy(),
                "source_id": modified[
                    "source_id"
                ].to_numpy(),
                "scenario": scenario,
                "original_risk": original_scores,
                "modified_risk": scores,
                "risk_change": change,
                "accepted": now_accepted,
            })
        )

        print("\n" + scenario)

        for metric, value in result.items():

            if metric != "scenario":

                print(f"{metric}: {value:.4f}")

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "stress_test_results.csv",
        index=False,
    )

    pd.concat(
        predictions,
        ignore_index=True
    ).to_csv(
        RESULTS_DIR / "stress_test_predictions.csv",
        index=False,
    )


# ==================== GENERATOR ABLATION ====================

def generator_only_baseline(
    fit,
    policy,
    validation,
    checkpoint
):

    # Score based solely on training prevalence
    rates = fit.groupby(
        "model"
    )["target"].mean()

    overall_rate = float(
        fit["target"].mean()
    )

    scores = validation[
        "model"
    ].map(rates).fillna(
        overall_rate
    ).to_numpy()

    learned_scores = predict_risk(
        validation,
        checkpoint,
    )

    y = validation["target"].to_numpy()

    rows = []

    print("\nGENERATOR-IDENTITY ABLATION")
    print("=" * 65)

    for method, probabilities in [
        (
            "Generator Identity Only",
            scores,
        ),
        (
            "Learned Classical Detector",
            learned_scores,
        ),
    ]:

        auc = roc_auc_score(
            y,
            probabilities
        )

        ap = average_precision_score(
            y,
            probabilities
        )

        rows.append({
            "method": method,
            "roc_auc": auc,
            "average_precision": ap,
        })

        print("\n" + method)
        print(f"ROC AUC: {auc:.4f}")
        print(f"Average precision: {ap:.4f}")

    # Select generators solely by observed
    # prevalence on the policy partition
    policy_rates = policy.groupby(
        "model"
    )["target"].mean()

    allowed = set(
        policy_rates[
            policy_rates <= TARGET_RISK
        ].index
    )

    accepted = validation[
        "model"
    ].isin(allowed).to_numpy()

    accepted_count = int(accepted.sum())

    risk = (
        float(y[accepted].mean())
        if accepted_count > 0
        else np.nan
    )

    print("\nGENERATOR-ONLY DECISION POLICY")

    print("Allowed generators:", sorted(allowed))

    print("Accepted:", accepted_count)

    print(
        f"Coverage: {accepted.mean():.2%}"
    )

    print(
        f"Accepted hallucination rate: {risk:.2%}"
    )

    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "generator_ablation.csv",
        index=False,
    )

    pd.DataFrame([{
        "policy": "Generator Identity Only",
        "accepted": accepted_count,
        "coverage": float(accepted.mean()),
        "accepted_risk": risk,
        "allowed_generators": ", ".join(
            sorted(allowed)
        ),
    }]).to_csv(
        RESULTS_DIR / "generator_only_policy.csv",
        index=False,
    )


# ==================== MAIN ====================

def main():

    print("=" * 65)
    print("EvidenceGate - Experiment 06")
    print("Evidence Robustness and Generator Ablation")
    print("=" * 65)

    df = load_partitions()

    fit = df[
        df["partition"] == "fit"
    ].copy()

    policy = df[
        df["partition"] == "policy"
    ].copy()

    validation = df[
        df["partition"] == "validation"
    ].copy()

    assert not (
        set(fit["source_id"])
        & set(validation["source_id"])
    )

    checkpoint = joblib.load(
        MODEL_DIR / "evidencegate.joblib"
    )

    print("Validation responses:", len(validation))

    run_stress_test(
        validation,
        checkpoint
    )

    generator_only_baseline(
        fit,
        policy,
        validation,
        checkpoint,
    )

    print("\nExperiment completed.")
    print("Results saved successfully.")
    print("Official test set not evaluated.")


if __name__ == "__main__":
    main()
