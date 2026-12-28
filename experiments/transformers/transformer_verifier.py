
import argparse
import os
import re
import time

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from classical.baseline import (
    load_dataset,
    tokenize,
    RESULTS_DIR,
    SEED,
)

# ==================== CONFIGURATION ====================

MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"

DEVICE = torch.device("cpu")

BATCH_SIZE = 16
MAX_LENGTH = 256
TOP_K = 2
MAX_CLAIMS = 6

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)

# Verified label order from model documentation
CONTRADICTION = 0
ENTAILMENT = 1
NEUTRAL = 2


# ==================== TEXT PROCESSING ====================

def split_claims(response):

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        response
    )

    claims = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return claims[:MAX_CLAIMS]


def chunk_evidence(evidence,
                   chunk_size=110,
                   overlap=25):

    passages = re.split(
        r"(?i)\bpassage\s+\d+\s*:",
        evidence
    )

    chunks = []

    for passage in passages:

        words = passage.split()

        for start in range(
            0, len(words),
            chunk_size - overlap
        ):

            chunk = " ".join(
                words[start:start + chunk_size]
            )

            if chunk.strip():
                chunks.append(chunk)

            if start + chunk_size >= len(words):
                break

    return chunks or [""]


# ==================== EVIDENCE RETRIEVAL ====================

def retrieve_evidence(claim, chunks):

    claim_words = set(tokenize(claim))

    scores = []

    for chunk in chunks:

        chunk_words = set(tokenize(chunk))

        similarity = len(
            claim_words & chunk_words
        ) / max(len(claim_words), 1)

        scores.append(similarity)

    indices = np.argsort(
        -np.asarray(scores),
        kind="stable"
    )[:TOP_K]

    return [chunks[i] for i in indices]


# ==================== NLI MODEL ====================

class EvidenceVerifier:

    def __init__(self):

        print("Loading pretrained MiniLM...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(MODEL_NAME)
            .to(DEVICE)
        )

        self.model.eval()

        print("Model loaded successfully.")
        print("Device:", DEVICE)

    @torch.inference_mode()
    def predict_pairs(self, pairs):

        results = []

        for start in range(0, len(pairs), BATCH_SIZE):

            batch = pairs[start:start + BATCH_SIZE]

            premises = [p[0] for p in batch]
            hypotheses = [p[1] for p in batch]

            inputs = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(DEVICE)

            logits = self.model(**inputs).logits

            probabilities = torch.softmax(
                logits,
                dim=-1
            )

            results.extend(
                probabilities.cpu().numpy()
            )

        return np.asarray(results)


# ==================== SELECT VALIDATION DATA ====================

def load_validation_data(groups):

    df = load_dataset()

    predictions = pd.read_csv(
        RESULTS_DIR / "validation_predictions.csv",
        dtype={
            "id": str,
            "source_id": str,
        },
    )

    df["id"] = df["id"].astype(str)
    df["source_id"] = df["source_id"].astype(str)

    df = df.merge(
        predictions[
            [
                "id",
                "source_id",
                "target",
                "combined_score",
            ]
        ],
        on=["id", "source_id"],
        suffixes=("", "_saved"),
        validate="one_to_one",
    )

    assert (
        df["target"] == df["target_saved"]
    ).all()

    source_ids = sorted(
        df["source_id"].unique()
    )

    rng = np.random.default_rng(SEED)

    if groups > 0 and groups < len(source_ids):

        selected_sources = rng.choice(
            source_ids,
            size=groups,
            replace=False,
        )

        df = df[
            df["source_id"].isin(selected_sources)
        ]

    return df.reset_index(drop=True)


# ==================== BUILD VERIFICATION PAIRS ====================

def prepare_pairs(df):

    pairs = []
    response_claims = []

    for row in df.itertuples():

        chunks = chunk_evidence(row.evidence)
        claims = split_claims(row.response)

        claim_pair_indices = []

        for claim in claims:

            evidence_chunks = retrieve_evidence(
                claim,
                chunks
            )

            indices = []

            for evidence_chunk in evidence_chunks:

                indices.append(len(pairs))

                # Evidence = premise
                # AI-generated claim = hypothesis
                pairs.append(
                    (evidence_chunk, claim)
                )

            claim_pair_indices.append(indices)

        response_claims.append(
            claim_pair_indices
        )

    return pairs, response_claims


# ==================== RESPONSE RISK ====================

def aggregate_scores(
    probabilities,
    response_claims
):

    results = []

    for claim_indices in response_claims:

        entailment_scores = []
        contradiction_scores = []

        for indices in claim_indices:

            claim_probs = probabilities[indices]

            # Strongest evidence supporting a claim
            best_entailment = float(
                claim_probs[:, ENTAILMENT].max()
            )

            strongest_contradiction = float(
                claim_probs[:, CONTRADICTION].max()
            )

            entailment_scores.append(
                best_entailment
            )

            contradiction_scores.append(
                strongest_contradiction
            )

        if not entailment_scores:

            results.append({
                "mean_entailment": 0.0,
                "min_entailment": 0.0,
                "max_contradiction": 0.0,
                "nli_risk": 1.0,
                "claims_checked": 0,
            })

            continue

        # Risk is driven by the least-supported claim
        risk = 1.0 - min(entailment_scores)

        results.append({
            "mean_entailment": np.mean(
                entailment_scores
            ),
            "min_entailment": min(
                entailment_scores
            ),
            "max_contradiction": max(
                contradiction_scores
            ),
            "nli_risk": risk,
            "claims_checked": len(
                entailment_scores
            ),
        })

    return pd.DataFrame(results)


# ==================== EVALUATION ====================

def evaluate(name, y, scores):

    y = np.asarray(y)
    scores = np.asarray(scores)

    auc = roc_auc_score(y, scores)

    ap = average_precision_score(
        y,
        scores
    )

    ordered = np.argsort(
        scores,
        kind="stable"
    )

    accepted = ordered[
        :max(1, len(y) // 2)
    ]

    risk_at_50 = y[accepted].mean()

    print("\n" + name)
    print("-" * 45)

    print(f"ROC AUC: {auc:.4f}")
    print(f"Average precision: {ap:.4f}")

    print(
        f"Hallucination rate at 50% coverage: "
        f"{risk_at_50:.2%}"
    )

    return {
        "model": name,
        "roc_auc": auc,
        "average_precision": ap,
        "risk_at_50_coverage": risk_at_50,
    }


# ==================== MAIN ====================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--groups",
        type=int,
        default=25,
        help="Number of validation sources; 0 for all"
    )

    args = parser.parse_args()

    start_time = time.time()

    print("=" * 65)
    print("EvidenceGate - Experiment 02")
    print("Transformer-Based Evidence Verification")
    print("=" * 65)

    df = load_validation_data(args.groups)

    print("\nValidation responses:", len(df))
    print("Validation sources:", df["source_id"].nunique())

    print(
        "Hallucination prevalence:",
        round(df["target"].mean(), 4)
    )

    if df["target"].nunique() < 2:
        raise ValueError(
            "Both classes are needed for evaluation."
        )

    pairs, response_claims = prepare_pairs(df)

    print("Total NLI pairs:", len(pairs))

    verifier = EvidenceVerifier()

    probabilities = []

    print("\nStarting NLI inference...")

    progress_size = 128

    for start in range(
        0, len(pairs), progress_size
    ):

        batch = pairs[
            start:start + progress_size
        ]

        output = verifier.predict_pairs(batch)

        probabilities.extend(output)

        completed = min(
            start + progress_size,
            len(pairs)
        )

        elapsed = time.time() - start_time

        print(
            f"Processed {completed}/{len(pairs)} "
            f"pairs | {elapsed:.1f}s",
            flush=True
        )

    probabilities = np.asarray(probabilities)

    scores = aggregate_scores(
        probabilities,
        response_claims
    )

    output = pd.concat(
        [
            df[
                [
                    "id",
                    "source_id",
                    "model",
                    "target",
                    "combined_score",
                ]
            ].reset_index(drop=True),
            scores,
        ],
        axis=1,
    )

    # Fixed exploratory fusion, not calibrated
    output["hybrid_score"] = (
        0.5 * output["combined_score"]
        + 0.5 * output["nli_risk"]
    )

    y = output["target"]

    results = [
        evaluate(
            "Classical Combined Model",
            y,
            output["combined_score"],
        ),
        evaluate(
            "MiniLM NLI",
            y,
            output["nli_risk"],
        ),
        evaluate(
            "Classical + NLI Hybrid",
            y,
            output["hybrid_score"],
        ),
    ]

    results_df = pd.DataFrame(results)

    print("\nFINAL COMPARISON")
    print(
        results_df.round(4)
        .to_string(index=False)
    )

    suffix = (
        "full" if args.groups == 0
        else f"pilot_{args.groups}"
    )

    results_df.to_csv(
        RESULTS_DIR / f"nli_comparison_{suffix}.csv",
        index=False,
    )

    output.to_csv(
        RESULTS_DIR / f"nli_predictions_{suffix}.csv",
        index=False,
    )

    print(
        "\nTotal execution time:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("Results saved successfully.")
    print("Official test set not evaluated.")


if __name__ == "__main__":
    main()
