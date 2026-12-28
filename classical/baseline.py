
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    classification_report,
    brier_score_loss,
)

# ===================== CONFIGURATION =====================

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "external" / "RAGTruth"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# ===================== DATA LOADING =====================

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return pd.DataFrame(
            json.loads(line)
            for line in f
            if line.strip()
        )


def load_dataset():

    response_path = next(
        DATA_DIR.rglob("response.jsonl")
    )

    source_path = next(
        DATA_DIR.rglob("source_info.jsonl")
    )

    responses = read_jsonl(response_path)
    sources = read_jsonl(source_path)

    print("Original responses:", len(responses))
    print("Original sources:", len(sources))

    # Preserve the official held-out test set
    responses = responses[
        responses["split"] == "train"
    ].copy()

    # Focus on completed responses
    responses = responses[
        responses["quality"] == "good"
    ].copy()

    # Merge each response with its supporting evidence
    responses["source_id"] = responses["source_id"].astype(str)
    sources["source_id"] = sources["source_id"].astype(str)

    df = responses.merge(
        sources[["source_id", "task_type", "source_info"]],
        on="source_id",
        how="inner",
        validate="many_to_one",
    )

    # Focus specifically on question answering
    df = df[df["task_type"] == "QA"].copy()

    # Binary hallucination classification
    df["target"] = df["labels"].apply(
        lambda labels: int(len(labels) > 0)
    )

    df["question"] = df["source_info"].apply(
        lambda x: str(x.get("question", ""))
    )

    df["evidence"] = df["source_info"].apply(
        lambda x: (
            x.get("passages", "")
            if isinstance(x.get("passages", ""), str)
            else json.dumps(
                x.get("passages", ""),
                ensure_ascii=False
            )
        )
    )

    df["response"] = df["response"].fillna("").astype(str)

    df = df.reset_index(drop=True)

    return df


# ===================== FEATURE ENGINEERING =====================

def tokenize(text):
    return re.findall(
        r"\b\w+\b",
        str(text).lower()
    )


def extract_numbers(text):
    return set(re.findall(
        r"\d+(?:[.,]\d+)*",
        str(text)
    ))


def calculate_features(response, evidence, question):

    response_tokens = tokenize(response)
    evidence_tokens = tokenize(evidence)
    question_tokens = tokenize(question)

    response_words = set(response_tokens)
    evidence_words = set(evidence_tokens)
    question_words = set(question_tokens)

    # How much of the answer appears in the evidence?
    evidence_overlap = len(
        response_words & evidence_words
    ) / max(len(response_words), 1)

    # How many answer words do not appear in evidence?
    unsupported_word_fraction = len(
        response_words - evidence_words
    ) / max(len(response_words), 1)

    # Jaccard similarity
    union = response_words | evidence_words

    jaccard = len(
        response_words & evidence_words
    ) / max(len(union), 1)

    # Question and answer overlap
    question_overlap = len(
        question_words & response_words
    ) / max(len(question_words), 1)

    # Identify numerical claims absent from evidence
    response_numbers = extract_numbers(response)
    evidence_numbers = extract_numbers(evidence)

    unsupported_numbers = len(
        response_numbers - evidence_numbers
    )

    # Answer bigrams
    response_bigrams = set(zip(
        response_tokens,
        response_tokens[1:]
    ))

    evidence_bigrams = set(zip(
        evidence_tokens,
        evidence_tokens[1:]
    ))

    bigram_overlap = len(
        response_bigrams & evidence_bigrams
    ) / max(len(response_bigrams), 1)

    # Sentence-level evidence coverage
    sentences = [
        s for s in re.split(r"[.!?]+", response)
        if s.strip()
    ]

    sentence_scores = []

    for sentence in sentences:

        words = set(tokenize(sentence))

        score = len(
            words & evidence_words
        ) / max(len(words), 1)

        sentence_scores.append(score)

    return [
        evidence_overlap,
        unsupported_word_fraction,
        jaccard,
        question_overlap,
        unsupported_numbers,
        bigram_overlap,
        min(sentence_scores, default=0),
        np.mean(sentence_scores) if sentence_scores else 0,
        len(response_tokens),
        len(evidence_tokens),
        len(sentences),
        len(response_words) / max(len(response_tokens), 1),
    ]


def build_features(df):

    features = [
        calculate_features(response, evidence, question)
        for response, evidence, question in zip(
            df["response"],
            df["evidence"],
            df["question"],
        )
    ]

    return np.asarray(features, dtype=np.float32)


# ===================== EVALUATION =====================

def evaluate(name, model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    results = {
        "model": name,
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions, average="macro"
        ),
        "hallucination_f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(
            y, probabilities
        ),
        "brier_score": brier_score_loss(
            y, probabilities
        ),
    }

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=[
            "No annotated hallucination",
            "Hallucination",
        ],
        zero_division=0,
    ))

    for metric, value in results.items():

        if metric != "model":
            print(f"{metric}: {value:.4f}")

    return results, probabilities


def risk_coverage(y, probabilities):

    y = np.asarray(y)

    # Lowest predicted hallucination risk first
    order = np.argsort(probabilities, kind="stable")

    rows = []

    print("\nRisk-Coverage Analysis")
    print("-" * 45)

    for coverage in [0.25, 0.50, 0.75, 0.90, 1.0]:

        n = max(1, int(len(y) * coverage))

        accepted = order[:n]

        risk = float(y[accepted].mean())

        actual_coverage = n / len(y)

        print(
            f"Coverage: {actual_coverage:6.1%} | "
            f"Hallucination rate: {risk:6.2%}"
        )

        rows.append({
            "coverage": actual_coverage,
            "hallucination_rate": risk,
            "accepted_responses": n,
        })

    return pd.DataFrame(rows)


# ===================== MAIN =====================

def main():

    start_time = time.time()

    print("=" * 65)
    print("EvidenceGate - Experiment 01")
    print("Response-only vs Evidence-aware Classification")
    print("=" * 65)

    df = load_dataset()

    print("\nUsable QA responses:", len(df))
    print("Unique sources:", df["source_id"].nunique())

    print("\nLabel distribution:")
    print(df["target"].value_counts())

    print("\nGenerator distribution:")
    print(df["model"].value_counts())

    # Prevent responses sharing the same evidence
    # from appearing across train and validation.

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SEED,
    )

    train_idx, val_idx = next(
        splitter.split(
            df,
            groups=df["source_id"]
        )
    )

    train = df.iloc[train_idx].copy()
    val = df.iloc[val_idx].copy()

    assert not (
        set(train["source_id"])
        & set(val["source_id"])
    ), "Data leakage detected!"

    print("\nTraining rows:", len(train))
    print("Validation rows:", len(val))
    print("Source leakage check: PASSED")

    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()

    all_results = []

    # -------------------------------------------------
    # MODEL 0: MAJORITY CLASS BASELINE
    # -------------------------------------------------

    dummy = DummyClassifier(
        strategy="most_frequent"
    )

    X_dummy_train = np.zeros((len(train), 1))
    X_dummy_val = np.zeros((len(val), 1))

    dummy.fit(X_dummy_train, y_train)

    result, _ = evaluate(
        "Majority Class",
        dummy,
        X_dummy_val,
        y_val,
    )

    all_results.append(result)

    # -------------------------------------------------
    # TF-IDF FEATURE EXTRACTION
    # -------------------------------------------------

    print("\nBuilding TF-IDF features...")

    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )

    X_text_train = vectorizer.fit_transform(
        train["response"]
    )

    X_text_val = vectorizer.transform(
        val["response"]
    )

    # -------------------------------------------------
    # MODEL 1: RESPONSE-ONLY CLASSIFIER
    # -------------------------------------------------

    print("\nTraining response-only classifier...")

    response_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
    )

    response_model.fit(X_text_train, y_train)

    result, response_probabilities = evaluate(
        "TF-IDF Response Only",
        response_model,
        X_text_val,
        y_val,
    )

    all_results.append(result)

    # -------------------------------------------------
    # EVIDENCE-BASED FEATURES
    # -------------------------------------------------

    print("\nExtracting evidence features...")

    X_evidence_train = build_features(train)
    X_evidence_val = build_features(val)

    scaler = StandardScaler()

    X_evidence_train = scaler.fit_transform(
        X_evidence_train
    )

    X_evidence_val = scaler.transform(
        X_evidence_val
    )

    # -------------------------------------------------
    # MODEL 2: EVIDENCE FEATURES ONLY
    # -------------------------------------------------

    print("\nTraining evidence-only classifier...")

    evidence_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
    )

    evidence_model.fit(
        X_evidence_train,
        y_train
    )

    result, evidence_probabilities = evaluate(
        "Evidence Features Only",
        evidence_model,
        X_evidence_val,
        y_val,
    )

    all_results.append(result)

    # -------------------------------------------------
    # MODEL 3: COMBINED FEATURES
    # -------------------------------------------------

    print("\nTraining combined classifier...")

    X_combined_train = hstack([
        X_text_train,
        csr_matrix(X_evidence_train),
    ]).tocsr()

    X_combined_val = hstack([
        X_text_val,
        csr_matrix(X_evidence_val),
    ]).tocsr()

    combined_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
    )

    combined_model.fit(
        X_combined_train,
        y_train
    )

    result, combined_probabilities = evaluate(
        "TF-IDF + Evidence Features",
        combined_model,
        X_combined_val,
        y_val,
    )

    all_results.append(result)

    # -------------------------------------------------
    # SAVE RESULTS
    # -------------------------------------------------

    results_df = pd.DataFrame(all_results)

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(results_df.round(4).to_string(index=False))

    results_df.to_csv(
        RESULTS_DIR / "baseline_comparison.csv",
        index=False,
    )

    validation_predictions = pd.DataFrame({
        "id": val["id"].to_numpy(),
        "source_id": val["source_id"].to_numpy(),
        "generator": val["model"].to_numpy(),
        "target": y_val,
        "response_only_score": response_probabilities,
        "evidence_only_score": evidence_probabilities,
        "combined_score": combined_probabilities,
    })

    validation_predictions.to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=False,
    )

    risk_df = risk_coverage(
        y_val,
        combined_probabilities
    )

    risk_df.to_csv(
        RESULTS_DIR / "risk_coverage.csv",
        index=False,
    )

    print("\nResults saved to:", RESULTS_DIR)

    print(
        f"Total execution time: "
        f"{time.time() - start_time:.2f} seconds"
    )

    print("\nOfficial test set not evaluated.")


if __name__ == "__main__":
    main()
