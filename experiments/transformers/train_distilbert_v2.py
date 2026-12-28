import argparse
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score
)

from experiments.transformers.v2_dataset import (
    MODEL_NAME,
    load_data,
    EvidenceDataset,
    collate_batch
)


# 1. Train for one epoch
def train_one_epoch(model, loader, optimizer, device):

    model.train()

    total_loss = 0
    total_examples = 0

    for step, batch in enumerate(loader):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        batch_size = batch["labels"].size(0)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

        if (step + 1) % 20 == 0:
            print(
                f"Batch {step + 1}/{len(loader)} "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / total_examples


# 2. Evaluate model
def evaluate(model, loader, device):

    model.eval()

    all_labels = []
    all_scores = []

    total_loss = 0
    total_examples = 0

    with torch.no_grad():

        for batch in loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            scores = probabilities[:, 1]

            all_scores.extend(scores.cpu().tolist())

            all_labels.extend(
                batch["labels"].cpu().tolist()
            )

            batch_size = batch["labels"].size(0)

            total_loss += outputs.loss.item() * batch_size
            total_examples += batch_size

    predictions = [
        int(score >= 0.5)
        for score in all_scores
    ]

    metrics = {
        "loss": total_loss / total_examples,
        "accuracy": accuracy_score(all_labels, predictions),
        "macro_f1": f1_score(all_labels, predictions, average="macro"),
        "roc_auc": roc_auc_score(all_labels, all_scores),
        "average_precision": average_precision_score(
            all_labels, all_scores
        ),
        "precision": precision_score(
            all_labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            all_labels, predictions, zero_division=0
        )
    }

    return metrics, all_scores


# 3. Main training function
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)

    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    train, validation = load_data()

    # Small balanced sample for testing the training pipeline
    if args.smoke:

        train = pd.concat([
            train[train["target"] == label].sample(
                n=16,
                random_state=42
            )
            for label in [0, 1]
        ], ignore_index=True)

        validation = pd.concat([
            validation[validation["target"] == label].sample(
                n=8,
                random_state=42
            )
            for label in [0, 1]
        ], ignore_index=True)

        args.epochs = 1
        args.batch_size = 2

    elif device.type == "cpu":

        print("Full training on CPU may be very slow.")
        print("Run --smoke first or use a GPU.")
        return

    print("Training examples:", len(train))
    print("Validation examples:", len(validation))

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    model = model.to(device)

    # Create datasets
    train_dataset = EvidenceDataset(train)
    val_dataset = EvidenceDataset(validation)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, tokenizer)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, tokenizer)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5
    )

    best_f1 = -1
    history = []

    # Training loop
    for epoch in range(args.epochs):

        print(f"\n===== EPOCH {epoch + 1} =====")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        metrics, scores = evaluate(
            model,
            val_loader,
            device
        )

        print("Training loss:", round(train_loss, 4))

        for name, value in metrics.items():
            print(f"Validation {name}: {value:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **metrics
        })

        # Save model with best validation macro F1
        if not args.smoke and metrics["macro_f1"] > best_f1:

            best_f1 = metrics["macro_f1"]

            model.save_pretrained("models/v2_distilbert")
            tokenizer.save_pretrained("models/v2_distilbert")

            output_dir = Path("results/v2_distilbert")
            output_dir.mkdir(parents=True, exist_ok=True)

            predictions = validation[
                ["id", "source_id", "target"]
            ].copy()

            predictions["distilbert_score"] = scores

            predictions.to_csv(
                output_dir / "validation_predictions.csv",
                index=False
            )

            print("Best model saved!")

    if not args.smoke:

        pd.DataFrame(history).to_csv(
            "results/v2_distilbert/training_history.csv",
            index=False
        )

    else:
        print("\nSmoke test completed.")
        print("No model or benchmark results saved.")


if __name__ == "__main__":

    main()