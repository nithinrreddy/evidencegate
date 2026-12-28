import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from sklearn.preprocessing import StandardScaler

from experiments.transformers.v2_dataset import (
    MODEL_NAME,
    EvidenceDataset,
    collate_batch
)

from experiments.transformers.train_distilbert_v2 import (
    train_one_epoch,
    evaluate
)


FEATURE_COLUMNS = [
    f"feature_{i}" for i in range(12)
]


# 1. Extend our existing Dataset
class FusionDataset(EvidenceDataset):

    def __init__(self, dataframe, features):

        super().__init__(dataframe)

        self.features = torch.tensor(
            features,
            dtype=torch.float32
        )

    def __getitem__(self, index):

        item = super().__getitem__(index)

        item["features"] = self.features[index]

        return item


# 2. Prepare batches containing text and numerical features
def collate_fusion(batch, tokenizer):

    inputs = collate_batch(batch, tokenizer)

    inputs.pop("token_type_ids", None)

    inputs["features"] = torch.stack([
        item["features"] for item in batch
    ])

    return inputs


# 3. Custom fusion neural network
class FusionModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            MODEL_NAME
        )

        self.classifier = nn.Sequential(
            nn.Linear(768 + 12, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)
        )

        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids,
        attention_mask,
        features,
        labels=None
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Extract contextual CLS representation
        cls_vector = outputs.last_hidden_state[:, 0, :]

        # Combine transformer and numerical features
        combined = torch.cat(
            [cls_vector, features],
            dim=1
        )

        # Classification
        logits = self.classifier(combined)

        loss = None

        if labels is not None:
            loss = self.loss_fn(logits, labels)

        return SimpleNamespace(
            logits=logits,
            loss=loss
        )


# 4. Main training function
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

    train = pd.read_csv(
        "external/v2_data/train_fusion.csv",
        dtype={"id": str, "source_id": str}
    )

    validation = pd.read_csv(
        "external/v2_data/validation_fusion.csv",
        dtype={"id": str, "source_id": str}
    )

    # Small pipeline test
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

        print("Use a GPU for full training.")
        return

    # Normalize numerical features
    scaler = StandardScaler()

    train_features = scaler.fit_transform(
        train[FEATURE_COLUMNS]
    )

    val_features = scaler.transform(
        validation[FEATURE_COLUMNS]
    )

    print("Training features:", train_features.shape)
    print("Validation features:", val_features.shape)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    train_dataset = FusionDataset(
        train, train_features
    )

    val_dataset = FusionDataset(
        validation, val_features
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fusion(
            batch, tokenizer
        )
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_fusion(
            batch, tokenizer
        )
    )

    model = FusionModel().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5
    )

    best_f1 = -1
    history = []

    # Train model
    for epoch in range(args.epochs):

        print(f"\n===== EPOCH {epoch + 1} =====")

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )

        metrics, scores = evaluate(
            model, val_loader, device
        )

        print("Training loss:", round(train_loss, 4))

        for name, value in metrics.items():
            print(f"Validation {name}: {value:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **metrics
        })

        # Save best fusion checkpoint
        if not args.smoke and metrics["macro_f1"] > best_f1:

            best_f1 = metrics["macro_f1"]

            model_dir = Path("models/v2_fusion")
            results_dir = Path("results/v2_fusion")

            model_dir.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)

            torch.save(
                model.state_dict(),
                model_dir / "model.pt"
            )

            tokenizer.save_pretrained(model_dir)

            model.encoder.config.save_pretrained(model_dir)

            # Save normalization parameters
            with open(model_dir / "scaler.json", "w") as f:

                json.dump({
                    "columns": FEATURE_COLUMNS,
                    "mean": scaler.mean_.tolist(),
                    "scale": scaler.scale_.tolist()
                }, f)

            predictions = validation[
                ["id", "source_id", "target"]
            ].copy()

            predictions["fusion_score"] = scores

            predictions.to_csv(
                results_dir / "validation_predictions.csv",
                index=False
            )

            print("Best fusion checkpoint saved!")

    if not args.smoke:

        pd.DataFrame(history).to_csv(
            "results/v2_fusion/training_history.csv",
            index=False
        )

    else:

        print("Smoke test completed. No model saved.")


if __name__ == "__main__":
    main()