from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from classical.baseline import load_dataset

SEED = 42
OUTPUT_DIR = Path("external/v2_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load the existing development dataset
df = load_dataset()

# 2. Select the required columns
columns = [
    "id",
    "source_id",
    "question",
    "evidence",
    "response",
    "target"
]

df = df[columns].copy()

# 3. Create source-grouped train and validation splits
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

train_idx, val_idx = next(
    splitter.split(
        df,
        y=df["target"],
        groups=df["source_id"]
    )
)

train_df = df.iloc[train_idx].copy()
val_df = df.iloc[val_idx].copy()

# 4. Check for data leakage
train_sources = set(train_df["source_id"])
val_sources = set(val_df["source_id"])

overlap = train_sources & val_sources

assert len(overlap) == 0, "Source leakage detected!"

# 5. Check against previous validation predictions
previous_path = Path("results/validation_predictions.csv")

if previous_path.exists():
    previous = pd.read_csv(previous_path)

    print("\nPrevious prediction columns:")
    print(previous.columns.tolist())

    if "id" in previous.columns:
        previous_ids = set(previous["id"].astype(str))
        current_ids = set(val_df["id"].astype(str))

        if previous_ids != current_ids:
            raise ValueError(
                "Validation IDs differ from V1. "
                "We need to inspect the original split."
            )

        print("Previous validation IDs match!")

# 6. Display dataset statistics
print("\n========== DATASET SUMMARY ==========")

print("Total responses:", len(df))
print("Training responses:", len(train_df))
print("Validation responses:", len(val_df))

print("Training sources:", len(train_sources))
print("Validation sources:", len(val_sources))
print("Overlapping sources:", len(overlap))

print("\nTraining label distribution:")
print(train_df["target"].value_counts())

print("\nValidation label distribution:")
print(val_df["target"].value_counts())

# 7. Show one sample
sample = train_df.iloc[0]

print("\n========== SAMPLE ==========")
print("Question:", sample["question"])
print("Evidence:", sample["evidence"][:500])
print("Response:", sample["response"])
print("Target:", sample["target"])

# 8. Save prepared data
train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

print("\nDataset saved successfully!")