import numpy as np
import pandas as pd

from pathlib import Path
from classical.baseline import calculate_features
from experiments.transformers.v2_dataset import load_data


def add_evidence_features(df):

    features = []

    for _, row in df.iterrows():

        values = calculate_features(
            str(row["response"]),
            str(row["evidence"]),
            str(row["question"])
        )

        features.append(values)

    features = np.asarray(
        features,
        dtype=np.float32
    )

    print("Evidence feature shape:", features.shape)

    assert features.shape == (len(df), 12)
    assert np.isfinite(features).all()

    feature_df = pd.DataFrame(
        features,
        columns=[
            f"feature_{i}"
            for i in range(features.shape[1])
        ]
    )

    return pd.concat(
        [
            df.reset_index(drop=True),
            feature_df
        ],
        axis=1
    )


train, validation = load_data()

train_fusion = add_evidence_features(train)

validation_fusion = add_evidence_features(validation)

output_dir = Path("external/v2_data")

train_fusion.to_csv(
    output_dir / "train_fusion.csv",
    index=False
)

validation_fusion.to_csv(
    output_dir / "validation_fusion.csv",
    index=False
)

print("\nTraining fusion shape:", train_fusion.shape)
print("Validation fusion shape:", validation_fusion.shape)

print("\nSample evidence features:")

print(
    train_fusion[
        [f"feature_{i}" for i in range(12)]
    ].head()
)

print("\nFusion datasets saved successfully!")