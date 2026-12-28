import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 512


# 1. Load prepared CSV files
def load_data():

    train = pd.read_csv(
        "external/v2_data/train.csv",
        dtype={"id": str, "source_id": str}
    )

    validation = pd.read_csv(
        "external/v2_data/validation.csv",
        dtype={"id": str, "source_id": str}
    )

    return train, validation


# 2. Create custom PyTorch Dataset
class EvidenceDataset(Dataset):

    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        question = str(row["question"])
        response = str(row["response"])
        evidence = str(row["evidence"])

        text = f"Question: {question} Answer: {response}"

        return {
            "text": text,
            "evidence": evidence,
            "target": int(row["target"])
        }


# 3. Combine and tokenize a batch of examples
def collate_batch(batch, tokenizer):

    texts = [item["text"] for item in batch]

    evidence = [item["evidence"] for item in batch]

    labels = [item["target"] for item in batch]

    inputs = tokenizer(
        texts,
        evidence,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    inputs["labels"] = torch.tensor(
        labels,
        dtype=torch.long
    )

    return inputs


# 4. Check how many examples require truncation
def inspect_lengths(dataframe, tokenizer, name):

    lengths = []

    for _, row in dataframe.iterrows():

        text = (
            f"Question: {row['question']} "
            f"Answer: {row['response']}"
        )

        tokens = tokenizer(
            text,
            str(row["evidence"]),
            truncation=False,
            verbose=False
        )

        lengths.append(len(tokens["input_ids"]))

    truncated = sum(n > MAX_LENGTH for n in lengths)

    print(f"\n{name} dataset:")
    print("Total examples:", len(lengths))
    print("Maximum tokens:", max(lengths))
    print("Average tokens:", round(sum(lengths) / len(lengths), 2))
    print("Examples exceeding 512:", truncated)
    print("Truncation percentage:",
          round(100 * truncated / len(lengths), 2))


# 5. Test the Dataset and DataLoader
if __name__ == "__main__":

    train, validation = load_data()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    inspect_lengths(train, tokenizer, "Training")
    inspect_lengths(validation, tokenizer, "Validation")

    train_dataset = EvidenceDataset(train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, tokenizer)
    )

    batch = next(iter(train_loader))

    print("\nTraining examples:", len(train_dataset))
    print("Number of batches:", len(train_loader))
    print("Input ID shape:", batch["input_ids"].shape)
    print("Attention mask shape:", batch["attention_mask"].shape)
    print("Labels:", batch["labels"])