from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

from torch.utils.data import Dataset, DataLoader


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SIGNALS_FOLDER = PROJECT_ROOT / "data" / "records100"
PROCESSED_FOLDER = PROJECT_ROOT / "processed"

TARGET_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
BATCH_SIZE = 32


# Load saved data
train_df = pd.read_csv(PROCESSED_FOLDER / "train.csv")
val_df = pd.read_csv(PROCESSED_FOLDER / "validation.csv")
test_df = pd.read_csv(PROCESSED_FOLDER / "test.csv")

stats = np.load(PROCESSED_FOLDER / "normalization_stats.npz")

channel_mean = torch.tensor(stats["channel_mean"], dtype=torch.float32)
channel_std = torch.tensor(stats["channel_std"], dtype=torch.float32)


class ECGDataset(Dataset):

    def __init__(self, dataframe, signals_folder,
                 target_classes, channel_mean, channel_std):

        self.dataframe = dataframe.reset_index(drop=True)
        self.signals_folder = signals_folder
        self.target_classes = target_classes
        self.channel_mean = channel_mean
        self.channel_std = channel_std

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        record_path = self.signals_folder / row["signal_path"]

        record = wfdb.rdrecord(str(record_path))
        signal = record.p_signal.T.astype("float32")
        signal = torch.tensor(signal, dtype=torch.float32)

        signal = (
            signal - self.channel_mean[:, None]
        ) / (self.channel_std[:, None] + 1e-8)

        labels = torch.tensor(
            row[self.target_classes].to_numpy(dtype="float32")
        )

        return signal, labels


train_dataset = ECGDataset(
    train_df, SIGNALS_FOLDER, TARGET_CLASSES,
    channel_mean, channel_std
)

val_dataset = ECGDataset(
    val_df, SIGNALS_FOLDER, TARGET_CLASSES,
    channel_mean, channel_std
)

test_dataset = ECGDataset(
    test_df, SIGNALS_FOLDER, TARGET_CLASSES,
    channel_mean, channel_std
)


train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)


if __name__ == "__main__":
    signals, labels = next(iter(train_loader))

    print("Signals shape:", signals.shape)
    print("Labels shape:", labels.shape)
    print("All values finite:", torch.isfinite(signals).all().item())
