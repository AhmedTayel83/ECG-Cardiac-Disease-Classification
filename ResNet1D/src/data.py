import os
import sys
import torch
from tqdm import tqdm

sys.path.append("ECG_Preprocessing/src")
from ecg_data_pipeline import train_dataset, val_dataset, test_dataset

CACHE_PATH = "/content/ecg_cache.pt"


def load_all(dataset):
    X = torch.empty(len(dataset), 12, 1000)
    Y = torch.empty(len(dataset), 5)
    for i in tqdm(range(len(dataset))):
        x, y = dataset[i]
        X[i] = x
        Y[i] = y
    return X, Y


def get_data():
    if os.path.exists(CACHE_PATH):
        return torch.load(CACHE_PATH)
    data = {
        "train": load_all(train_dataset),
        "val": load_all(val_dataset),
        "test": load_all(test_dataset),
    }
    torch.save(data, CACHE_PATH)
    return data
