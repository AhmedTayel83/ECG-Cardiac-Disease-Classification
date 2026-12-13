# ECG-Based Multi-Label Cardiac Disease Classification

## Project Overview
This project uses deep learning to classify ECG signals into five diagnostic superclasses using the PTB-XL dataset.

## Target Classes
- NORM: Normal ECG
- MI: Myocardial Infarction
- STTC: ST/T Change
- CD: Conduction Disturbance
- HYP: Hypertrophy

## Dataset
Source: [PTB-XL - PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)

This project currently uses an available subset of 1,492 ECG records from the 100 Hz recordings.

Each ECG signal contains:
- 12 leads
- 100 Hz sampling frequency
- 10 seconds
- 1,000 samples per lead

## Data Splits
The official PTB-XL folds are used:
- Training: folds 1–8
- Validation: fold 9
- Testing: fold 10

Current subset:
- Training: 1,111 records
- Validation: 187 records
- Testing: 194 records

## Included Data
The `data/records100/` directory contains 1,492 ECG records, including their WFDB header (`.hea`) and signal (`.dat`) files.

The `processed/` directory contains the train, validation, and test metadata, normalization statistics, and project information.

**Note:** This is a subset of PTB-XL, not the complete dataset.

## Data Attribution and License
Dataset: PTB-XL  
Source: https://physionet.org/content/ptb-xl/1.0.3/  
License: Creative Commons Attribution 4.0 International (CC BY 4.0).

Please acknowledge and cite the original PTB-XL dataset when reusing these data.

## Model Input and Output
- Input shape: `[Batch, 12, 1000]`
- Output shape: `[Batch, 5]`
- Task: Multi-label classification

## Preprocessing
- ECG signal loading using WFDB.
- Per-lead normalization using training-set statistics.
- PyTorch Dataset and DataLoader implementation.

## Project Structure
```text
ECG_Preprocessing/
├── data/
│   └── records100/
├── processed/
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   ├── normalization_stats.npz
│   └── project_info.json
├── src/
│   └── ecg_data_pipeline.py
├── requirements.txt
└── README.md
