# ResNet1D - ECG Multi-label Classification (PTB-XL)

ResNet1D model for classifying 12-lead ECG signals into 5 diagnostic superclasses: NORM, MI, STTC, CD, HYP.

## Data
- PTB-XL v1.0.3, 100 Hz, input shape [batch, 12, 1000]
- 21,388 records with at least one superclass label (411 of 21,799 excluded)
- Splits: official strat_fold (train 17,084 / validation 2,146 / test 2,158), no patient appears in more than one split
- Class prevalence is nearly identical across splits (NORM 44.5%, MI 25.6%, STTC 24.5%, CD 22.9%, HYP 12.4%)
- Per-lead normalization using training statistics only
- Data preparation and DataLoader: see ECG_Preprocessing

## Model
- Stem: Conv1d (kernel 15, stride 2) + BatchNorm + ReLU + MaxPool
- 3 stages x 2 residual blocks (channels 32, 64, 128), kernel 3, skip connections with 1x1 projection when the shape changes
- Global average pooling, Dropout 0.5, Linear(128, 5)
- Output: 5 logits (no Softmax or Sigmoid inside the model)
- Parameters: 246,213

## Training
- Loss: BCEWithLogitsLoss (multi-label)
- Optimizer: AdamW, learning rate 3e-3, weight decay 1e-2, OneCycleLR
- Batch size 64, 20 epochs, seed 42
- Best checkpoint selected by validation macro AUROC

## Results (threshold 0.5 for F1 and accuracy)

| Split | macro AUROC | macro AUPRC | macro F1 | micro F1 |
|---|---|---|---|---|
| Validation | 0.9287 | 0.8183 | 0.7204 | 0.7656 |
| Test | 0.9259 | 0.8253 | 0.7392 | 0.7797 |

Test AUROC per class: NORM 0.948, MI 0.926, STTC 0.934, CD 0.918, HYP 0.904.

## Accuracy on the test set
- Exact-match accuracy (all 5 labels correct): 0.6353
- Average per-class accuracy: 0.8896

| Class | Accuracy | Majority baseline | Precision | Recall | F1 |
|---|---|---|---|---|---|
| NORM | 0.873 | 0.554 | 0.816 | 0.925 | 0.867 |
| MI | 0.869 | 0.745 | 0.765 | 0.704 | 0.733 |
| STTC | 0.891 | 0.759 | 0.816 | 0.706 | 0.757 |
| CD | 0.898 | 0.770 | 0.848 | 0.675 | 0.752 |
| HYP | 0.917 | 0.879 | 0.743 | 0.485 | 0.587 |

Recall is low for the less frequent classes (especially HYP) at the fixed 0.5 threshold. Per-class thresholds should be tuned on the validation set.

## Experiments (validation macro AUROC, 20 epochs each)

| Run | Parameters | Best AUROC |
|---|---|---|
| wide64 (base 64) | 967,557 | 0.9291 |
| lr3e-3 (selected) | 246,213 | 0.9287 |
| dropout03 | 246,213 | 0.9280 |
| base32 (seed 1) | 246,213 | 0.9275 |
| base32 (seed 42) | 246,213 | 0.9263 |
| small16 (base 16) | 63,717 | 0.9244 |
| kernel7 | 549,317 | 0.9240 |

All settings are within about 0.005 AUROC of each other, close to the seed-to-seed variation (0.0012). The smaller model was chosen over wide64 for similar accuracy with 4x fewer parameters.

## Class weighting (pos_weight)
Same configuration as the selected model, with pos_weight set to negatives/positives per class (computed on the training set: NORM 1.25, MI 2.9, STTC 3.1, CD 3.4, HYP 7.1). Validation results at threshold 0.5:

| Class | Recall (no weight / weighted) | Precision (no weight / weighted) | F1 (no weight / weighted) |
|---|---|---|---|
| NORM | 0.902 / 0.913 | 0.820 / 0.817 | 0.859 / 0.863 |
| MI | 0.707 / 0.841 | 0.788 / 0.664 | 0.745 / 0.742 |
| STTC | 0.670 / 0.839 | 0.768 / 0.688 | 0.716 / 0.756 |
| CD | 0.691 / 0.812 | 0.814 / 0.717 | 0.748 / 0.761 |
| HYP | 0.433 / 0.776 | 0.699 / 0.458 | 0.535 / 0.576 |

Macro AUROC is unchanged (0.9287 vs 0.9296), so the weighting shifts the operating point (higher recall, lower precision) without improving the ranking of cases. The unweighted model is kept as the main checkpoint because its probabilities are better calibrated; the weighted checkpoint is saved as lr3e-3_posw.pt.

## Overfitting
Validation loss stops improving around epoch 13-16 while training loss keeps decreasing (0.18 at epoch 20 versus 0.28 validation). The gap is small, so the best checkpoint by validation AUROC is used.

## Usage
Load the checkpoint:

    import torch
    from resnet1d import ResNet1D
    ck = torch.load("results/resnet1d_best.pt", weights_only=False)
    model = ResNet1D(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    probs = torch.sigmoid(model(x))

Apply Sigmoid only at inference. Thresholds per class are tuned separately on the validation set.

## Files
- src/resnet1d.py: model
- src/data.py: loads the data into memory using ECG_Preprocessing
- src/train.py: training and evaluation
- results/: best checkpoint, weighted checkpoint, experiments table, curves, final metrics
- notebooks/: the notebook used for the experiments
