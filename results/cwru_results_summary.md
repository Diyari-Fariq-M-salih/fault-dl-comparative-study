# CWRU Results Summary

## Dataset scope

This summary consolidates the official CWRU experiments used in the comparative study.

### Official experiments

**E1 — Standard 4-class benchmark**
- Classes: normal, inner race, ball, outer race
- Files:
  - Train: 97, 98, 105, 106, 118, 119, 130, 131
  - Validation: 99, 107, 120, 132
  - Test: 100, 108, 121, 133
- Window size: 1024
- Stride: 1024
- Normalization: z-score per window

**E2 — Severity generalization**
- Classes: inner race, ball, outer race
- Files:
  - Train: 105, 118, 130
  - Validation: 169, 185, 197
  - Test: 209, 222, 234
- Window size: 1024
- Stride: 1024
- Normalization: z-score per window

## Final official results

### E1 — Standard 4-class benchmark

| Model | Accuracy | Macro F1 | Notes |
|---|---:|---:|---|
| 1D-CNN | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 3 seed runs |
| CNN-GRU | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 3 seed runs |
| AE + Classifier | 0.7573 ± 0.0153 | 0.5752 ± 0.0255 | 3 seed runs |
| GRU | 0.7690 | 0.5617 | single run |

### E2 — Severity generalization

| Model | Accuracy | Macro F1 | Notes |
|---|---:|---:|---|
| 1D-CNN | 0.7227 | 0.6645 | single run |
| CNN-GRU | 0.3978 | 0.3179 | single run |
| AE + Classifier | 0.3866 | 0.3442 | single run |
| GRU | 0.3333 | 0.1667 | single run |

## Main observations

1. **E1 is effectively saturated by convolution-based models.**
   Both 1D-CNN and CNN-GRU reached perfect accuracy and macro F1 across repeated seed runs, indicating that the standard CWRU split is relatively easy for CNN-style feature extractors.

2. **E2 is much more discriminative than E1.**
   Once the task changes from standard classification to severity generalization, performance drops sharply for all non-CNN models. This makes E2 the more informative benchmark for comparing architectures.

3. **1D-CNN is the strongest overall model on CWRU.**
   It saturates E1 and remains clearly best on E2, where it achieves the highest accuracy and macro F1.

4. **GRU-based temporal modeling underperforms on this study setup.**
   GRU is weakest on both official benchmarks, and CNN-GRU does not improve over plain 1D-CNN even though it is more complex.

5. **AE + Classifier is competitive with the hybrid on the harder benchmark, but still well behind 1D-CNN.**
   This suggests that latent-space reconstruction alone is not enough to match direct convolutional discrimination for CWRU severity transfer.

## Recommended interpretation for the paper

A concise interpretation that fits the current results:

> On the standard CWRU benchmark (E1), convolution-based models reached ceiling performance, suggesting that the task is relatively easy under fixed operating conditions and load-based splitting. In contrast, the severity-generalization benchmark (E2) was substantially more discriminative. Under E2, 1D-CNN clearly outperformed GRU, CNN-GRU, and AE-based classification, indicating that local convolutional feature extraction transfers better across fault severity than recurrent temporal modeling in the current study setup.

## Notes on pilot runs

Earlier pilot runs were useful for pipeline validation, but the official CWRU results for reporting should be based on **E1** and **E2** above. The pilot fault-only benchmark already hinted at the same trend: 1D-CNN > AE + Classifier > CNN-GRU > GRU.
