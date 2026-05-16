# BiGAN vs AnoGAN for Credit Card Fraud Detection

> Unsupervised anomaly detection for fraud on a severely imbalanced dataset (492 fraud / 284,807 transactions = 0.17%). Two adversarial models — **BiGAN** with a joint encoder–generator–critic and gradient penalty, and **AnoGAN** with encoder-assisted latent initialisation plus inference-time latent refinement — trained on normals only, then compared head-to-head with composite anomaly scoring and validation-driven threshold calibration.
>
> Course: **CS6890 — Fraud Analytics Using Predictive and Social Network Techniques** · Assignment 4 · Spring 2026 · IIT Hyderabad

---

## Headline results

Test set: 56,962 transactions including 98 frauds. Threshold selected on the validation set by maximising F1.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **BiGAN** | 0.9992 | **0.8354** | 0.6735 | 0.7458 | 0.9506 | **0.7545** |
| **AnoGAN** | **0.9993** | 0.7767 | **0.8163** | **0.7960** | **0.9681** | 0.6315 |

**Confusion matrices** (negative = normal, positive = fraud):

```
BiGAN:    TN=56,851  FP=13   FN=32  TP=66
AnoGAN:   TN=56,841  FP=23   FN=18  TP=80
```

**Operational reading.** BiGAN is the conservative detector (higher precision, fewer false alarms — useful when analyst time per flagged transaction is expensive). AnoGAN is the sensitive detector (higher recall, catches more frauds — useful when missed fraud dominates the cost function). Accuracy alone is uninformative on this dataset because the negative class dominates at 99.83%.

## Method in brief

Training is **normal-only** — both models learn the legitimate-transaction manifold and score test samples by deviation. The pipeline has four phases.

**Phase 1 — Preprocessing.** `Time` and `Amount` are on very different scales from the anonymised V1–V28 PCA features and would otherwise dominate any reconstruction-based score. So we:
- Log-magnitude transforms for amount-like features (both `log(1 + |x|)` and signed log).
- Cyclical sine/cosine encoding for time-like features (daily + weekly periods).
- Robust scaling for amount-like features; standard scaling for the rest.
- All preprocessing fit on **training normals only** to prevent leakage; transformed arrays clipped to bounded range for GAN stability.

**Phase 2 — Adversarial training (normal-only).**

*BiGAN:* Encoder `E: x → z`, Generator `G: z → x̂`, joint Critic `C(x, z)` with gradient penalty. Residual MLP blocks with LayerNorm + GELU/LeakyReLU and Xavier init. Two-stage training: (a) denoising-autoencoder warm-up to align `E ∘ G ≈ I`, then (b) adversarial fine-tune with reconstruction + feature-consistency + latent-consistency losses. EMA-tracked parameters used at eval time.

*AnoGAN:* Generator + critic trained adversarially, then an encoder trained to enable fast latent inference. At scoring time, the encoder gives an initial latent and a short latent-refinement loop polishes it before computing the reconstruction score.

**Phase 3 — Composite anomaly scoring.** A single residual is noisy; we fuse multiple signals:

| Signal | BiGAN | AnoGAN |
|---|:-:|:-:|
| Reconstruction L1 | ✓ | ✓ |
| Reconstruction L2 | ✓ | ✓ |
| Max per-feature reconstruction error | ✓ | ✓ |
| Cosine dissimilarity | ✓ | ✓ |
| Latent cycle inconsistency `‖E(G(E(x))) − E(x)‖` | ✓ | — |
| Latent refinement shift | — | ✓ |
| Critic-feature discrepancy | ✓ | ✓ |
| Critic anomaly term | ✓ | ✓ |

Components are normalised via robust (median/MAD) statistics from validation normals, then combined. The combiner is selected by grid search over single components, weighted sums, random convex combinations, and a logistic score fusion — picking the combiner that maximises F1 on the validation split.

**Phase 4 — Threshold calibration.** Final operating threshold chosen by F1 maximisation on the validation set (28,481 transactions, 49 fraud). Test set used only for the final reported numbers — never for tuning.

## Configuration (reported run)

| | |
|---|---|
| Seed | 42 |
| Batch size | 1024 |
| Latent dim | 48 |
| Hidden dim | 384 |
| Dropout | 0.10 |
| BiGAN warm-up / adversarial epochs | 80 / 60 |
| AnoGAN warm-up / adversarial / encoder epochs | 60 / 100 / 70 |
| AnoGAN latent refinement steps | 6 |
| Total wall-clock (1× GPU) | ≈ 41 min |

## Repository contents

```
.
├── README.md                              ← this file
├── bigan_anogan_fraud_detection.ipynb     ← end-to-end notebook (~1,800 lines of code)
├── report.pdf                             ← submitted technical report
├── requirements.txt
├── LICENSE
└── .gitignore
```

The notebook is organised into 11 cells covering: config + seeding, preprocessing + splits, model definitions (Encoder, Generator, JointCritic, AnoCritic, EMA, residual blocks), training loops with gradient penalty, score calibration + threshold selection, BiGAN training + scoring, AnoGAN training (generator → encoder → latent refinement) + scoring, results table + confusion matrices, end-to-end orchestrator, and a final plotting cell.

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Get the dataset (not redistributed here)
#    Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
#    Save as: creditcard.csv  (or zip containing it)

# 3. Run end-to-end
jupyter notebook bigan_anogan_fraud_detection.ipynb
#    The first cell auto-detects creditcard.csv in the working directory
#    or prompts for upload in Colab.
```

GPU strongly recommended (CUDA). The CPU path works but takes hours rather than ≈ 40 minutes.

## Honest limitations

- 492 fraud examples is small. Validation-based threshold selection is inherently noisy and the F1 number has non-trivial variance across seeds.
- The anonymised PCA features (V1–V28) mean anomaly scores are not interpretable at the business-feature level. A real fraud system would want feature-level explanations for analyst triage.
- Both BiGAN and AnoGAN are normal-only — they don't exploit the small amount of available fraud labels at all. A semi-supervised variant (e.g. using the 394 training-set fraud examples as a small labelled signal) would likely outperform both.
- The "best combiner" selection on validation introduces a (small) optimistic bias; the test numbers reflect that selection. A nested-CV evaluation would be cleaner.

## License

MIT — see [LICENSE](LICENSE).

## References

1. Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014.
2. Donahue, Krähenbühl, Darrell, *Adversarial Feature Learning* (BiGAN), ICLR 2017.
3. Schlegl et al., *Unsupervised Anomaly Detection with GANs to Guide Marker Discovery* (AnoGAN), IPMI 2017.
4. Gulrajani et al., *Improved Training of Wasserstein GANs* (gradient penalty), NeurIPS 2017.
5. Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE SSCI 2015 (dataset).
