# Label Noise in Transformer Fine-Tuning

**A controlled study of how corrupted labels hurt fine-tuning, and which fixes actually help, class by class.**

I fine-tune DistilBERT (66M parameters) on a 6-class emotion dataset, corrupt 0–40% of the training labels, and compare four ways of handling the noise: **no fix**, **label smoothing**, **loss-based filtering**, and **Confident Learning** (per-class confidence thresholds on cross-validated probabilities). Every setting is run with 3 seeds and compared *paired by seed*, and every result is broken down per class.

> **Scope.** DistilBERT is a small encoder, not a large generative LLM. The question studied here — what happens when a pretrained model is fine-tuned on noisy labels, and how to detect and handle them — is the same one that arises with noisy preference labels when training LLM reward models. Testing the findings at that scale is listed under future work.

![Main results](results/figures/main_results.png)

## Key findings

1. **Confident Learning has the highest mean macro F1 at every noise level, but it is only clearly better than no fix at 30–40% noise.** There it is ahead on all 3 seeds (+0.015 at 30%, paired p = 0.08; **+0.034** at 40%, p = 0.05); at 0–20% the differences are within seed-to-seed variation. At 40% noise it scores about what no fix scores at 30%, and it is the most stable method across seeds (±0.009 vs ±0.020).
2. **Keeping hard, genuine examples matters more than removing every wrong label.** Confident Learning leaves *more* noise in the training data than loss filtering (1.3–5.5% vs 0.3–2.2% wrong labels) and still wins on macro F1, because it throws away far fewer genuine examples of the rare and ambiguous classes.
3. **"Uniform" noise is not uniform per class.** Symmetric noise spreads wrong labels evenly, so a rare class receives as many wrong labels as a common one. At 30% noise only ~32% of the labels saying *surprise* (3.6% of the data) are correct, versus ~86% for *joy*. The no-fix model then **over-predicts the rare class**: surprise precision falls from 0.84 to 0.63 at 40% noise while recall stays flat.
4. **Loss filtering trades over-prediction for under-prediction.** It detects wrong labels almost perfectly (AUROC 0.993), but removes ~20% of genuine *surprise* examples **even with no added noise**: rare classes are learnt more slowly, so one early cut-off mistakes their real examples for noise. Accuracy improves (+0.023 at 40%), but macro F1 does not improve reliably.
5. **Label smoothing helps a little, only at heavy noise, and cannot be tuned on noisy data.** +0.010 macro F1 at 40% (3/3 seeds, p = 0.01), a small cost on clean data, and a noisy validation set that cannot distinguish ε = 0.05 … 0.3.
6. **Pretrained models are robust to symmetric noise up to a point.** No fix loses only ~2 accuracy points between 0% and 30% noise, because the model learns the real pattern before memorising the noise (at 30% noise, one seed: after 1 epoch it predicts the *true* label for 90% of corrupted examples; by epoch 4 it has memorised 12% of them). Beyond 30%, performance drops faster and runs become unstable.

## Setup

| | |
|---|---|
| **Data** | [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) (Saravia et al., 2018): 16k train / 2k val / 2k test, 6 imbalanced classes (joy 33.5% … surprise 3.6%) |
| **Model** | `distilbert-base-uncased`, max 64 tokens, AdamW, lr 5e-5, batch 32, 4 epochs, linear schedule with 6% warm-up, fp16 |
| **Noise** | Symmetric: each label flipped with probability η to a uniformly random *different* class, η ∈ {0, 10, 20, 30, 40}%. Noise levels are nested (a fixed seed's 10% flips are a subset of its 20% flips). Train and validation labels are corrupted; **the test set stays clean** |
| **Seeds** | 3 per setting. Each seed changes both which labels are corrupted and the training randomness |
| **Metrics** | Clean-test macro F1 (main metric, weights all classes equally), accuracy, per-class precision / recall / F1, confusion matrices |
| **Comparison** | Each method vs no fix on **the same corrupted labels and seed** (paired), with a one-sample t-test on the 3 differences. With 3 seeds, p-values are rough guides; I report how many seeds improved alongside them |
| **Compute** | Free Google Colab T4. 60 runs, ~3.5 GPU-hours |

## Methods

| Method | How it works | Settings chosen *without* the test set |
|---|---|---|
| **No fix** | Standard fine-tuning on the noisy labels | — |
| **Label smoothing** | Train towards (1−ε) on the given label + ε spread over all classes, so the model is never pushed to full certainty | ε = 0.2: tuning on the noisy validation set was flat (all ε within 0.0035, far below its ±0.011 standard error); 0.2 tied for best among ε > 0 |
| **Loss filtering** | Train 1 epoch; drop the highest-loss examples; retrain a fresh model on the rest | Fraction dropped = share of examples where the 1-epoch model disagrees with the given label (an estimate of the noise rate; no tuning) |
| **Confident Learning** | 4-fold cross-validated probabilities (2 epochs per fold). Per class *j*, threshold *t_j* = mean predicted probability of *j* over examples labelled *j*. Flag an example if, among classes above their own threshold, the most likely one is not its label. Retrain on the rest. Core of Northcutt et al. (2021), implemented from scratch | None needed: thresholds adapt to each class and noise level automatically (surprise: 0.79 at 0% noise → 0.17 at 40%) |

## Results

### Macro F1 (mean ± std over 3 seeds)

| method | 0% | 10% | 20% | 30% | 40% |
|---|---|---|---|---|---|
| No fix | 0.886 ± 0.004 | 0.878 ± 0.007 | 0.872 ± 0.011 | 0.865 ± 0.007 | 0.833 ± 0.020 |
| Label smoothing | 0.881 ± 0.006 | 0.877 ± 0.004 | 0.880 ± 0.008 | 0.863 ± 0.005 | 0.843 ± 0.019 |
| Loss filtering | 0.885 ± 0.004 | 0.877 ± 0.007 | 0.876 ± 0.010 | 0.870 ± 0.008 | 0.854 ± 0.020 |
| **Confident Learning** | **0.888 ± 0.009** | **0.883 ± 0.010** | **0.884 ± 0.005** | **0.880 ± 0.003** | **0.867 ± 0.009** |

### Gain over no fix, paired by seed: mean (seeds better, p)

| method | 0% | 10% | 20% | 30% | 40% |
|---|---|---|---|---|---|
| Label smoothing | −0.004 (0/3, 0.16) | −0.001 (1/3, 0.55) | +0.008 (3/3, 0.12) | −0.002 (1/3, 0.64) | +0.010 (3/3, 0.01) |
| Loss filtering | −0.001 (2/3, 0.91) | −0.001 (1/3, 0.85) | +0.004 (1/3, 0.65) | +0.005 (2/3, 0.60) | +0.021 (2/3, 0.37) |
| Confident Learning | +0.002 (1/3, 0.84) | +0.005 (3/3, 0.11) | +0.012 (2/3, 0.23) | +0.015 (3/3, 0.08) | **+0.034 (3/3, 0.05)** |

Accuracy tells a different story from macro F1: at 30–40% noise, loss filtering and Confident Learning are almost tied on accuracy (0.910 vs 0.912 at 40%). Both filters help the large classes equally; **Confident Learning's advantage is in the small classes**, which only macro F1 reveals. Full tables, including accuracy: [`results/tables/main_results.md`](results/tables/main_results.md).

### Where the gains come from

![Per-class gain](results/figures/per_class_gain.png)

At 40% noise, Confident Learning improves F1 for **every class and every seed**. The other methods each have a blind spot:

| | surprise precision | surprise recall | what the model does |
|---|---|---|---|
| **No fix** | collapses (0.84 → 0.63) | flat | over-predicts the rare class |
| **Label smoothing** | recovers ~28% of the loss | noisy | same, slightly softened |
| **Loss filtering** | recovers ~85% (+0.18) | falls | under-predicts it: genuine examples removed |
| **Confident Learning** | below no fix at 10–30% | **+0.12 to +0.18** | keeps predicting it, and finds far more real ones |

![Loss filtering removal cost](results/figures/loss_filter_removal_cost.png)

The cost of loss filtering is concentrated on the rare and ambiguous classes: ~20% of genuine *surprise* examples are removed at every noise level, and *love* goes from 8% to 18% as noise rises (its hard love-vs-joy examples look like noise). Confident Learning removes only ~1% per class on clean data and shifts the cost onto *joy*, the largest class.

### Some errors are not caused by noise

The confusion matrices show structured errors that exist **in clean data** and barely change with noise: *love ↔ joy* (≈35 joy tweets predicted as love) and *surprise → fear* (17 of 66 surprise tweets). These come from genuine ambiguity, not label noise, and no method here fixes them. Noise adds a layer of scattered errors on top; that layer is what the methods remove.

### What Confident Learning flags in the *original* labels

With no added noise, Confident Learning flags ~1% of training examples per seed; **46 are flagged by all 3 seeds**. Reading the 20 most confident of these (author's judgement, small sample): roughly a third look like genuine labelling errors (e.g. *"i can t feel saddened or that i should just stop caring"* labelled *love*), a third are model mistakes (*"terribly afraid of the caterpillar"* → suggested *anger*), and a third are genuinely ambiguous. The genuine errors match keyword-based automatic labelling (*caring* → love, *accepted* → joy), and the model's confidence (p ≈ 0.99) was as high on its mistakes as on its correct flags.

## Limitations

- **One dataset, one small encoder model.** Whether these findings hold for larger, decoder-only models is untested.
- **Symmetric noise only.** Real annotation noise is usually class-dependent (e.g. *love* mislabelled as *joy*), which is harder to detect. Under symmetric noise, noisy-validation accuracy is a rescaled version of clean accuracy, which made tuning possible; that would not hold in general.
- **3 seeds.** Enough to show consistency, not enough for tight confidence intervals. *Surprise* has only 66 test examples, so its per-class scores vary a lot between seeds.
- **Simplifications.** Confident Learning uses its core rule only (not the full `cleanlab` pipeline) and 2-epoch fold models to save compute; label smoothing's ε was chosen by a stated tie-break rule; no method uses early stopping.
- **Compute is not equal.** Relative to no fix, label smoothing costs 1.03×, loss filtering 1.06× and Confident Learning 2.21× (5.3 min vs 2.4 min per run on a T4). These are averages of logged run times; one Confident Learning run reused cached probabilities, so its true cost is slightly higher.

## Future work

- Class-conditional (asymmetric) noise, e.g. flipping *love* → *joy*
- Noisy preference labels in reward-model training, at a larger model scale
- More seeds; combining Confident Learning with label smoothing

## Reproducing

Every notebook runs on a free Colab T4 (06 needs only a CPU). Put the repo in Google Drive and set `PROJECT_DIR` in the first cell of each notebook to its path.

| Notebook | What it does | GPU time |
|---|---|---|
| [`01_data_noise_baseline.ipynb`](01_data_noise_baseline.ipynb) | Data, noise injection, first runs, memorisation probe | ~6 min |
| [`02_baseline_sweep.ipynb`](02_baseline_sweep.ipynb) | Writes `common.py`; no fix, 5 noise levels × 3 seeds; per-class and confusion analysis | ~36 min |
| [`03_label_smoothing.ipynb`](03_label_smoothing.ipynb) | ε tuning on noisy validation; sweep; paired comparison | ~47 min |
| [`04_loss_filtering.ipynb`](04_loss_filtering.ipynb) | Inside the filter; sweep; per-class removal cost | ~38 min |
| [`05_confident_learning.ipynb`](05_confident_learning.ipynb) | Cross-validation, per-class thresholds; sweep; flags on clean data | ~80 min |
| [`06_analysis.ipynb`](06_analysis.ipynb) | All tables and figures | none (CPU only) |


## References

- Saravia et al. (2018). *CARER: Contextualized Affect Representations for Emotion Recognition.* EMNLP.
- Arpit et al. (2017). *A Closer Look at Memorization in Deep Networks.* ICML.
- Lukasik et al. (2020). *Does Label Smoothing Mitigate Label Noise?* ICML.
- Northcutt, Jiang & Chuang (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels.* JAIR.
- Zhu et al. (2022). *Is BERT Robust to Label Noise? A Study on Learning with Noisy Labels in Text Classification.* Workshop on Insights from Negative Results in NLP.

## Author

Saeed Mohammed Abass · [github.com/saeed-abass](https://github.com/saeed-abass)
