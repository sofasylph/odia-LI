# Native Odia training — Group 4, Romanized / code-mixed LID

Fine-tuning of the published IndicLID models on the Native Odia training file, evaluated once
on the unchanged Native Odia test file, following the DTSC422 "Native Odia Training" protocol.

## Expected output (slide 4)

**Group:** 4
**Task:** Romanized / code-mixed language identification — valid Odia vs reject
**Model:** IndicLID (AI4Bharat). Both components were downloaded fresh and fine-tuned:
IndicLID-FTR (fastText, the assigned model) and IndicLID-BERT (IndicBERTv2). The reported system
is the official two-stage IndicLID ensemble. Each component alone is also reported.

### Training settings

| | IndicLID-FTR | IndicLID-BERT |
|---|---|---|
| Starting weights | `ai4bharat/IndicLID-FTR`, fresh download, sha256 `b691f6c4…` | `ai4bharat/IndicLID-BERT`, fresh download, sha256 `38462faf…` |
| What is trained | All weights: word + char n-gram embeddings, output layer | Last encoder layer + pooler + classifier (7.70M of 278.1M params) |
| Optimizer | SGD, no momentum (fastText's own update rule) | AdamW, weight decay 0.01 |
| Learning rate | 0.1, decayed linearly to 0 | 2e-5, constant |
| Batch size | 1 | 32 |
| Epochs | 3 (each epoch: 1,802 rows) | 4 selected; ran 7, early stopping with patience 3 (57 steps/epoch) |
| Max length | — | 256 tokens |
| Labels | valid_odia → `ori_Latn`, reject → `other` | valid_odia → `ori`, reject → `other` |
| Class balance | reject oversampled to 901 | reject oversampled to 901 |
| How settings were chosen | grid lr {0.01, 0.05, 0.1} × epochs {1, 2, 3, 5, 10}, best validation macro F1 | best validation macro F1 per epoch |
| Seed | 42 | 42 |

**Ensemble:** IndicLID-FTR answers. If its confidence is ≤ 0.9 and the text is more than 50%
roman characters, the row goes to IndicLID-BERT. The threshold 0.9 was chosen on validation
from {0 (FTR only), 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01 (BERT for every roman row)}.
Preprocessing is the official IndicLID one (none), except that line breaks are replaced by
spaces. It is identical for train, validation and test.

fastText cannot resume training a saved classifier. So IndicLID-FTR was loaded into an exact
PyTorch re-implementation of fastText's model and training continued from the published
weights. Before any training, the re-implementation reproduced the published model on all
1,201 training rows: 100% identical top-1 labels, largest probability difference 4.2 × 10⁻⁷.
The fine-tuned weights were written back into a standard fastText `.bin`, and it reproduces
the training-time predictions exactly.

### Training and validation counts

| Split | Rows | valid_odia | reject | roman | mixed |
|---|---|---|---|---|---|
| Native train file | 1,201 | 1,126 | 75 | 983 | 218 |
| → train | 961 | 901 | 60 | 787 | 174 |
| → train after balancing | 1,802 | 901 | 901 (oversampled) | — | — |
| → validation | 240 | 225 | 15 | 196 | 44 |
| Native test file (unchanged) | 800 | 756 | 44 | 681 | 119 |

The validation split comes from the training file only: stratified by label, 80/20, seed 42.
Split IDs are in `results/split_ids.json`. There are no exact duplicate texts, and no ID or
text overlap with the test file.

### Task metric on the unchanged Native Odia test set (n = 800)

A prediction of Odia counts as valid_odia; any other label counts as reject. 95% bootstrap
confidence intervals (2,000 resamples) are in brackets.

| System | Accuracy | Macro F1 | Odia F1 | Reject recall | Odia recall (756 valid rows) |
|---|---|---|---|---|---|
| **Fine-tuned IndicLID ensemble @0.9 (reported)** | **91.62** [89.63, 93.50] | **63.24** [56.99, 69.00] | **95.54** [94.43, 96.58] | **34.09** [20.00, 47.83] | **94.97** |
| Fine-tuned IndicLID-FTR alone | 91.00 [89.00, 92.88] | 58.48 [52.91, 64.46] | 95.23 [94.09, 96.26] | 22.73 [11.11, 35.86] | 94.97 |
| Fine-tuned IndicLID-BERT alone | 85.50 | 57.33 | 92.00 | 38.64 | 88.23 |
| Published IndicLID ensemble @0.6, no training | 87.62 | 50.42 | 93.37 | 9.09 | 92.20 |
| Published IndicLID-FTR, no training | 89.00 | 50.27 | 94.16 | 6.82 | 93.78 |
| Published IndicLID-BERT, no training | 50.62 | 39.66 | 65.38 | 72.73 | 49.34 |
| Majority class (always valid Odia) | 94.50 | 48.59 | 97.17 | 0.00 | 100.00 |

**Confusion, reported system:** 718 valid Odia → Odia, 38 valid Odia → reject,
29 reject → Odia, 15 reject → reject. Odia precision 96.12, reject precision 28.30.
155 of 800 rows (19.4%) were sent to BERT.

**Read accuracy and Odia F1 with care.** 94.5% of the test rows are valid Odia, so a model
that always answers "Odia" gets 94.50% accuracy and 97.17 Odia F1 — higher than every trained
model. Neither number shows whether a model can recognise a reject. Macro F1 (the average F1
of the two classes) can, and it's the number to compare.

**Effect of fine-tuning** (paired bootstrap on the same test rows, macro F1):

| Comparison | Difference | 95% CI |
|---|---|---|
| Fine-tuned ensemble vs published ensemble, no training | +12.81 | [+5.75, +19.31] |
| Fine-tuned ensemble vs always-Odia | +14.65 | [+8.13, +20.57] |
| Fine-tuned ensemble vs fine-tuned FTR alone | +4.75 | [−1.12, +10.95] |

Fine-tuning clearly helps: rejects caught go from 4 of 44 (published, no training) to 15 of 44,
and valid Odia recognised goes from 92.20% to 94.97%. The BERT stage's own contribution over
fine-tuned FTR alone is not distinguishable from noise on this test set.

**By slice (reported system):** romanized 92.51% accuracy (n = 681), mixed script 86.55% (n = 119);
under 5 words 90.72% (n = 194), 5–9 words 91.72% (n = 314), 10+ words 92.12% (n = 292).

### Compared with the earlier benchmark-trained model

On the same 756 valid Odia test rows, the model fine-tuned on the Bhasha-Abhijnaanam benchmark
recognised 52.91% as Odia. The models fine-tuned here on native Odia recognise 94.97%.
The two numbers come from different label spaces, though. The benchmark model chose among 20
languages; these models effectively choose between Odia and reject, which makes "Odia" a much
easier answer. Read the jump as "in-domain data fixes the vocabulary gap" together with "the
task became narrower", not as the first alone.

## Protocol compliance

| Rule (slide 2) | What was done |
|---|---|
| Fine-tune the assigned model on the new Native Odia training file | Both IndicLID components fine-tuned from published weights on the training file |
| Keep the test file unchanged; use it only after training | sha256 `3e37791824ed6ede…` is identical to the test file issued earlier. Only `test_eval.py` reads it, and it runs after all selection files are written |
| Validation split only from the training file | 240 rows from the training file |
| No test labels for model selection, early stopping or threshold tuning | FTR grid, BERT epoch and ensemble threshold all chosen on validation |
| Do not use earlier fine-tuned or saved models; download pre-trained models again | Fresh downloads, checksums match the published files; nothing from the earlier fine-tuning was loaded |
| Do not mix benchmark data | No script reads Bhasha-Abhijnaanam. The re-implementation check used training-file text |

## Limitations

- **15 rejects in validation.** Every choice made on validation rests on them; one reject is
  worth 6.7 points of reject recall. The threshold curve is not smooth (0.6 → 64.91 macro F1,
  0.9 → 74.49), so the selected settings are reasonable, not precise.
- **The reject class is mixed.** It contains Hindi, Bengali, English-only comments, dates,
  emoji- or name-only comments, and unsegmented Odia. At least one label is inconsistent: the
  same "Hare Krishna" mantra appears once as reject and once as valid Odia in training.
- **Same videos in train and test.** 238 of the test set's 361 videos also appear in training
  (649 of 800 test rows). Comments differ and nothing overlaps exactly, but this is not a
  held-out-video test.
- **Single annotator** for all training and test labels.
- **Other languages not measured.** The models were trained only on Odia vs reject, and the
  protocol forbids benchmark data, so their ability to identify the other 19 languages was not
  tested. The fine-tuned BERT now outputs only `ori` or `other` on the test set.
- **Mixed-script text.** The full IndicLID system routes text that is mostly native script to
  a separate native-script model; this pipeline does not include it.

## Files

```
README.md                                this file
requirements.txt
scripts/common.py                        data loading, split, label mapping, metrics
scripts/ftr_finetune.py                  IndicLID-FTR re-implementation check + fine-tuning + grid
scripts/bert_finetune.py                 IndicLID-BERT fine-tuning with early stopping
scripts/select_threshold.py              ensemble threshold on validation (does not read test)
scripts/test_eval.py                     the single test evaluation, baselines, CIs
scripts/rebuild_models.py                rebuild full models from published files + deltas
results/split_ids.json                   train / validation IDs
results/ftr_finetune.json                re-implementation check, full grid, settings
results/bert_finetune.json               per-epoch validation history, settings
results/threshold_selection.json         threshold grid on validation
results/test_results.json                all test metrics, CIs, paired differences, slices
results/predictions_native_test.jsonl    test predictions per system (comment text removed)
logs/                                    run logs
models/ftr_native_delta.npz              changed fastText rows (2.2 MB)
models/bert_native_delta.pt              changed BERT tensors (30 MB)
models/expected_hashes.json              reference hashes for the rebuild check
```

**Running.** From this folder:

```bash
pip install -r requirements.txt
mkdir -p data
cp <native train file> data/native_train.jsonl          # 1,201 rows
cp <native test file>  data/native_test.jsonl           # 800 rows, unchanged
wget -O models/IndicLID-FTR.bin  https://huggingface.co/ai4bharat/IndicLID-FTR/resolve/main/model_baseline_roman.bin
wget -O models/indiclid-bert.pt  https://huggingface.co/ai4bharat/IndicLID-BERT/resolve/main/basline_nn_simple.pt
python scripts/ftr_finetune.py && python scripts/bert_finetune.py
python scripts/select_threshold.py && python scripts/test_eval.py
```

Outputs go to `out/`. On a 2-core CPU, FTR takes about 1 minute and BERT about 20 minutes.
A clean rerun from this folder reproduces the shipped results exactly.

**Full models without retraining:** with the two published files in `models/` as above,
`python scripts/rebuild_models.py --published_ftr models/IndicLID-FTR.bin --published_bert
models/indiclid-bert.pt`. It writes both fine-tuned models to `models/` and checks they match
the evaluated ones bit for bit.
