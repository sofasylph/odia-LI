# Task 3: Native Odia training, redone with the Task 1 settings (Group 4)

On 7 Dec 2026 the professor asked every group to redo Task 3 with the **same training settings as
Task 1**: same preprocessing, learning rate, batch size, epochs, maximum sequence length, seeds,
optimizer and checkpoint-selection metric. Only the training data changes, to the Native Odia
train file. Validation comes only from the native training pool. The native test file is unchanged
and used once.

This folder replaces our first Task 3 run (pushed 1 Dec 2026), which used its own settings. That
run is still in the git history; its numbers are compared at the end.

## Expected output (slide 4)

| | |
|---|---|
| Group | 4 |
| Task | Romanized, code-mixed language identification. Native Odia labels: `valid_odia` vs `reject` |
| Model | IndicLID ensemble (AI4Bharat): IndicLID-FTR (FastText) + IndicLID-BERT, freshly downloaded |
| Task metrics | Accuracy and Odia F1 (Task 1's target metrics), plus macro F1 on `valid_odia` vs `reject`, because 94.5% of the test set is Odia |

### Training settings: Task 1 and Task 3 side by side

Every value comes from our Task 1 notebook (`notebooks/indiclid_ensemble_colab_v2.ipynb`, cells 10,
18, 22 and 24).

| Setting | Task 1 (benchmark) | Task 3 (native, this run) |
|---|---|---|
| Preprocessing | `normalize()`: newlines to spaces, whitespace collapsed, lowercased | same |
| Class balancing | every class oversampled to the largest class, seed 42 | same |
| **FastText** start | trained from scratch with the IndicLID-FTR architecture | same |
| FastText architecture | dim 8, char n-grams 3–6, word n-grams 4, softmax loss, 2M buckets | same |
| FastText optimizer | fastText SGD, one sentence per update, linear lr decay | same |
| FastText lr / epochs | lr 0.5 (fall back to 0.3, 0.2, 0.1 only if training diverges) / 30 | same; 0.5 did not diverge |
| FastText seeds | 42, 7, 1; keep the best on validation macro F1 (Task 1 picked 7) | same (picked 7) |
| **BERT** start | published IndicLID-BERT weights | same, downloaded again |
| BERT trainable part | last encoder layer + pooler + classifier (7.70M of 278.1M params) | same |
| BERT optimizer / lr | AdamW (PyTorch defaults) / 2e-5 | same |
| BERT batch / epochs | 32 / 1 | same |
| Max sequence length | 128 in training, 256 at inference | same |
| BERT checkpoint selection | none: model kept after its one epoch | same |
| Ensemble threshold | grid 0.6–1.01, keep the best on validation macro F1 (Task 1 picked 0.9) | same (picked 0.6) |
| Validation share | 80 / 10 / 10 split, so train : validation = 8 : 1 | 8 : 1 of the native training pool |

### Data counts and label distribution

| Split | Rows | valid_odia | reject |
|---|---|---|---|
| Native training pool (given) | 1,201 | 1,126 | 75 |
| Train | 1,066 | 1,000 | 66 |
| Validation (from the training pool only) | 135 | 126 | 9 |
| Train after oversampling (what the models saw) | 2,000 | 1,000 | 1,000 |
| Test (given, unchanged, sha256 `3e37791824ed6ede…`) | 800 | 756 | 44 |

Row ids for train and validation are in `results/split_ids.json`.

### Result on the unchanged native test set

| System | Accuracy | **Macro F1** | Odia F1 | Odia recall | Reject recall |
|---|---|---|---|---|---|
| **Task 3 ensemble (threshold 0.6)** | 94.25 | **58.85** | 97.02 | 98.94 | 13.64 (6/44) |
| Task 3 FastText alone | 94.25 | 58.85 | 97.02 | 98.94 | 13.64 |
| Task 3 BERT alone | 75.38 | 52.21 | 85.48 | 76.72 | 52.27 |
| Published ensemble @0.6, no training | 87.62 | 50.42 | 93.37 | 92.20 | 9.09 |
| Always "valid Odia" | 94.50 | 48.59 | 97.17 | 100.00 | 0.00 |
| Task 1 FastText, applied unchanged | 45.88 | 36.38 | 60.96 | 44.71 | 65.91 |

95% bootstrap intervals for the Task 3 ensemble (2,000 resamples of the test rows): accuracy 92.62 to
95.75, macro F1 51.79 to 65.82, reject recall 4.26 to 24.39.

Paired macro F1 differences, Task 3 ensemble minus:

| Compared with | Difference | 95% interval |
|---|---|---|
| Always "valid Odia" | +10.27 | +3.20 to +17.10 |
| Published ensemble, no training | +8.43 | −0.07 to +16.58 |
| Task 1 FastText, applied unchanged | +22.47 | +15.36 to +29.54 |
| Task 3 FastText alone | 0.00 | −0.61 to +0.66 |

## What the numbers say

1. **Native data fixes the Odia drop.** With the same recipe, the benchmark-trained model finds
   44.71% of the 756 Odia comments (FastText alone; 52.91% for the Task 1 ensemble in Task 2). The
   native-trained model finds 98.94%.
2. **Rejects remain the weak spot.** It catches 6 of 44. Only 66 reject rows were available for
   training, and 9 for validation.
3. **Accuracy is the wrong headline here.** At 94.25 it is just below the 94.50 of always answering
   "valid Odia", because 94.5% of the test set is Odia. Macro F1 weighs both classes equally, and on
   it the model beats that baseline by about 10 points.
4. **BERT barely trains under Task 1's settings.** One epoch is 2,445 updates on the benchmark but
   only 63 on 2,000 native rows. Validation macro F1 is 69.87 for FastText alone and 47.19 for BERT
   alone. The validation-selected threshold, 0.6, sends 3 of 800 test rows to BERT. Their answers
   fixed one row and broke another, so the ensemble scores exactly what FastText alone does.

## Judgment calls

- **FastText from scratch.** The slides say to fine-tune the pre-trained model. The professor's
  message says to keep Task 1's settings and change only the data. Task 1 trained the FastText from
  scratch, with the published model's architecture but not its weights, so this run does the same.
  BERT starts from the freshly downloaded published weights, as in Task 1.
- **Validation share.** Task 1 split 80/10/10. Here the test set is fixed, so the training pool is
  split 8 : 1, the same train-to-validation ratio.
- **PyTorch seed.** Task 1 did not seed PyTorch, so its BERT shuffle order was random. This run sets
  `torch.manual_seed(42)`, Task 1's seed, so it can be repeated exactly.
- **Script gate during threshold selection.** Task 1 selected its threshold without the
  roman-share check; on the all-roman benchmark the check blocks 1 sentence in 55,821. The native
  files include mixed-script comments, so the check is applied during selection exactly as at test
  time, which is also how Task 2 ran.
- **Duplicates kept.** Task 1 did not remove duplicate texts, so neither does this run. After
  lowercasing, one comment appears twice in the training pool with opposite labels; both copies fall
  in train, none in validation.
- **Hardware.** Task 1 ran on a Colab T4 GPU; this run on CPU. Same code and settings.

## Protocol checks

- Only `scripts/test_eval.py` reads the test file. Training, the FastText seed choice and the
  threshold use validation only, and the test set is scored once.
- No benchmark data is read. The Task 1 FastText appears only as a reference row in the test table;
  nothing is trained from it.
- Published model checksums: IndicLID-FTR `b691f6c4…`, IndicLID-BERT `38462faf…`.
- No train/test overlap by id or by normalized text.
- A clean rerun from this folder reproduces every result file and both models exactly.

## Running

```bash
pip install -r requirements.txt
mkdir -p data models
# native files from the course: train -> data/native_train.jsonl, test -> data/native_test.jsonl
wget -O models/IndicLID-FTR.bin https://huggingface.co/ai4bharat/IndicLID-FTR/resolve/main/model_baseline_roman.bin
wget -O models/indiclid-bert.pt https://huggingface.co/ai4bharat/IndicLID-BERT/resolve/main/basline_nn_simple.pt

python scripts/ftr_train.py          # ~5 s
python scripts/bert_train.py         # ~3 min on 2 CPU cores
python scripts/select_threshold.py   # ~1 min
python scripts/test_eval.py          # ~3 min; the only script that reads the test file
```

Outputs go to `out/`; the shipped copies are in `results/`. To skip training,
`python scripts/rebuild_models.py` recreates both evaluated models from `models/` and checks they
match bit for bit. `test_eval.py` also scores the Task 1 FastText if `../models/indiclid_ftr_finetuned.bin`
exists (the repo layout), and skips it otherwise.

## Files

| Path | What it is |
|---|---|
| `scripts/common.py` | Task 1 preprocessing, split, oversampling and metrics |
| `scripts/ftr_train.py` | FastText, Task 1 recipe; writes the split ids |
| `scripts/bert_train.py` | BERT, Task 1 recipe |
| `scripts/select_threshold.py` | Ensemble threshold on validation |
| `scripts/test_eval.py` | The single test evaluation, baselines, bootstrap intervals |
| `scripts/rebuild_models.py` | Recreates both evaluated models from `models/` |
| `results/` | All result files; predictions carry ids and labels, no comment text |
| `logs/` | Console output of each step |
| `models/indiclid_ftr_native.bin.gz` | The trained FastText (8 MB compressed) |
| `models/bert_native_delta.pt` | The 20 trained BERT tensors (31 MB); the rest is the published model |

The native comment text is course data and is not included anywhere in this folder.

## Compared with our first Task 3 run (superseded)

| | First run (own settings) | This run (Task 1 settings) |
|---|---|---|
| FastText | continued from published weights; lr 0.1, 3 epochs, picked from a grid | from scratch; lr 0.5, 30 epochs, as Task 1 |
| BERT | up to 8 epochs, early stopping, picked epoch 4 | 1 epoch, as Task 1 |
| Text | original case | lowercased, as Task 1 |
| Validation | 20% of the pool | 1/9 of the pool |
| Test macro F1 | 63.24 | 58.85 |
| Odia recall / rejects caught | 94.97 / 15 of 44 | 98.94 / 6 of 44 |

The macro F1 difference, −4.38 (95% interval −12.66 to +3.64), is within noise on 44 reject rows.
The new run leans further towards answering "Odia".
