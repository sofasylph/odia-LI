"""Choose the ensemble threshold on the VALIDATION split only (Task 1 cell 24), and freeze it.

Task 1 grid and rule, unchanged: t in [0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]; keep the threshold
with the highest validation macro F1; ties -> the first (lowest) threshold.
Routing is the official IndicLID rule used for the native set in Task 2: FTR answers; if its
confidence is <= t and the text is >50% roman characters, BERT answers instead.
(Task 1 selected without the roman-share gate; on the all-roman benchmark the gate blocks 1 of
55,821 sentences, so the two are the same there. The native files contain mixed-script comments,
so the gate is applied here exactly as it is at test time.)
Does not read the test file.
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, split_train, metrics, roman_share, patch_fasttext, build_bert, bert_predict

import torch
from transformers import AutoTokenizer
fasttext = patch_fasttext()
torch.set_num_threads(2)

_, va = split_train(load("data/native_train.jsonl"))
X = [r["norm"] for r in va]; y = [r["quality"] for r in va]

ftr = fasttext.load_model("out/models/indiclid_ftr_native.bin")
lab, conf = ftr.predict(X)
f_pred = [l[0].replace("__label__", "") for l in lab]
f_conf = np.array([float(c[0]) for c in conf])
saved_f = json.load(open("out/ftr_train.json"))["validation_predictions_selected"]
assert [saved_f[r["id"]] for r in va] == f_pred, "saved FTR does not reproduce its validation predictions"

tok = AutoTokenizer.from_pretrained("ai4bharat/IndicBERTv2-MLM-only")
bert = build_bert(torch.load("out/models/indiclid_bert_native.pt", map_location="cpu"))
b_pred = bert_predict(bert, tok, X)
saved_b = json.load(open("out/bert_train.json"))["validation_predictions"]
assert [saved_b[r["id"]] for r in va] == b_pred, "saved BERT does not reproduce its validation predictions"

share = np.array([roman_share(t) for t in X])
rows, best = [], None
for t in [0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]:
    esc = (f_conf <= t) & (share > 0.5)
    p = [b_pred[i] if esc[i] else f_pred[i] for i in range(len(X))]
    m = metrics(y, p)
    rows.append({"threshold": t, "escalated_pct": float(esc.mean() * 100),
                 **{k: m[k] for k in ("macro_f1", "accuracy", "odia_recall", "reject_recall")}})
    print(f"t={t:<5} to BERT {esc.mean()*100:5.1f}%  valid macroF1 {m['macro_f1']:6.2f}  acc {m['accuracy']:6.2f}  "
          f"odia R {m['odia_recall']:6.2f}  reject R {m['reject_recall']:6.2f}")
    if best is None or m["macro_f1"] > best["macro_f1"]:      # strict >: ties keep the lower t
        best = rows[-1]
print("SELECTED threshold:", best)
json.dump({"rule": "Task 1: max validation macro F1 over [0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]; ties -> lower threshold",
           "validation_ftr_alone": metrics(y, f_pred), "validation_bert_alone": metrics(y, b_pred),
           "grid": rows, "selected_threshold": best["threshold"], "selected": best,
           "saved_models_reproduce_validation_predictions": True},
          open("out/threshold_selection.json", "w"), indent=2)
