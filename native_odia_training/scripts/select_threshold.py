"""Choose the ensemble threshold on the VALIDATION split only, and freeze it.

The ensemble is the official IndicLID routing: FTR answers; if FTR's confidence is <= t and
the text is >50% roman characters, the sentence is passed to BERT.
Candidates include t=0 (FTR alone, never escalate) and t=1.01 (BERT for every roman row).
Rule (fixed before running): highest validation macro F1; ties -> lower t.
This script does not read the test file.
"""
import json, sys
import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import load, split_train, metrics, roman_share, patch_fasttext, BERT_REV

fasttext = patch_fasttext()
torch.set_num_threads(2)
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification

_, va, _ = split_train(load("data/native_train.jsonl"))
X = [r["clean"] for r in va]; y = [r["quality"] for r in va]

ftr = fasttext.load_model("out/models/indiclid_ftr_native_ft.bin")
lab, conf = ftr.predict(X)
f_pred = [l[0].replace("__label__", "").replace("_Latn", "") for l in lab]
f_conf = np.array([float(c[0]) for c in conf])

tok = AutoTokenizer.from_pretrained("ai4bharat/IndicBERTv2-MLM-only")
cfg = AutoConfig.from_pretrained("ai4bharat/IndicBERTv2-MLM-only", num_labels=22)
bert = AutoModelForSequenceClassification.from_config(cfg)
miss, _ = bert.load_state_dict(torch.load("out/models/indiclid_bert_native_ft.pt", map_location="cpu"),
                               strict=False, assign=True); assert not miss
bert.eval(); b_pred = []
with torch.no_grad():
    for i in range(0, len(X), 64):
        e = tok(X[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=256)
        b_pred += [BERT_REV[k] for k in bert(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).logits.argmax(1).tolist()]

saved = json.load(open("out/bert_finetune.json"))["validation_predictions_selected_epoch"]
assert [saved[r["id"]] for r in va] == b_pred, "saved BERT weights do not reproduce its selected epoch"

share = np.array([roman_share(t) for t in X])
rows = []
for t in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]:
    esc = (f_conf <= t) & (share > 0.5)
    p = [b_pred[i] if esc[i] else f_pred[i] for i in range(len(X))]
    m = metrics(y, p)
    rows.append({"threshold": t, "escalated_pct": float(esc.mean() * 100),
                 **{k: m[k] for k in ("macro_f1", "accuracy", "odia_recall", "reject_recall")}})
    print(f"t={t:<5} to BERT {esc.mean()*100:5.1f}%  valid macroF1 {m['macro_f1']:6.2f}  acc {m['accuracy']:6.2f}  "
          f"odia R {m['odia_recall']:6.2f}  reject R {m['reject_recall']:6.2f}")
best = sorted(rows, key=lambda r: (-round(r["macro_f1"], 6), r["threshold"]))[0]
print("SELECTED threshold:", best)
json.dump({"rule": "max validation macro F1; ties -> lower threshold",
           "grid": rows, "selected_threshold": best["threshold"], "selected": best,
           "bert_saved_weights_reproduce_selected_epoch": True},
          open("out/threshold_selection.json", "w"), indent=2)
