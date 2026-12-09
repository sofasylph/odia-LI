"""Single evaluation on the UNCHANGED Native Odia test file, after all training and selection.

The FTR seed, the BERT weights and the ensemble threshold are read from files written before this
script runs; nothing here is tuned. This is the only script that reads the test file.

Reference rows (no training on native data):
  * published IndicLID models, raw text (the paper's preprocessing is the identity), threshold 0.6
  * the Task 1 FastText (trained on the benchmark), applied unchanged with Task 1 preprocessing;
    read from ../models/indiclid_ftr_finetuned.bin (repo layout) and skipped if absent
  * majority class (always valid Odia)
"""
import json, sys, os, hashlib, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (load, metrics, roman_share, patch_fasttext, binary, build_bert, bert_predict,
                    normalize)

import torch
from transformers import AutoTokenizer
fasttext = patch_fasttext()
torch.set_num_threads(2)

TEST = "data/native_test.jsonl"
TASK1_FTR = "../models/indiclid_ftr_finetuned.bin"
T = json.load(open("out/threshold_selection.json"))["selected_threshold"]
te = load(TEST)
Xn = [r["norm"] for r in te]                                   # Task 1 preprocessing
Xr = [r["text"].replace("\r", " ").replace("\n", " ").strip() for r in te]   # published models: identity
y = [r["quality"] for r in te]
test_sha = hashlib.sha256(open(TEST, "rb").read()).hexdigest()
print(f"test rows {len(te)} {dict(collections.Counter(y))} | sha256 {test_sha[:16]}")
tok = AutoTokenizer.from_pretrained("ai4bharat/IndicBERTv2-MLM-only")


def ftr_predict(path, X):
    m = fasttext.load_model(path)
    lab, conf = m.predict(X)
    return ([l[0].replace("__label__", "").replace("_Latn", "") for l in lab],
            np.array([float(c[0]) for c in conf]))


def ensemble(X, f_pred, f_conf, b_pred, t):
    esc = (f_conf <= t) & (np.array([roman_share(s) for s in X]) > 0.5)
    return [b_pred[i] if esc[i] else f_pred[i] for i in range(len(X))], esc


# Task 3 models (native train, Task 1 recipe)
ft_f, ft_c = ftr_predict("out/models/indiclid_ftr_native.bin", Xn)
b = build_bert(torch.load("out/models/indiclid_bert_native.pt", map_location="cpu"))
ft_b = bert_predict(b, tok, Xn); del b
ft_e, ft_esc = ensemble(Xn, ft_f, ft_c, ft_b, T)
# published models, no training
pub_f, pub_c = ftr_predict("models/IndicLID-FTR.bin", Xr)
mp = torch.load("models/indiclid-bert.pt", map_location="cpu", weights_only=False); sd = mp.state_dict(); del mp
b = build_bert(sd); del sd
pub_b = bert_predict(b, tok, Xr); del b
pub_e, pub_esc = ensemble(Xr, pub_f, pub_c, pub_b, 0.6)

HEAD = f"Task 3 ensemble (FTR + BERT, threshold {T})"
systems = {
    HEAD: (ft_e, ft_esc),
    "Task 3 FTR alone": (ft_f, None),
    "Task 3 BERT alone": (ft_b, None),
    "Published IndicLID ensemble @0.6, no training": (pub_e, pub_esc),
    "Published IndicLID-FTR, no training": (pub_f, None),
    "Published IndicLID-BERT, no training": (pub_b, None),
    "Majority class (always valid Odia)": (["ori"] * len(te), None),
}
if os.path.exists(TASK1_FTR):
    systems["Task 1 FTR (benchmark-trained), applied unchanged"] = (ftr_predict(TASK1_FTR, Xn)[0], None)
else:
    print(f"(skipping Task 1 FTR reference: {TASK1_FTR} not found)")

valid_idx = [i for i, q in enumerate(y) if q == "valid_odia"]
res = {}
for name, (p, esc) in systems.items():
    m = metrics(y, p)
    m["odia_recall_on_756_valid_rows"] = float(np.mean([p[i] == "ori" for i in valid_idx]) * 100)
    if esc is not None: m["escalated_to_bert_pct"] = float(esc.mean() * 100)
    res[name] = m

# bootstrap CIs and paired differences (resampling test rows, B = 2000, numpy seed 0)
yb = np.array([q == "valid_odia" for q in y])
def arr(p): return np.array([x == "ori" for x in p])
def fast(yv, pv):
    acc = (yv == pv).mean()
    def prf(pos):
        tp = ((yv == pos) & (pv == pos)).sum(); fp = ((yv != pos) & (pv == pos)).sum(); fn = ((yv == pos) & (pv != pos)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), rc
    f_o, r_o = prf(True); f_r, r_r = prf(False)
    return np.array([acc, (f_o + f_r) / 2, f_o, r_r, r_o]) * 100
rng = np.random.default_rng(0); B = 2000
idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
KEYS = ["accuracy", "macro_f1", "odia_f1", "reject_recall", "odia_recall"]
boot = {}
for name in (HEAD, "Task 3 FTR alone"):
    s = np.array([fast(yb[i], arr(systems[name][0])[i]) for i in idx])
    boot[name] = {k: [float(np.percentile(s[:, j], 2.5)), float(np.percentile(s[:, j], 97.5))]
                  for j, k in enumerate(KEYS)}
diff = {}
h = arr(systems[HEAD][0])
for base in [n for n in systems if n != HEAD and n != "Task 3 BERT alone"
             and not n.startswith("Published IndicLID-")]:
    bb = arr(systems[base][0])
    d = np.array([fast(yb[i], h[i])[1] - fast(yb[i], bb[i])[1] for i in idx])
    diff[f"macro_f1: headline minus {base}"] = {
        "point": float(fast(yb, h)[1] - fast(yb, bb)[1]),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "share_of_resamples_le_0": float((d <= 0).mean())}

p = systems[HEAD][0]
def sl(ids):
    return {"n": len(ids), "n_reject": int(sum(y[i] == "reject" for i in ids)),
            "accuracy": float(np.mean([binary(p[i]) == y[i] for i in ids]) * 100)}
nw = [len(r["text"].split()) for r in te]
slices = {"roman": sl([i for i, r in enumerate(te) if r["variant"] == "roman"]),
          "mixed": sl([i for i, r in enumerate(te) if r["variant"] == "mixed"]),
          "<5 words": sl([i for i in range(len(te)) if nw[i] < 5]),
          "5-9 words": sl([i for i in range(len(te)) if 5 <= nw[i] < 10]),
          ">=10 words": sl([i for i in range(len(te)) if nw[i] >= 10])}

for name, m in res.items():
    print(f"{name:52} acc {m['accuracy']:6.2f}  macroF1 {m['macro_f1']:6.2f}  odiaF1 {m['odia_f1']:6.2f}  "
          f"rejectR {m['reject_recall']:6.2f}  odiaR(756) {m['odia_recall_on_756_valid_rows']:6.2f}"
          + (f"  toBERT {m['escalated_to_bert_pct']:5.1f}%" if "escalated_to_bert_pct" in m else ""))
print(json.dumps(boot, indent=1)); print(json.dumps(diff, indent=1)); print(json.dumps(slices, indent=1))

json.dump({"test_file_sha256": test_sha, "threshold_used": T, "results": res, "bootstrap_ci95": boot,
           "paired_differences": diff, "slices_headline": slices},
          open("out/test_results.json", "w"), indent=2)
with open("out/predictions_native_test.jsonl", "w") as f:            # ids and labels only, no comment text
    for i, r in enumerate(te):
        f.write(json.dumps({"id": r["id"], "gold": r["quality"], "variant": r["variant"], "n_words": nw[i],
                            "task3_ensemble": binary(ft_e[i]), "task3_ensemble_raw_label": ft_e[i],
                            "routed": "BERT" if ft_esc[i] else "FTR", "task3_ftr_conf": round(float(ft_c[i]), 6),
                            "task3_ftr": ft_f[i], "task3_bert": ft_b[i], "published_ensemble_0.6": pub_e[i]}) + "\n")
print("written out/test_results.json and out/predictions_native_test.jsonl")
