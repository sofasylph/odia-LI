"""Single evaluation on the UNCHANGED Native Odia test file, after all training and selection.

Everything chosen earlier (FTR lr/epochs, BERT epoch, ensemble threshold) is read from files
written before this script runs. Nothing here is tuned. Baselines use freshly downloaded
published models with no training, and a majority-class predictor.
"""
import json, sys, hashlib, collections
import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import load, metrics, roman_share, patch_fasttext, BERT_REV, binary

TEST = "data/native_test.jsonl"
fasttext = patch_fasttext()
torch.set_num_threads(2)
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification

sel = json.load(open("out/threshold_selection.json"))
T = sel["selected_threshold"]
te = load(TEST)
X = [r["clean"] for r in te]; y = [r["quality"] for r in te]
share = np.array([roman_share(t) for t in X])
print(f"test rows {len(te)} {dict(collections.Counter(y))} | sha256 {hashlib.sha256(open(TEST,'rb').read()).hexdigest()[:16]}")


def ftr_predict(path):
    m = fasttext.load_model(path)
    lab, conf = m.predict(X)
    return ([l[0].replace("__label__", "").replace("_Latn", "") for l in lab],
            np.array([float(c[0]) for c in conf]))


tok = AutoTokenizer.from_pretrained("ai4bharat/IndicBERTv2-MLM-only")


def bert_predict(state_dict):
    cfg = AutoConfig.from_pretrained("ai4bharat/IndicBERTv2-MLM-only", num_labels=22)
    b = AutoModelForSequenceClassification.from_config(cfg)
    miss, _ = b.load_state_dict(state_dict, strict=False, assign=True); assert not miss
    b.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            e = tok(X[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=256)
            out += [BERT_REV[k] for k in b(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).logits.argmax(1).tolist()]
    del b
    return out


def ensemble(f_pred, f_conf, b_pred, t):
    esc = (f_conf <= t) & (share > 0.5)
    return [b_pred[i] if esc[i] else f_pred[i] for i in range(len(X))], esc


# fine-tuned models
ft_f, ft_c = ftr_predict("out/models/indiclid_ftr_native_ft.bin")
ft_b = bert_predict(torch.load("out/models/indiclid_bert_native_ft.pt", map_location="cpu"))
ft_e, ft_esc = ensemble(ft_f, ft_c, ft_b, T)
# published models, no training
pub_f, pub_c = ftr_predict("models/IndicLID-FTR.bin")
mp = torch.load("models/indiclid-bert.pt", map_location="cpu", weights_only=False); sd = mp.state_dict(); del mp
pub_b = bert_predict(sd); del sd
pub_e, pub_esc = ensemble(pub_f, pub_c, pub_b, 0.6)

systems = {
    f"Fine-tuned IndicLID ensemble (FTR + BERT, threshold {T})": (ft_e, ft_esc),
    "Fine-tuned IndicLID-FTR alone": (ft_f, None),
    "Fine-tuned IndicLID-BERT alone": (ft_b, None),
    "Published IndicLID ensemble @0.6, no training": (pub_e, pub_esc),
    "Published IndicLID-FTR, no training": (pub_f, None),
    "Published IndicLID-BERT, no training": (pub_b, None),
    "Majority class (always valid Odia)": (["ori"] * len(X), None),
}
res = {}
valid_idx = [i for i, q in enumerate(y) if q == "valid_odia"]
for name, (p, esc) in systems.items():
    m = metrics(y, p)
    m["odia_recall_on_756_valid_rows"] = float(np.mean([p[i] == "ori" for i in valid_idx]) * 100)
    if esc is not None: m["escalated_to_bert_pct"] = float(esc.mean() * 100)
    res[name] = m

# bootstrap CIs (headline, FTR alone) and paired differences vs baselines
yb = np.array([q == "valid_odia" for q in y])
def arr(p): return np.array([x == "ori" for x in p])
def fast(yv, pv):
    acc = (yv == pv).mean()
    def prf(pos):
        tp = ((yv == pos) & (pv == pos)).sum(); fp = ((yv != pos) & (pv == pos)).sum(); fn = ((yv == pos) & (pv != pos)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), rc
    f_o, r_o = prf(True); f_r, r_r = prf(False)
    return np.array([acc, (f_o + f_r) / 2, f_o, r_r]) * 100
rng = np.random.default_rng(0); B = 2000
idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
headline = list(systems)[0]
boot = {}
for name in (headline, "Fine-tuned IndicLID-FTR alone"):
    s = np.array([fast(yb[i], arr(systems[name][0])[i]) for i in idx])
    boot[name] = {k: [float(np.percentile(s[:, j], 2.5)), float(np.percentile(s[:, j], 97.5))]
                  for j, k in enumerate(["accuracy", "macro_f1", "odia_f1", "reject_recall"])}
diff = {}
h = arr(systems[headline][0])
for base in ("Published IndicLID ensemble @0.6, no training", "Majority class (always valid Odia)",
             "Fine-tuned IndicLID-FTR alone"):
    bb = arr(systems[base][0])
    d = np.array([fast(yb[i], h[i])[1] - fast(yb[i], bb[i])[1] for i in idx])
    diff[f"macro_f1: headline minus {base}"] = {
        "point": float(fast(yb, h)[1] - fast(yb, bb)[1]),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "share_of_resamples_le_0": float((d <= 0).mean())}

# slices for the headline system
p = systems[headline][0]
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
    print(f"{name:58} acc {m['accuracy']:6.2f}  macroF1 {m['macro_f1']:6.2f}  odiaF1 {m['odia_f1']:6.2f}  "
          f"rejectR {m['reject_recall']:6.2f}  odiaR(756) {m['odia_recall_on_756_valid_rows']:6.2f}")
print(json.dumps(boot, indent=1)); print(json.dumps(diff, indent=1)); print(json.dumps(slices, indent=1))

json.dump({"test_file_sha256": hashlib.sha256(open(TEST, 'rb').read()).hexdigest(),
           "threshold_used": T, "results": res, "bootstrap_ci95": boot,
           "paired_differences": diff, "slices_headline": slices},
          open("out/test_results.json", "w"), indent=2)
with open("out/predictions_native_test.jsonl", "w") as f:            # no comment text
    for i, r in enumerate(te):
        f.write(json.dumps({"id": r["id"], "gold": r["quality"], "variant": r["variant"],
                            "n_words": nw[i], "finetuned_ensemble": binary(ft_e[i]),
                            "finetuned_ensemble_raw_label": ft_e[i], "routed": "BERT" if ft_esc[i] else "FTR",
                            "ftr_conf": round(float(ft_c[i]), 6), "finetuned_ftr": ft_f[i],
                            "finetuned_bert": ft_b[i], "published_ensemble_0.6": pub_e[i]}) + "\n")
print("written out/test_results.json and out/predictions_native_test.jsonl")
