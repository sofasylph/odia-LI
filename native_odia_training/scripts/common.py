"""Shared pieces for the Native Odia training step (Group 4, Romanized LID).

Protocol (from the course slides "Native Odia Training"):
  * fine-tune freshly downloaded pre-trained models on the Native Odia TRAIN file only
  * validation split comes from the train file only
  * the Native Odia TEST file is unchanged and is used once, after training
  * no test labels for model selection, early stopping or threshold tuning
  * no benchmark (Bhasha-Abhijnaanam) data anywhere in this process
"""
import json, random, re, collections, types
import numpy as np

SEED = 42
VALID_FRAC = 0.20

# label scheme given by the training file: valid_odia vs reject.
# Mapped onto labels that already exist in the published IndicLID label space.
QUALITY2LABEL = {"valid_odia": "ori", "reject": "other"}

# IndicLID-BERT output index -> code (from the official AI4Bharat inference code)
BERT_REV = {0: 'asm', 1: 'ben', 2: 'brx', 3: 'guj', 4: 'hin', 5: 'kan', 6: 'kas', 7: 'kok',
            8: 'mai', 9: 'mal', 10: 'mni', 11: 'mar', 12: 'nep', 13: 'ori', 14: 'pan',
            15: 'san', 16: 'snd', 17: 'tam', 18: 'tel', 19: 'urd', 20: 'eng', 21: 'other'}
BERT_IDX = {v: k for k, v in BERT_REV.items()}

SPECIAL = re.compile(r'[@_!#$%^&*()<>?/\\|}{~:]')
EN = re.compile(r'[a-zA-Z0-9]')


def clean(text):
    """Official IndicLID pre_process is the identity. fastText needs one line, so only
    line breaks are replaced. Applied identically to train, validation and test."""
    return text.replace("\r", " ").replace("\n", " ").strip()


def roman_share(s):
    """Script gate from the official IndicLID code: >0.5 roman -> roman pipeline."""
    t = len(s) - len(SPECIAL.findall(s)) - len(re.findall(r'\s', s))
    return 0 if t <= 0 else len(EN.findall(s)) / t


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for r in rows:
        r["clean"] = clean(r["text"])
        r["label"] = QUALITY2LABEL[r["quality"]]
    return rows


def split_train(rows):
    """Exact-duplicate texts removed first (keep first occurrence), then a
    label-stratified 80/20 split with a fixed seed."""
    seen, dedup, dropped = set(), [], []
    for r in rows:
        if r["clean"] in seen:
            dropped.append(r)
            continue
        seen.add(r["clean"]); dedup.append(r)
    by = collections.defaultdict(list)
    for r in dedup:
        by[r["label"]].append(r)
    rng = random.Random(SEED)
    tr, va = [], []
    for lab in sorted(by):
        items = sorted(by[lab], key=lambda x: x["id"])
        rng.shuffle(items)
        k = round(len(items) * VALID_FRAC)
        va += items[:k]; tr += items[k:]
    rng.shuffle(tr); rng.shuffle(va)
    return tr, va, dropped


def oversample(rows, seed=SEED):
    """Balance classes by sampling the minority class with replacement (same approach
    as the earlier Track B training)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    target = max(len(v) for v in by.values())
    rng = random.Random(seed); out = []
    for lab in sorted(by):
        items = by[lab]
        out += items + [rng.choice(items) for _ in range(target - len(items))]
    rng.shuffle(out)
    return out


def binary(pred_label):
    """Decision used for every metric: predicted Odia -> valid_odia, anything else -> reject."""
    return "valid_odia" if pred_label == "ori" else "reject"


def metrics(gold_quality, pred_labels):
    """Binary metrics on valid_odia vs reject."""
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score
    y = list(gold_quality); p = [binary(x) for x in pred_labels]
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, p, labels=["valid_odia", "reject"], zero_division=0)
    return {
        "n": len(y),
        "accuracy": accuracy_score(y, p) * 100,
        "macro_f1": f1_score(y, p, labels=["valid_odia", "reject"], average="macro",
                             zero_division=0) * 100,
        "balanced_accuracy": (rc[0] + rc[1]) / 2 * 100,
        "odia_precision": pr[0] * 100, "odia_recall": rc[0] * 100, "odia_f1": f1[0] * 100,
        "reject_precision": pr[1] * 100, "reject_recall": rc[1] * 100, "reject_f1": f1[1] * 100,
        "confusion": {"odia_as_odia": int(sum(a == b == "valid_odia" for a, b in zip(y, p))),
                      "odia_as_reject": int(sum(a == "valid_odia" and b == "reject" for a, b in zip(y, p))),
                      "reject_as_odia": int(sum(a == "reject" and b == "valid_odia" for a, b in zip(y, p))),
                      "reject_as_reject": int(sum(a == b == "reject" for a, b in zip(y, p)))},
    }


def patch_fasttext():
    """fasttext 0.9.x calls np.array(..., copy=False), which numpy 2.x rejects.
    Scoped shim: only fasttext's reference to numpy changes."""
    import fasttext.FastText as FT

    class _NumpyShim(types.ModuleType):
        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def array(obj, *a, **k):
            if k.get("copy") is False:
                k["copy"] = None
            return np.array(obj, *a, **k)

    FT.np = _NumpyShim("numpy_shim")
    import fasttext
    return fasttext
