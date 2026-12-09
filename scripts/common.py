"""Shared pieces for Task 3 (Native Odia training), redone with the Task 1 settings.

Professor's instruction (7 Dec 2026): Task 3 must use the same training settings as Task 1:
preprocessing, learning rate, batch size, epochs, maximum sequence length, seeds, optimizer and
checkpoint-selection metric. Only the training data changes, to the Native Odia train file.
Validation comes only from the Native Odia training pool; the Native Odia test file is unchanged
and used once, for the final evaluation.

Every setting below is copied from the Task 1 notebook (notebooks/indiclid_ensemble_colab_v2.ipynb,
cells 10, 18, 22, 24). Where Task 1 had no equivalent, the choice is marked "NOT IN TASK 1".
"""
import json, random, re, collections, types
import numpy as np

SEED = 42                          # Task 1: SEED = 42 (splits, oversampling)
SPLIT = (0.80, 0.10)               # Task 1: 80 / 10 / 10. Test is fixed here, so the training pool
                                   # is split train : validation = 80 : 10, i.e. 8 : 1.

# Label scheme of the native files, mapped onto labels in the IndicLID label space.
QUALITY2LABEL = {"valid_odia": "ori", "reject": "other"}

# IndicLID-BERT output index -> code (official AI4Bharat inference code; Task 1 cell 8)
BERT_REV = {0: 'asm', 1: 'ben', 2: 'brx', 3: 'guj', 4: 'hin', 5: 'kan', 6: 'kas', 7: 'kok',
            8: 'mai', 9: 'mal', 10: 'mni', 11: 'mar', 12: 'nep', 13: 'ori', 14: 'pan',
            15: 'san', 16: 'snd', 17: 'tam', 18: 'tel', 19: 'urd', 20: 'eng', 21: 'other'}
BERT_IDX = {v: k for k, v in BERT_REV.items()}

WS = re.compile(r'\s+')
SPECIAL = re.compile(r'[@_!#$%^&*()<>?/\\|}{~:]')
EN = re.compile(r'[a-zA-Z0-9]')


def normalize(t):
    """Task 1 preprocessing, verbatim (cell 10): newlines to spaces, collapse whitespace, strip,
    lowercase. Applied identically to train, validation and test."""
    return WS.sub(' ', t.replace('\n', ' ')).strip().lower()


def roman_share(s):
    """Script gate from the official IndicLID code (Task 1 cell 12): >0.5 roman -> roman pipeline."""
    t = len(s) - len(SPECIAL.findall(s)) - len(re.findall(r'\s', s))
    return 0 if t <= 0 else len(EN.findall(s)) / t


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for r in rows:
        r["norm"] = normalize(r["text"])
        r["label"] = QUALITY2LABEL[r["quality"]]
    return rows


def split_train(rows):
    """Task 1 split procedure (cell 10) on the training pool only: per label, sort by id, shuffle
    with Random(42), first share to train, rest to validation; then shuffle each split with the same
    generator. Task 1 kept duplicate texts (no de-duplication), so this does too."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    rng = random.Random(SEED)
    tr, va = [], []
    for lab, items in sorted(by.items()):
        items = sorted(items, key=lambda x: x["id"]); rng.shuffle(items)
        n_tr = len(items) * 8 // 9             # SPLIT[0] / (SPLIT[0] + SPLIT[1]) = 8/9, exact
        tr += items[:n_tr]; va += items[n_tr:]
    rng.shuffle(tr); rng.shuffle(va)
    return tr, va


def balanced(rows, seed=SEED):
    """Task 1 `balanced_file` (cell 18), verbatim logic: every class resampled to the size of the
    largest class; the minority class keeps all its rows and is topped up with random repeats."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    target = max(len(v) for v in by.values())
    rg = random.Random(seed); out = []
    for lab, items in sorted(by.items()):
        out += rg.sample(items, target) if len(items) >= target else \
               items + [rg.choice(items) for _ in range(target - len(items))]
    rg.shuffle(out)
    return out


def write_ft(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            if r["norm"].strip():
                f.write(f"__label__{r['label']} {r['norm']}\n")


def binary(pred_label):
    """Predicted Odia -> valid_odia, anything else -> reject."""
    return "valid_odia" if pred_label == "ori" else "reject"


def metrics(gold_quality, pred_labels):
    """Binary metrics on valid_odia vs reject. Macro F1 here is the selection metric (Task 1 selected
    the FastText seed and the ensemble threshold by validation macro F1)."""
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score
    y = list(gold_quality); p = [binary(x) for x in pred_labels]
    pr, rc, f1, _ = precision_recall_fscore_support(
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
    """fasttext 0.9.x calls np.array(..., copy=False), which numpy 2.x rejects (Task 1 cell 2).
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


def build_bert(state_dict):
    """Task 1 `build_bert` (cell 8): rebuild the 22-label classifier from config, load weights."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification
    cfg = AutoConfig.from_pretrained('ai4bharat/IndicBERTv2-MLM-only', num_labels=22)
    model = AutoModelForSequenceClassification.from_config(cfg)
    missing, _ = model.load_state_dict(state_dict, strict=False, assign=True)
    assert not missing, f"missing weights: {missing}"
    return model


def bert_predict(model, tok, texts, batch_size=64, max_length=256):
    """Task 1 inference (cell 12): batch 64, max_length 256, no token_type_ids."""
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length)
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            out += [BERT_REV[k] for k in logits.argmax(1).tolist()]
    return out
