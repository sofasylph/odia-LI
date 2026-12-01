"""Fine-tune the PUBLISHED IndicLID-FTR on the Native Odia train split.

fastText's library cannot resume training a supervised model, so this script re-implements
fastText's supervised model in PyTorch, loads the published weights into it, checks that it
reproduces the published model's predictions exactly, and only then continues training.

  hidden  = mean of input rows for: each token's word id + char n-gram ids, the </s> token,
            and word n-gram hashes (wordNgrams=4)           -- fastText Dictionary::getLine
  output  = hierarchical softmax over the 22 IndicLID labels -- tree rebuilt from label counts
  update  = plain SGD, batch size 1, lr decayed linearly to 0 -- fastText's own schedule

Labels: valid_odia -> __label__ori, reject -> __label__other (both already exist in the
published label space). Classes are balanced by oversampling the reject class.
Settings (lr, epochs) are chosen on the validation split only. The test file is not read.
"""
import json, re, sys, time, collections, argparse
import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import load, split_train, oversample, metrics, patch_fasttext, SEED

ap = argparse.ArgumentParser()
ap.add_argument("--published", default="models/IndicLID-FTR.bin")
ap.add_argument("--train", default="data/native_train.jsonl")
ap.add_argument("--out_model", default="out/models/indiclid_ftr_native_ft.bin")
ap.add_argument("--out_json", default="out/ftr_finetune.json")
args = ap.parse_args()

fasttext = patch_fasttext()
torch.manual_seed(SEED); np.random.seed(SEED)
t0 = time.time()

# ------------------------------------------------------------------ published model
ft = fasttext.load_model(args.published)
fa = ft.f.getArgs()
DIM, WNG, BUCKET = fa.dim, fa.wordNgrams, fa.bucket
assert str(fa.loss).endswith("hs"), "published model is expected to use hierarchical softmax"
labels, counts = ft.get_labels(include_freq=True)
labels = [l.replace("__label__", "").replace("_Latn", "") for l in labels]
OSZ = len(labels)
IN0 = ft.get_input_matrix().astype(np.float32)        # (nwords + bucket, dim)
OUT0 = ft.get_output_matrix().astype(np.float32)      # (osz, dim); rows 0..osz-2 = tree nodes
NWORDS = IN0.shape[0] - BUCKET
print(f"published FTR: dim={DIM} wordNgrams={WNG} bucket={BUCKET} nwords={NWORDS} labels={OSZ}", flush=True)

# ------------------------------------------------------------------ fastText tokenisation
WS = re.compile(r"[ \n\r\t\v\f\x00]+")                 # fastText readWord whitespace set


def fthash(s):
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= (b - 256) & 0xFFFFFFFF if b >= 128 else b   # uint32_t(int8_t(c)) quirk
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def s64(h32):
    """fastText stores word hashes as int32 and widens them to uint64 -> sign extension."""
    return h32 | 0xFFFFFFFF00000000 if h32 >= 0x80000000 else h32


def line_ids(text):
    toks = [t for t in WS.split(text) if t] + ["</s>"]
    ids, hashes = [], []
    for t in toks:
        ids.extend(int(i) for i in ft.get_subwords(t)[1])  # in-vocab: word id + char n-grams
        hashes.append(s64(fthash(t)))
    for i in range(len(hashes)):
        h = hashes[i]
        for j in range(i + 1, min(len(hashes), i + WNG)):
            h = (h * 116049371 + hashes[j]) & 0xFFFFFFFFFFFFFFFF
            ids.append(NWORDS + h % BUCKET)
    return ids


# ------------------------------------------------------------------ hierarchical softmax tree
def build_tree(cnts):
    n = len(cnts)
    tree = [dict(parent=-1, left=-1, right=-1, count=1e15, binary=False) for _ in range(2 * n - 1)]
    for i in range(n):
        tree[i]["count"] = cnts[i]
    leaf, node = n - 1, n
    for i in range(n, 2 * n - 1):
        mini = [0, 0]
        for j in range(2):
            if leaf >= 0 and tree[leaf]["count"] < tree[node]["count"]:
                mini[j] = leaf; leaf -= 1
            else:
                mini[j] = node; node += 1
        tree[i]["left"], tree[i]["right"] = mini
        tree[i]["count"] = tree[mini[0]]["count"] + tree[mini[1]]["count"]
        tree[mini[0]]["parent"] = i; tree[mini[1]]["parent"] = i
        tree[mini[1]]["binary"] = True
    paths, codes = [], []
    for i in range(n):
        p, c, j = [], [], i
        while tree[j]["parent"] != -1:
            p.append(tree[j]["parent"] - n); c.append(tree[j]["binary"]); j = tree[j]["parent"]
        paths.append(p); codes.append(c)
    return paths, codes


PATHS, CODES = build_tree(list(counts))
# dense leaf-path matrices for vectorised prediction
P = torch.zeros(OSZ, OSZ - 1); S = torch.zeros(OSZ, OSZ - 1)   # membership, sign(+1 right / -1 left)
for i, (p, c) in enumerate(zip(PATHS, CODES)):
    for node, code in zip(p, c):
        P[i, node] = 1.0; S[i, node] = 1.0 if code else -1.0


def leaf_logprobs(hidden, out_w):
    """fastText HierarchicalSoftmaxLoss::dfs scoring: log(sigmoid(f)+1e-5) on the right
    branch, log(1-sigmoid(f)+1e-5) on the left."""
    f = torch.sigmoid(hidden @ out_w[: OSZ - 1].T)                 # (B, osz-1)
    right = torch.log(f + 1e-5); left = torch.log(1 - f + 1e-5)
    contrib = torch.where(S.unsqueeze(0) > 0, right.unsqueeze(1), left.unsqueeze(1))  # (B, osz, osz-1)
    return (contrib * P.unsqueeze(0)).sum(-1)                      # (B, osz)


def predict(emb, out_w, id_lists):
    with torch.no_grad():
        flat = torch.tensor([i for ids in id_lists for i in ids], dtype=torch.long)
        offs = torch.tensor(np.cumsum([0] + [len(x) for x in id_lists[:-1]]), dtype=torch.long)
        h = emb(flat, offs)
        lp = leaf_logprobs(h, out_w)
        best = lp.argmax(1)
        return [labels[k] for k in best.tolist()], torch.exp(lp.max(1).values).tolist()


# ------------------------------------------------------------------ data (train file only)
tr, va, _ = split_train(load(args.train))
import os; os.makedirs("out", exist_ok=True)
json.dump({"seed": SEED, "valid_frac": 0.2, "train": [r["id"] for r in tr], "validation": [r["id"] for r in va]},
          open("out/split_ids.json", "w"), indent=1)
tr_bal = oversample(tr)
ids_tr = {r["id"]: line_ids(r["clean"]) for r in tr}
ids_va = [line_ids(r["clean"]) for r in va]
LAB = {l: k for k, l in enumerate(labels)}
print(f"train {len(tr)} -> balanced {len(tr_bal)} {dict(collections.Counter(r['label'] for r in tr_bal))} "
      f"| validation {len(va)}", flush=True)

# ------------------------------------------------------------------ 1. exactness check
emb0 = torch.nn.EmbeddingBag.from_pretrained(torch.from_numpy(IN0), freeze=True, mode="mean")
out0 = torch.from_numpy(OUT0)
check_rows = tr + va
mine_lab, mine_p = predict(emb0, out0, [line_ids(r["clean"]) for r in check_rows])
ft_lab, ft_p = ft.predict([r["clean"] for r in check_rows])
ft_lab = [l[0].replace("__label__", "").replace("_Latn", "") for l in ft_lab]; ft_p = [float(p[0]) for p in ft_p]
hid_mine = emb0(torch.tensor(line_ids(check_rows[0]["clean"])).unsqueeze(0)).numpy()[0]
hid_ft = ft.get_sentence_vector(check_rows[0]["clean"])
exact = {
    "rows_checked": len(check_rows),
    "top1_label_agreement_pct": float(np.mean([a == b for a, b in zip(mine_lab, ft_lab)]) * 100),
    "max_abs_prob_diff": float(np.max(np.abs(np.array(mine_p) - np.array(ft_p)))),
    "hidden_vector_max_abs_diff_row0": float(np.max(np.abs(hid_mine - hid_ft))),
}
print("reimplementation vs published fastText:", exact, flush=True)
assert exact["top1_label_agreement_pct"] == 100.0 and exact["max_abs_prob_diff"] < 1e-3, "reimplementation mismatch"

zs_lab, _ = predict(emb0, out0, ids_va)
zero_shot_valid = metrics([r["quality"] for r in va], zs_lab)
print(f"zero-shot published FTR on validation: macroF1 {zero_shot_valid['macro_f1']:.2f} "
      f"acc {zero_shot_valid['accuracy']:.2f} reject recall {zero_shot_valid['reject_recall']:.2f}", flush=True)
del emb0


# ------------------------------------------------------------------ 2. fine-tuning
def finetune(lr, epochs):
    torch.manual_seed(SEED)
    emb = torch.nn.EmbeddingBag.from_pretrained(torch.from_numpy(IN0.copy()), freeze=False,
                                                mode="mean", sparse=True)
    out_w = torch.nn.Parameter(torch.from_numpy(OUT0.copy()))
    opt = torch.optim.SGD([{"params": emb.parameters()}, {"params": [out_w]}], lr=lr)
    total = epochs * len(tr_bal); step = 0
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    for ep in range(epochs):
        for r in tr_bal:                                        # fixed, pre-shuffled order
            cur = lr * (1.0 - step / total)
            for g in opt.param_groups: g["lr"] = cur
            tgt = LAB[r["label"]]
            node = torch.tensor(PATHS[tgt]); code = torch.tensor(CODES[tgt], dtype=torch.float32)
            h = emb(torch.tensor(ids_tr[r["id"]]).unsqueeze(0))[0]
            loss = bce(out_w[node] @ h, code, reduction="sum")     # fastText: sum over path
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
    return emb, out_w.detach()


GRID_LR, GRID_EP = [0.01, 0.05, 0.1], [1, 2, 3, 5, 10]
results = []
for lr in GRID_LR:
    for ep in GRID_EP:
        emb, ow = finetune(lr, ep)
        lab_v, _ = predict(emb, ow, ids_va)
        m = metrics([r["quality"] for r in va], lab_v)
        results.append({"lr": lr, "epochs": ep, **{k: m[k] for k in
                        ("macro_f1", "accuracy", "balanced_accuracy", "odia_recall", "reject_recall")}})
        print(f"  lr {lr:<5} epochs {ep:<3} valid macroF1 {m['macro_f1']:6.2f}  acc {m['accuracy']:6.2f}  "
              f"odia R {m['odia_recall']:6.2f}  reject R {m['reject_recall']:6.2f}  ({time.time()-t0:.0f}s)", flush=True)
        del emb, ow

# selection rule (fixed before running): highest validation macro F1;
# ties -> smaller lr (closer to the published model) -> fewer epochs
best = sorted(results, key=lambda x: (-round(x["macro_f1"], 6), x["lr"], x["epochs"]))[0]
print("SELECTED:", best, flush=True)

# ------------------------------------------------------------------ 3. final model -> fastText .bin
emb, ow = finetune(best["lr"], best["epochs"])
lab_mine, p_mine = predict(emb, ow, ids_va)
ft.set_matrices(emb.weight.detach().numpy().astype(np.float32), ow.numpy().astype(np.float32))
import os; os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
ft.save_model(args.out_model)
re_ft = fasttext.load_model(args.out_model)
lab_bin, p_bin = re_ft.predict([r["clean"] for r in va])
lab_bin = [l[0].replace("__label__", "").replace("_Latn", "") for l in lab_bin]
saved_check = {
    "top1_agreement_pct": float(np.mean([a == b for a, b in zip(lab_mine, lab_bin)]) * 100),
    "max_abs_prob_diff": float(np.max(np.abs(np.array(p_mine) - np.array([float(p[0]) for p in p_bin])))),
}
print("saved .bin reproduces the fine-tuned PyTorch model:", saved_check, flush=True)
final_valid = metrics([r["quality"] for r in va], lab_bin)

json.dump({
    "model": "IndicLID-FTR (published ai4bharat/IndicLID-FTR, fine-tuned)",
    "published_args": {"dim": DIM, "wordNgrams": WNG, "minn": fa.minn, "maxn": fa.maxn,
                       "bucket": BUCKET, "loss": "hs", "labels": OSZ},
    "label_mapping": {"valid_odia": "__label__ori_Latn", "reject": "__label__other"},
    "reimplementation_check": exact,
    "zero_shot_published_on_validation": zero_shot_valid,
    "grid": results, "selected": best,
    "training_settings": {"optimizer": "SGD (fastText-style, no momentum)", "batch_size": 1,
                          "learning_rate": best["lr"], "lr_schedule": "linear decay to 0",
                          "epochs": best["epochs"], "class_balancing": "oversample reject to 901",
                          "rows_per_epoch": len(tr_bal), "seed": SEED},
    "saved_model_check": saved_check,
    "final_on_validation": final_valid,
}, open(args.out_json, "w"), indent=2)
print(f"done in {time.time()-t0:.0f}s", flush=True)
