"""Fine-tune the PUBLISHED IndicLID-BERT on the Native Odia train split.

Recipe (same as the earlier Track B fine-tune, and the paper's unfreeze-layer-1 setting):
last encoder layer + pooler + classifier trainable, everything else frozen; AdamW, lr 2e-5,
batch 32; dropout active during training. max_length 256 for both training and inference.
Labels: valid_odia -> 'ori' (index 13), reject -> 'other' (index 21) of the published 22-way head.
Classes balanced by oversampling the reject class.
Epoch chosen on the validation split only (early stopping, patience 3). Test file not read.
"""
import json, sys, time, argparse, collections
import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import load, split_train, oversample, metrics, BERT_REV, BERT_IDX, SEED

ap = argparse.ArgumentParser()
ap.add_argument("--published", default="models/indiclid-bert.pt")
ap.add_argument("--train", default="data/native_train.jsonl")
ap.add_argument("--max_epochs", type=int, default=8)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--out_model", default="out/models/indiclid_bert_native_ft.pt")
ap.add_argument("--out_json", default="out/bert_finetune.json")
args = ap.parse_args()

torch.set_num_threads(2)
torch.manual_seed(SEED); np.random.seed(SEED)
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification

t0 = time.time()
TOK = AutoTokenizer.from_pretrained("ai4bharat/IndicBERTv2-MLM-only")
mp = torch.load(args.published, map_location="cpu", weights_only=False)   # pickled 2023 object
SD = mp.state_dict(); del mp


def build():
    cfg = AutoConfig.from_pretrained("ai4bharat/IndicBERTv2-MLM-only", num_labels=22)
    m = AutoModelForSequenceClassification.from_config(cfg)
    missing, _ = m.load_state_dict({k: v.clone() for k, v in SD.items()}, strict=False, assign=True)
    assert not missing, missing
    return m


MAXLEN, BATCH, LR = 256, 32, 2e-5


@torch.no_grad()
def predict(model, texts, bs=64):
    model.eval(); out = []
    for i in range(0, len(texts), bs):
        e = TOK(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN)
        out += [BERT_REV[k] for k in model(input_ids=e["input_ids"],
                                           attention_mask=e["attention_mask"]).logits.argmax(1).tolist()]
    return out


tr, va, _ = split_train(load(args.train))
tr_bal = oversample(tr)
Xva = [r["clean"] for r in va]; yva = [r["quality"] for r in va]
print(f"train {len(tr)} -> balanced {len(tr_bal)} {dict(collections.Counter(r['label'] for r in tr_bal))} "
      f"| validation {len(va)}", flush=True)

model = build()
zero_shot = metrics(yva, predict(model, Xva))
print(f"zero-shot published BERT on validation: macroF1 {zero_shot['macro_f1']:.2f} acc {zero_shot['accuracy']:.2f} "
      f"odia R {zero_shot['odia_recall']:.2f} reject R {zero_shot['reject_recall']:.2f} ({time.time()-t0:.0f}s)", flush=True)

for p in model.parameters(): p.requires_grad = False
for mod in (model.bert.encoder.layer[-1], model.bert.pooler, model.classifier):
    for p in mod.parameters(): p.requires_grad = True
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
lossf = torch.nn.CrossEntropyLoss()
g = torch.Generator().manual_seed(SEED)

history, best, best_state, bad = [], None, None, 0
for ep in range(1, args.max_epochs + 1):
    model.train(); order = torch.randperm(len(tr_bal), generator=g).tolist(); run = 0.0; steps = 0
    for i in range(0, len(order), BATCH):
        b = [tr_bal[k] for k in order[i:i + BATCH]]
        e = TOK([r["clean"] for r in b], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN)
        y = torch.tensor([BERT_IDX[r["label"]] for r in b])
        loss = lossf(model(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).logits, y)
        loss.backward(); opt.step(); opt.zero_grad(); run += loss.item(); steps += 1
    pv = predict(model, Xva); m = metrics(yva, pv)
    history.append({"epoch": ep, "train_loss": run / steps, "steps": steps,
                    **{k: m[k] for k in ("macro_f1", "accuracy", "odia_recall", "reject_recall")}})
    print(f"  epoch {ep}: loss {run/steps:.4f}  valid macroF1 {m['macro_f1']:6.2f}  acc {m['accuracy']:6.2f}  "
          f"odia R {m['odia_recall']:6.2f}  reject R {m['reject_recall']:6.2f}  ({time.time()-t0:.0f}s)", flush=True)
    # selection rule (fixed before running): best validation macro F1; ties -> earlier epoch
    if best is None or m["macro_f1"] > best["macro_f1"] + 1e-9:
        best = history[-1]; bad = 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best_val_preds = pv
    else:
        bad += 1
        if bad >= args.patience:
            print(f"  early stop: no validation improvement for {args.patience} epochs", flush=True); break

print("SELECTED:", best, flush=True)
import os; os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
torch.save(best_state, args.out_model)
json.dump({
    "model": "IndicLID-BERT (published ai4bharat/IndicLID-BERT, fine-tuned)",
    "label_mapping": {"valid_odia": "ori (index 13)", "reject": "other (index 21)"},
    "zero_shot_published_on_validation": zero_shot,
    "history": history, "selected": best,
    "training_settings": {"optimizer": "AdamW (torch default weight decay 0.01)", "learning_rate": LR,
                          "batch_size": BATCH, "max_length": MAXLEN, "epochs_run": len(history),
                          "selected_epoch": best["epoch"], "max_epochs": args.max_epochs,
                          "early_stopping_patience": args.patience,
                          "trainable_params": trainable, "total_params": total,
                          "unfrozen": "last encoder layer + pooler + classifier",
                          "class_balancing": "oversample reject to 901", "rows_per_epoch": len(tr_bal),
                          "seed": SEED},
    "validation_predictions_selected_epoch": dict(zip([r["id"] for r in va], best_val_preds)),
}, open(args.out_json, "w"), indent=2)
print(f"done in {time.time()-t0:.0f}s", flush=True)
