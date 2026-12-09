"""Recreate the two evaluated Task 3 models from the shipped files and check they are bit-for-bit the
models that were evaluated.

  python scripts/rebuild_models.py --published_bert models/indiclid-bert.pt

FastText: models/indiclid_ftr_native.bin.gz is the full trained model, compressed (8 MB).
BERT: only the 20 trained tensors are shipped (models/bert_native_delta.pt, last layer + pooler +
classifier); they are applied to the published IndicLID-BERT
(https://huggingface.co/ai4bharat/IndicLID-BERT, basline_nn_simple.pt).
Writes out/models/indiclid_ftr_native.bin and out/models/indiclid_bert_native.pt.
Rerunning scripts/ftr_train.py and scripts/bert_train.py also recreates both; this is the shortcut.
"""
import argparse, gzip, hashlib, json, os, shutil
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--published_bert", default="models/indiclid-bert.pt")
ap.add_argument("--shipped", default="models")
ap.add_argument("--out", default="out/models")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
exp = json.load(open(os.path.join(a.shipped, "expected_hashes.json")))

ftr_out = os.path.join(a.out, "indiclid_ftr_native.bin")
with gzip.open(os.path.join(a.shipped, "indiclid_ftr_native.bin.gz"), "rb") as src, open(ftr_out, "wb") as dst:
    shutil.copyfileobj(src, dst)
got = hashlib.sha256(open(ftr_out, "rb").read()).hexdigest()
print("FTR  rebuilt:", ftr_out, "| matches evaluated model:", got == exp["ftr_bin_sha256"])

mp = torch.load(a.published_bert, map_location="cpu", weights_only=False)   # pickled 2023 object
sd = mp.state_dict(); del mp
sd.update(torch.load(os.path.join(a.shipped, "bert_native_delta.pt"), map_location="cpu"))
h = hashlib.sha256()
for k in sorted(sd):
    h.update(k.encode()); h.update(sd[k].detach().contiguous().numpy().tobytes())
bert_out = os.path.join(a.out, "indiclid_bert_native.pt")
torch.save(sd, bert_out)
print("BERT rebuilt:", bert_out, "| matches evaluated model:", h.hexdigest() == exp["bert_state_dict_sha256"])
