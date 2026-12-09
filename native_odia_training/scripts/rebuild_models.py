"""Rebuild the two fine-tuned models from the published downloads + the small delta files.

  python rebuild_models.py --published_ftr IndicLID-FTR.bin --published_bert basline_nn_simple.pt

Published files: https://huggingface.co/ai4bharat/IndicLID-FTR (model_baseline_roman.bin)
                 https://huggingface.co/ai4bharat/IndicLID-BERT (basline_nn_simple.pt)
Writes indiclid_ftr_native_ft.bin and indiclid_bert_native_ft.pt, then checks them against
expected_hashes.json so you know the rebuild is bit-for-bit the model that was evaluated.
"""
import argparse, hashlib, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import patch_fasttext

ap = argparse.ArgumentParser()
ap.add_argument("--published_ftr", required=True)
ap.add_argument("--published_bert", required=True)
ap.add_argument("--deltas", default="models")
ap.add_argument("--out", default="models")
a = ap.parse_args()
exp = json.load(open(os.path.join(a.deltas, "expected_hashes.json")))

fasttext = patch_fasttext()
ft = fasttext.load_model(a.published_ftr)
d = np.load(os.path.join(a.deltas, "ftr_native_delta.npz"))
inp = ft.get_input_matrix().astype(np.float32)
inp[d["rows"]] = d["values"]
ft.set_matrices(inp, d["output"])
ftr_out = os.path.join(a.out, "indiclid_ftr_native_ft.bin")
ft.save_model(ftr_out)
got = hashlib.sha256(open(ftr_out, "rb").read()).hexdigest()
print("FTR  rebuilt:", ftr_out, "| matches evaluated model:", got == exp["ftr_bin_sha256"])

mp = torch.load(a.published_bert, map_location="cpu", weights_only=False)   # pickled 2023 object
sd = mp.state_dict(); del mp
sd.update(torch.load(os.path.join(a.deltas, "bert_native_delta.pt"), map_location="cpu"))
h = hashlib.sha256()
for k in sorted(sd):
    h.update(k.encode()); h.update(sd[k].detach().contiguous().numpy().tobytes())
bert_out = os.path.join(a.out, "indiclid_bert_native_ft.pt")
torch.save(sd, bert_out)
print("BERT rebuilt:", bert_out, "| matches evaluated model:", h.hexdigest() == exp["bert_state_dict_sha256"])
print("Load BERT with AutoModelForSequenceClassification.from_config("
      "AutoConfig.from_pretrained('ai4bharat/IndicBERTv2-MLM-only', num_labels=22)) "
      "then load_state_dict(torch.load(path), strict=False).")
