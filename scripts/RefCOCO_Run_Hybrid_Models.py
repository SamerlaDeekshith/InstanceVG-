"""
Runner for the four hybrid models (candidate-selection protocol)
-----------------------------------------------------------------
Keep this file in the SAME folder as
RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT.py (it reuses that script).

  python RefCOCO_Run_Hybrid_Models.py --model mobilenetv4_mobilebert --quick
  python RefCOCO_Run_Hybrid_Models.py --model mobilenetv4_mobilebert
  python RefCOCO_Run_Hybrid_Models.py --model mobilenetv4_mobilebert --no-category
  python RefCOCO_Run_Hybrid_Models.py --model resnet18_bigru
  python RefCOCO_Run_Hybrid_Models.py --model efficientnet_distilbert
  python RefCOCO_Run_Hybrid_Models.py --model mobilevit_tinybert

Models
  mobilenetv4_mobilebert   MobileNetV4 + MobileBERT, spatial cross-attention  (PROPOSED)
  resnet18_bigru           ResNet-18 (CNN) + BiGRU (RNN trained from scratch), attention fusion
  efficientnet_distilbert  EfficientNet-B0 + DistilBERT, cross-attention
  mobilevit_tinybert       MobileViT-S (CNN+ViT hybrid) + TinyBERT, cross-attention

--quick   tiny smoke test (3 epochs, small subset). Use it ONLY to check that the
          pipeline runs; its numbers are not for the paper.
--no-category   strict ablation: candidate category labels are hidden from the model.

All models use the same data, protocol and training settings, so the comparison is
fair. Report the numbers each run prints; nothing is assumed.
"""

import argparse
import importlib
import json
import os
import re
from collections import Counter

MODELS = {
    "mobilenetv4_mobilebert": ("mobilenetv4_conv_small.e2400_r224_in1k", "google/mobilebert-uncased"),
    "efficientnet_distilbert": ("efficientnet_b0", "distilbert-base-uncased"),
    "mobilevit_tinybert": ("mobilevit_s.cvnets_in1k", "huawei-noah/TinyBERT_General_4L_312D"),
    "resnet18_bigru": ("resnet18", "scratch_BiGRU"),
    "yolo26n_bigru": ("yolo26n", "scratch_BiGRU"),
    "mobilenetv4_bigru": ("mobilenetv4_conv_small.e2400_r224_in1k", "scratch_BiGRU"),
    "efficientnet_bigru": ("efficientnet_b0", "scratch_BiGRU"),
}

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=sorted(MODELS))
parser.add_argument("--no-category", action="store_true")
parser.add_argument("--quick", action="store_true")
args = parser.parse_args()
if args.quick:
    os.environ["EIVG_QUICK"] = "1"      # must be set BEFORE the base script is imported

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

base = importlib.import_module("RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT")


# --------------- ResNet-18 + BiGRU: language encoder trained from scratch ---------------

def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def install_bigru():
    """Replace the pretrained-text path with a word-level BiGRU trained from scratch."""
    Original = base.CandidateSelector

    # vocabulary from TRAINING expressions only (unseen test words become <unk>)
    with open(base.DATA_JSON, "r", encoding="utf-8") as f:
        records = json.load(f)
    counts = Counter()
    for rec in records:
        if str(rec.get("split", "")) == "train":
            counts.update(tokenize(str(rec.get("expression", ""))))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, c in counts.items():
        if c >= 2:
            vocab[word] = len(vocab)
    print(f"BiGRU vocabulary (train words seen >= 2 times): {len(vocab):,}")

    def cache_text_features(expressions):
        L = base.MAX_TEXT_LENGTH
        ids = torch.zeros((len(expressions), L, 1), dtype=torch.int32)
        masks = torch.zeros((len(expressions), L), dtype=torch.bool)
        for i, expr in enumerate(expressions):
            toks = [vocab.get(w, 1) for w in tokenize(expr)][:L] or [1]
            ids[i, :len(toks), 0] = torch.tensor(toks, dtype=torch.int32)
            masks[i, :len(toks)] = True
        return {"keys": expressions, "feats": ids, "masks": masks, "text_params": 0}

    class GRUCandidateSelector(Original):
        def __init__(self, vis_dim, vocab_size):
            super().__init__(vis_dim, 512)
            self.emb = nn.Embedding(vocab_size, 300, padding_idx=0)
            self.emb_drop = nn.Dropout(0.2)
            self.gru = nn.GRU(300, 256, batch_first=True, bidirectional=True)

        def forward(self, crop, ctx, geom, cat, valid, text, text_mask):
            ids = text.squeeze(-1).long()
            lengths = text_mask.sum(1).clamp(min=1).cpu()
            packed = pack_padded_sequence(self.emb_drop(self.emb(ids)), lengths,
                                          batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
            return super().forward(crop, ctx, geom, cat, valid, out, text_mask)

    base.cache_text_features = cache_text_features
    base.CandidateSelector = lambda vis_dim, text_dim: GRUCandidateSelector(vis_dim, len(vocab))


vision_name, text_name = MODELS[args.model]
base.VISION_MODEL_NAME = vision_name
base.TEXT_MODEL_NAME = text_name
base.USE_CATEGORY = not args.no_category
if text_name == "scratch_BiGRU":
    install_bigru()

print(f"MODEL: {args.model} | vision: {vision_name} | language: {text_name} | "
      f"categories used: {base.USE_CATEGORY} | quick: {args.quick}")
base.main()
