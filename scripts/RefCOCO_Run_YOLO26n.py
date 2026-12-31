"""
YOLO26n + BiGRU, run through your existing RefCOCO scripts.

Protocol is unchanged (ground-truth candidate boxes, same splits, same head);
only the image network is replaced by the YOLO26n backbone.

Put this file in the same Drive folder as RefCOCO_Run_Hybrid_Models.py.
    pip install ultralytics timm transformers
    python RefCOCO_Run_YOLO26n.py --quick     # crash check only
    python RefCOCO_Run_YOLO26n.py             # real run

NOTE FOR THE PAPER: the YOLO26n weights were pretrained on COCO, and the RefCOCO
val/testA/testB images come from COCO. State this overlap.
"""
import os
import runpy
import sys

import timm
import torch
import torch.nn.functional as F
from torch import nn

WEIGHTS = "yolo26n.pt"
MEAN = (0.485, 0.456, 0.406)   # the normalisation the existing scripts apply
STD = (0.229, 0.224, 0.225)


class YOLOBackbone(nn.Module):
    """YOLO26n backbone -> one vector per crop (average + max of P3, P4, P5)."""

    def __init__(self, weights=WEIGHTS):
        super().__init__()
        from ultralytics import YOLO

        net = YOLO(weights).model.float()
        # layers 0..10 are the backbone (strictly sequential, ends with C2PSA)
        self.layers = nn.ModuleList(list(net.model)[:11])
        assert type(self.layers[-1]).__name__ == "C2PSA", "unexpected YOLO layout"
        for p in self.parameters():
            p.requires_grad = True   # the calling script decides what to freeze
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        self.pretrained_cfg = self.default_cfg = {
            "mean": MEAN, "std": STD, "input_size": (3, 224, 224),
            "interpolation": "bilinear", "crop_pct": 1.0,
        }
        with torch.no_grad():
            training = self.training
            self.eval()
            self.num_features = self.forward(torch.zeros(1, 3, 64, 64)).shape[1]
            self.train(training)

    def forward(self, x):
        x = x * self.std + self.mean          # YOLO expects pixels in [0, 1]
        outputs = []
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index in (4, 6, 10):
                outputs.append(x)
        return torch.cat(
            [torch.cat((F.adaptive_avg_pool2d(f, 1), F.adaptive_max_pool2d(f, 1)), 1).flatten(1)
             for f in outputs], 1)


_original_create_model = timm.create_model


def _create_model(name, *args, **kwargs):
    if str(name).startswith("yolo26n"):
        print("Image network: YOLO26n backbone (COCO pretrained)", flush=True)
        return YOLOBackbone()
    return _original_create_model(name, *args, **kwargs)


def register_in_runner(path):
    """Add the 'yolo26n_bigru' choice to the runner (does nothing if present)."""
    text = open(path, encoding="utf-8").read()
    if '"yolo26n_bigru"' in text:
        return
    anchor = '    "resnet18_bigru": ("resnet18", "scratch_BiGRU"),\n'
    if anchor not in text or 'if text_name == "scratch_BiGRU":' not in text:
        sys.exit("The runner does not look as expected. Send me RefCOCO_Run_Hybrid_Models.py.")
    entry = '    "yolo26n_bigru": ("yolo26n", "scratch_BiGRU"),\n'
    open(path, "w", encoding="utf-8").write(text.replace(anchor, anchor + entry, 1))
    print("Added yolo26n_bigru to the runner")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    runner = os.path.join(here, "RefCOCO_Run_Hybrid_Models.py")
    if not os.path.exists(runner):
        sys.exit(f"Not found: {runner}")
    register_in_runner(runner)
    timm.create_model = _create_model
    sys.path.insert(0, here)
    sys.argv = [runner, "--model", "yolo26n_bigru"] + sys.argv[1:]
    runpy.run_path(runner, run_name="__main__")
