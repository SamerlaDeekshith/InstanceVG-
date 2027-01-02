"""
High-accuracy reference: a pretrained vision-language model picks among the candidates
----------------------------------------------------------------------------------------
Qwen2.5-VL is shown the image and the sentence and writes one bounding box. The candidate
(ground-truth COCO box) that overlaps it most is the prediction, so the protocol is the
same as in the other RefCOCO_*.py scripts. No training. Scores are saved as an .npz file
that RefCOCO_Fusion.py can mix with the small models.

State these points in any paper that uses the result:
  * the model has billions of parameters, so it is an accuracy reference, NOT the mobile model;
  * it is pretrained on large public image-text data that may include COCO images and
    RefCOCO sentences, so it is not a clean "trained on RefCOCO train only" comparison.

Needs a GPU (Colab T4 is enough for the 3B model) and the COCO images.
    pip install -U transformers accelerate
    python scripts/run_refcoco.py RefCOCO_VLM_Snap.py --limit 40        # smoke test first
    python scripts/run_refcoco.py RefCOCO_VLM_Snap.py                   # val, testA, testB
    python scripts/run_refcoco.py RefCOCO_Fusion.py --out Fusion_results_vlm.csv --members \
        FT_probs_resnet18_bigru.npz FT_probs_efficientnet_distilbert.npz VLM_probs_Qwen2_5_VL_3B_Instruct.npz
Every answer is appended to VLM_boxes_<model>.jsonl at once, so an interrupted Colab
session continues where it stopped: run the same command again.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT as base  # noqa: E402
import RefCOCO_Improved as imp  # noqa: E402

PROMPT = 'Locate the object described by: "{}". Output its bounding box in JSON format.'
PREFIX = '```json\n[{"bbox_2d": ['          # the answer is forced to start as a box
SHARPNESS = 10.0                            # turns overlaps (0..1) into probabilities


def parse_box(text, resized, original):
    """First four numbers -> box in original pixels, or None. Sizes are (width, height)."""
    numbers = re.findall(r"\d+(?:\.\d+)?", text.split("]")[0])
    if len(numbers) < 4:
        return None
    sx, sy = original[0] / resized[0], original[1] / resized[1]
    x1, y1, x2, y2 = (float(v) for v in numbers[:4])
    x1, x2, y1, y2 = *sorted((x1 * sx, x2 * sx)), *sorted((y1 * sy, y2 * sy))
    return [x1, y1, x2, y2]


def overlaps(box, candidates):
    """IoU of one [x1, y1, x2, y2] box with COCO [x, y, w, h] candidates."""
    c = np.asarray(candidates, dtype=np.float64)
    x2, y2 = c[:, 0] + c[:, 2], c[:, 1] + c[:, 3]
    w = np.clip(np.minimum(x2, box[2]) - np.maximum(c[:, 0], box[0]), 0, None)
    h = np.clip(np.minimum(y2, box[3]) - np.maximum(c[:, 1], box[1]), 0, None)
    union = c[:, 2] * c[:, 3] + (box[2] - box[0]) * (box[3] - box[1]) - w * h
    return w * h / np.maximum(union, 1e-9)


def candidate_probabilities(box, candidates):
    """Probability per candidate; equal for all when there is no usable box."""
    iou = overlaps(box, candidates) if box else np.zeros(len(candidates))
    e = np.exp(SHARPNESS * iou)
    return e / e.sum()


class Qwen:
    def __init__(self, name, four_bit):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        # the T4 has no native bfloat16
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        kw = {"dtype": dtype, "device_map": {"": 0}, "attn_implementation": "sdpa"}
        if four_bit:                        # pip install bitsandbytes
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, **kw).eval()
        self.processor = AutoProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = "left"
        self.patch = self.processor.image_processor.patch_size
        print(f"{name}: {sum(p.numel() for p in self.model.parameters()):,} stored parameters, {dtype}", flush=True)

    @torch.inference_mode()
    def __call__(self, images, sentences):
        chat = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(s)}]}]
                for s in sentences]
        text = [self.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True) + PREFIX for c in chat]
        inputs = self.processor(text=text, images=images, padding=True, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=28, do_sample=False)
        answers = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        # the model answers in pixels of the resized image it was shown
        sizes = [(int(g[2]) * self.patch, int(g[1]) * self.patch) for g in inputs["image_grid_thw"]]
        return answers, sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--four-bit", action="store_true", help="needed for the 7B model on a 16 GB GPU")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="only the first N expressions of each split (smoke test)")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    out, tag = base.DATASET_DIR, base._tag(a.model.split("/")[-1])
    boxes_file = out / f"VLM_boxes_{tag}.jsonl"
    done = {}
    if boxes_file.is_file():
        for line in boxes_file.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done[(r["split"], r["row"])] = r["box"]
            except (json.JSONDecodeError, KeyError):
                pass                        # a line cut off by a disconnect is simply asked again

    t = imp.load_tables(quick=False)
    place = {i: k for k, i in enumerate(t["image_ids"])}
    rows = {s: t["rows"][s][:a.limit or None] for s in imp.EVAL_SPLITS}
    todo = [(s, k) for s in rows for k in range(len(rows[s])) if (s, k) not in done]
    print(f"already answered: {len(done):,} | to do: {len(todo):,}", flush=True)
    if todo:
        ask, start = Qwen(a.model, a.four_bit), time.time()
        with boxes_file.open("a", encoding="utf-8") as f:
            for begin in range(0, len(todo), a.batch):
                part = todo[begin:begin + a.batch]
                images = [Image.open(rows[s][k]["image_path"]).convert("RGB") for s, k in part]
                answers, sizes = ask(images, [rows[s][k]["expression"] for s, k in part])
                for (s, k), text, size, im in zip(part, answers, sizes, images):
                    done[(s, k)] = parse_box(text, size, im.size)
                    f.write(json.dumps({"split": s, "row": k, "box": done[(s, k)]}) + "\n")
                f.flush()
                n = begin + len(part)
                if (begin // a.batch) % 20 == 0 or n == len(todo):
                    print(f"  {n:,}/{len(todo):,} | about {(time.time() - start) / n * (len(todo) - n) / 60:.0f} min left", flush=True)
    report(rows, done, t, place, out, tag, a.limit)


def report(rows, done, t, place, out, tag, limit):
    table, probs = [], {}
    for s in rows:
        P, hit, missing = np.zeros((len(rows[s]), imp.MAX_CANDS), dtype=np.float16), [], 0
        for k, r in enumerate(rows[s]):
            box, cands, target = done[(s, k)], t["bboxes"][place[r["image_id"]]], t["position"][r["ann_id"]]
            p = candidate_probabilities(box, cands)
            P[k, :len(p)] = p
            missing += box is None
            hit.append((p.argmax() == target and box is not None, box is not None and overlaps(box, cands)[target] >= 0.5))
        probs[s] = P
        hit = np.array(hit, dtype=float)
        table.append({"Split": s, "Samples": len(hit), "Accuracy (%)": round(100 * hit[:, 0].mean(), 2),
                      "Box IoU>=0.5 (%)": round(100 * hit[:, 1].mean(), 2), "No usable box": missing})
    df = pd.DataFrame(table)
    print(df.to_string(index=False))
    if limit:
        print("SMOKE TEST: these numbers are not for the paper; no result files were written.")
        return
    df.to_csv(out / f"VLM_results_{tag}.csv", index=False)
    np.savez_compressed(out / f"VLM_probs_{tag}.npz", **probs)
    print(f"Saved VLM_results_{tag}.csv and VLM_probs_{tag}.npz in {out}")


if __name__ == "__main__":
    main()
