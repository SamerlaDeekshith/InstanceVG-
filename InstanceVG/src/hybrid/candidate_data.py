"""Candidate pools built from official COCO instance annotations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer


class CandidateGroundingDataset(Dataset):
    def __init__(self, records_path, instances_path, image_dir, split, tokenizer=None,
                 max_length=40, augment=False, limit=None, feature_cache=None):
        self.image_dir = Path(image_dir)
        self.split = split
        self.max_length = max_length
        self.feature_cache = Path(feature_cache) if feature_cache else None
        self.feature_index = {}
        self._feature_maps = None
        if self.feature_cache:
            self.feature_index = json.loads((self.feature_cache/"image_index.json").read_text(encoding="utf-8"))
            self._feature_path = self.feature_cache/"features.npy"
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained("distilbert-base-uncased")
        records = json.loads(Path(records_path).read_text(encoding="utf-8"))
        instances = json.loads(Path(instances_path).read_text(encoding="utf-8"))
        img_sizes = {int(i["id"]):(int(i["width"]),int(i["height"])) for i in instances["images"]}
        anns = {}
        for ann in instances["annotations"]:
            b = ann.get("bbox", [])
            if len(b)==4 and float(b[2])>0 and float(b[3])>0:
                anns.setdefault(int(ann["image_id"]), []).append(ann)
        unique=[]; seen=set()
        for r in records:
            if r.get("split") != split: continue
            key=(r["image_id"],r["annotation_id"],r["expression"])
            if key not in seen:
                unique.append(r); seen.add(key)
        if limit: unique=unique[:limit]
        self.rows=[]
        for r in unique:
            image_id=int(r["image_id"]); candidates=anns.get(image_id,[])
            ids=[int(a["id"]) for a in candidates]
            if int(r["annotation_id"]) not in ids:
                candidates=candidates+[{"id":r["annotation_id"],"bbox":r["bbox"],"category_id":r.get("category_id",-1)}]
                ids.append(int(r["annotation_id"]))
            target=ids.index(int(r["annotation_id"]))
            w,h=img_sizes.get(image_id,(0,0))
            if w<=0 or h<=0: continue
            boxes=[]; cats=[]
            for a in candidates:
                x,y,bw,bh=map(float,a["bbox"])
                boxes.append([(x+bw/2)/w,(y+bh/2)/h,bw/w,bh/h])
                cats.append(int(a.get("category_id",-1)))
            cache_row=self.feature_index.get(str(image_id)) if self.feature_cache else None
            if self.feature_cache and cache_row is None: continue
            self.rows.append({"record":r,"boxes":boxes,"categories":cats,"target":target,"cache_row":cache_row})
        ops=[transforms.Resize((224,224))]
        # Fresh per-epoch color jitter is incompatible with a fixed frozen-map
        # cache. Cached runs use the same deterministic view for all models.
        if augment and not self.feature_cache:
            ops += [transforms.ColorJitter(brightness=.12,contrast=.12,saturation=.1,hue=.02)]
        ops += [transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.transform=transforms.Compose(ops)

    def __len__(self): return len(self.rows)

    def __getitem__(self,i):
        row=self.rows[i]; r=row["record"]
        if self.feature_cache:
            if self._feature_maps is None: self._feature_maps=np.load(self._feature_path,mmap_mode="r")
            visual=torch.from_numpy(np.array(self._feature_maps[row["cache_row"]],copy=True)).float()
            image=None
        else:
            with Image.open(self.image_dir/r["image_file"]) as im: image=self.transform(im.convert("RGB"))
            visual=None
        enc=self.tokenizer(r["expression"],max_length=self.max_length,padding="max_length",truncation=True,return_tensors="pt")
        return {"image":image,"visual_features":visual,"input_ids":enc["input_ids"][0],"attention_mask":enc["attention_mask"][0],"candidates":torch.tensor(row["boxes"],dtype=torch.float32),"categories":torch.tensor(row["categories"],dtype=torch.long),"target_index":torch.tensor(row["target"],dtype=torch.long),"target_box":torch.tensor(row["boxes"][row["target"]],dtype=torch.float32),"image_id":int(r["image_id"]),"expression":r["expression"]}


def collate_candidates(rows):
    b=len(rows); k=max(len(r["candidates"]) for r in rows); box=rows[0]["candidates"].shape[1]
    candidates=torch.zeros((b,k,box),dtype=torch.float32); mask=torch.zeros((b,k),dtype=torch.bool); cats=torch.full((b,k),-1,dtype=torch.long)
    for i,r in enumerate(rows):
        n=len(r["candidates"]); candidates[i,:n]=r["candidates"]; mask[i,:n]=True; cats[i,:n]=r["categories"]
    result={"input_ids":torch.stack([r["input_ids"] for r in rows]),"attention_mask":torch.stack([r["attention_mask"] for r in rows]),"candidates":candidates,"candidate_mask":mask,"categories":cats,"target_index":torch.stack([r["target_index"] for r in rows]),"target_box":torch.stack([r["target_box"] for r in rows]),"image_id":[r["image_id"] for r in rows],"expression":[r["expression"] for r in rows]}
    if rows[0]["image"] is not None: result["image"]=torch.stack([r["image"] for r in rows])
    if rows[0]["visual_features"] is not None: result["visual_features"]=torch.stack([r["visual_features"] for r in rows])
    return result
