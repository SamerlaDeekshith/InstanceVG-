from __future__ import annotations
import json, os
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer

ImageFile.LOAD_TRUNCATED_IMAGES = False

class GroundingDataset(Dataset):
    def __init__(self, records_path, image_dir, split, tokenizer=None, max_length=40, augment=False, limit=None):
        with open(records_path, encoding="utf-8") as f: rows=json.load(f)
        # Drop exact duplicate image/target/expression rows in memory only.
        self.records=[]; keys=set()
        for r in rows:
            if r.get("split")!=split: continue
            key=(r.get("image_id"),r.get("annotation_id"),r.get("expression"))
            if key not in keys: self.records.append(r); keys.add(key)
        if limit: self.records=self.records[:limit]
        self.image_dir=Path(image_dir)
        self.tokenizer=tokenizer or AutoTokenizer.from_pretrained("google/mobilebert-uncased")
        self.max_length=max_length
        ops=[transforms.Resize((224,224))]
        if augment: ops += [transforms.ColorJitter(brightness=.12,contrast=.12,saturation=.10,hue=.02)]
        ops += [transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.transform=transforms.Compose(ops)
    def __len__(self): return len(self.records)
    def __getitem__(self, i):
        r=self.records[i]
        path=self.image_dir/r["image_file"]
        with Image.open(path) as im:
            im=im.convert("RGB"); w,h=im.size
            image=self.transform(im)
        x,y,bw,bh=map(float,r["bbox"])
        box=torch.tensor([(x+bw/2)/w,(y+bh/2)/h,bw/w,bh/h],dtype=torch.float32).clamp(0,1)
        enc=self.tokenizer(r["expression"],max_length=self.max_length,padding="max_length",truncation=True,return_tensors="pt")
        return {"image":image,"input_ids":enc["input_ids"][0],"attention_mask":enc["attention_mask"][0],"bbox":box,"image_id":int(r["image_id"])}

def validate_dataset(records_path, image_dir, output_dir):
    with open(records_path,encoding="utf-8") as f: rows=json.load(f)
    required=("image_id","image_file","annotation_id","expression","bbox","split")
    issues=[]; corrupt=[]; missing=[]; missing_set=set(); verified={}; seen=set(); dup=0; groups=defaultdict(set); counts=Counter(); unique_counts=Counter(); cats=Counter()
    for i,r in enumerate(rows):
        if any(k not in r for k in required): issues.append(f"record {i}: missing required field"); continue
        key=(r["image_id"],r["annotation_id"],r["expression"])
        counts[r["split"]]+=1; cats[str(r.get("category_id","unknown"))]+=1
        if key in seen: dup+=1
        else: seen.add(key); unique_counts[r["split"]]+=1
        groups[r["image_id"]].add(r["split"])
        box=r["bbox"]
        if len(box)!=4 or any(float(v)<0 for v in box) or float(box[2])<=0 or float(box[3])<=0: issues.append(f"record {i}: invalid bbox")
        p=Path(image_dir)/r["image_file"]
        if not p.is_file():
            if str(p) not in missing_set: missing.append(str(p)); missing_set.add(str(p))
        elif str(p) not in verified:
            try:
                with Image.open(p) as im: im.verify()
                verified[str(p)]=True
            except Exception: verified[str(p)]=False; corrupt.append(str(p))
    leaked=[str(k) for k,v in groups.items() if len(v)>1]
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    report={"records":len(rows),"split_records":dict(counts),"unique_records":len(seen),"unique_split_records":dict(unique_counts),"duplicate_records":dup,"missing_images":len(missing),"corrupt_images":len(corrupt),"invalid_records":issues[:100],"images_crossing_splits":len(leaked),"cross_split_image_ids":leaked[:100],"category_counts":dict(cats)}
    (out/"dataset_validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar(counts.keys(),counts.values()); ax.set_ylabel("Referring expressions"); ax.set_title("Official RefCOCO split distribution"); fig.tight_layout()
        fig.savefig(out/"split_distribution.png",dpi=300); fig.savefig(out/"split_distribution.pdf"); plt.close(fig)
        top=Counter(cats).most_common(20); fig,ax=plt.subplots(figsize=(10,5)); ax.bar([k for k,_ in top],[v for _,v in top]); ax.set_ylabel("Referring expressions"); ax.set_xlabel("COCO category ID (top 20)"); ax.set_title("RefCOCO category distribution"); fig.tight_layout()
        fig.savefig(out/"class_distribution.png",dpi=300); fig.savefig(out/"class_distribution.pdf"); plt.close(fig)
        available=[r for r in rows if (Path(image_dir)/r["image_file"]).is_file()][:6]
        if available:
            fig,axs=plt.subplots(2,3,figsize=(12,8));
            from matplotlib.patches import Rectangle
            for ax,r in zip(axs.flat,available):
                with Image.open(Path(image_dir)/r["image_file"]) as im:
                    im=im.convert("RGB"); ax.imshow(im); x,y,w,h=r["bbox"]; ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor="red",linewidth=2)); ax.set_title(r["expression"][:40]); ax.axis("off")
            for ax in axs.flat[len(available):]: ax.axis("off")
            fig.tight_layout(); fig.savefig(out/"sample_visualizations.png",dpi=300); fig.savefig(out/"sample_visualizations.pdf"); plt.close(fig)
    except ImportError: pass
    return report
