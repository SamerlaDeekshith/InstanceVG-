"""Reproducible annotation, image, linguistic and spatial analysis."""
from __future__ import annotations
import json, math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

def make_report(records_path,instances_path,image_dir,output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    records=json.loads(Path(records_path).read_text(encoding="utf-8"));inst=json.loads(Path(instances_path).read_text(encoding="utf-8"))
    images={int(x["id"]):x for x in inst["images"]}; catnames={int(x["id"]):x["name"] for x in inst.get("categories",[])}
    unique=[];seen=set();duplicates=0;invalid=[];split_images={};
    for i,r in enumerate(records):
        key=(r.get("image_id"),r.get("annotation_id"),r.get("expression"))
        if key in seen:duplicates+=1;continue
        seen.add(key);unique.append(r);split_images.setdefault(r.get("image_id"),set()).add(r.get("split"))
        b=r.get("bbox",[])
        if len(b)!=4 or any(not math.isfinite(float(v)) for v in b) or float(b[2])<=0 or float(b[3])<=0:invalid.append(i)
    refs=Counter(r.get("split") for r in records);clean=Counter(r.get("split") for r in unique)
    files={};corrupt=[];missing=[]
    for r in unique:
        name=r.get("image_file","")
        if name in files:continue
        path=Path(image_dir)/name
        if not path.is_file():missing.append(name);files[name]=False;continue
        try:
            with Image.open(path) as im:im.verify()
            files[name]=True
        except Exception:files[name]=False;corrupt.append(name)
    df=pd.DataFrame([{
        "split":r["split"],"image_id":r["image_id"],"annotation_id":r["annotation_id"],"category_id":r.get("category_id",-1),
        "expression_chars":len(r["expression"]),"expression_words":len(r["expression"].split()),"numeric_tokens":sum(t.isdigit() for t in r["expression"].split()),
        "cx_norm":(r["bbox"][0]+r["bbox"][2]/2)/images[int(r["image_id"])]["width"],"cy_norm":(r["bbox"][1]+r["bbox"][3]/2)/images[int(r["image_id"])]["height"],
        "width_norm":r["bbox"][2]/images[int(r["image_id"])]["width"],"height_norm":r["bbox"][3]/images[int(r["image_id"])]["height"],
    } for r in unique if r.get("image_id") is not None and int(r["image_id"]) in images and len(r.get("bbox",[]))==4])
    df["box_area_norm"]=df.width_norm*df.height_norm;df["aspect_ratio"]=df.width_norm/df.height_norm.clip(lower=1e-8)
    crossing=sum(len(s)>1 for s in split_images.values());catcounts=df.category_id.value_counts().sort_index();catcounts.rename_axis("category_id").reset_index(name="records").to_csv(out/"class_distribution.csv",index=False)
    stats={"raw_expressions":len(records),"deduplicated_expressions":len(unique),"exact_duplicate_rows":duplicates,"distinct_image_ids":df.image_id.nunique(),"object_categories_in_instance_file":len(inst.get("categories",[])),"observed_object_categories":int(df.category_id.nunique()),"official_split_raw":dict(refs),"official_split_deduplicated":dict(clean),"missing_unique_image_files":len(set(missing)),"corrupt_unique_image_files":len(set(corrupt)),"invalid_bbox_records":len(invalid),"image_ids_crossing_splits":crossing,"category_counts":{str(k):int(v) for k,v in catcounts.items()},"paper_claims":{"expressions":142210,"images":19994,"categories":78}}
    (out/"preprocessing_stats.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    sns.set_theme(style="whitegrid")
    fig,ax=plt.subplots(figsize=(8,4));sns.countplot(data=df,x="split",order=["train","val","testA","testB"],ax=ax);ax.set_title("RefCOCO expressions after exact de-duplication");fig.tight_layout();fig.savefig(out/"split_distribution.png",dpi=300);fig.savefig(out/"split_distribution.pdf");plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4));sns.barplot(x=catcounts.index.astype(str),y=catcounts.values,color="#2673b8",ax=ax);ax.tick_params(axis="x",rotation=90);ax.set(xlabel="COCO category ID",ylabel="Expressions",title="Object category distribution");fig.tight_layout();fig.savefig(out/"class_distribution.png",dpi=300);fig.savefig(out/"class_distribution.pdf");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6));sns.histplot(data=df,x="cx_norm",y="cy_norm",bins=30,cbar=True,ax=ax);ax.invert_yaxis();ax.set_title("Normalized target-center spatial distribution");fig.tight_layout();fig.savefig(out/"spatial_distribution.png",dpi=300);fig.savefig(out/"spatial_distribution.pdf");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4));sns.histplot(df.expression_words,bins=30,ax=axs[0]);axs[0].set_title("Expression length (words)");sns.histplot(df.expression_chars,bins=30,ax=axs[1]);axs[1].set_title("Expression length (characters)");fig.tight_layout();fig.savefig(out/"linguistic_distribution.png",dpi=300);fig.savefig(out/"linguistic_distribution.pdf");plt.close(fig)
    cols=["cx_norm","cy_norm","width_norm","height_norm","box_area_norm","aspect_ratio","expression_chars","expression_words","numeric_tokens"]
    fig,ax=plt.subplots(figsize=(10,8));sns.heatmap(df[cols].corr(numeric_only=True),cmap="coolwarm",center=0,ax=ax);ax.set_title("Spatial and linguistic feature correlation");fig.tight_layout();fig.savefig(out/"feature_correlation.png",dpi=300);fig.savefig(out/"feature_correlation.pdf");plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));sns.boxplot(data=df[["cx_norm","cy_norm","width_norm","height_norm","box_area_norm"]],ax=ax);ax.set_title("Normalized spatial feature box plots");fig.tight_layout();fig.savefig(out/"spatial_boxplots.png",dpi=300);fig.savefig(out/"spatial_boxplots.pdf");plt.close(fig)
    report=("# Preprocessing and dataset validation\n\n"+"\n".join(f"- **{k}**: `{v}`" for k,v in stats.items() if k not in ("category_counts","paper_claims"))+"\n\n## Reference count check\n\nThe paper's stated counts are reported separately in `preprocessing_stats.json`; observed counts above are calculated from the supplied records and COCO annotations. Candidate preprocessing removes only exact duplicate `(image_id, annotation_id, expression)` rows in memory. Original data are not changed.\n")
    (out/"preprocessing_report.md").write_text(report,encoding="utf-8")
    return stats
