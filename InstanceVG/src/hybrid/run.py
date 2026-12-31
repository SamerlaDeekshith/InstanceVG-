from __future__ import annotations
import argparse, json, os, random, time, csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.decomposition import PCA, IncrementalPCA
import joblib
from .data import GroundingDataset, validate_dataset
from .models import GroundingBiGRU

def iou(a,b):
    a1=a[:,:2]-a[:,2:]/2; a2=a[:,:2]+a[:,2:]/2; b1=b[:,:2]-b[:,2:]/2; b2=b[:,:2]+b[:,2:]/2
    inter=(torch.minimum(a2,b2)-torch.maximum(a1,b1)).clamp(min=0).prod(-1)
    return inter/((a[:,2]*a[:,3])+(b[:,2]*b[:,3])-inter+1e-8)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def loader(args, split, tokenizer, augment=False, limit=None, shuffle=None):
    ds=GroundingDataset(args.records,args.images,split,tokenizer,args.max_length,augment,limit)
    return DataLoader(ds,batch_size=args.batch_size,shuffle=(split=="train" if shuffle is None else shuffle),num_workers=args.workers,pin_memory=torch.cuda.is_available())

def fit_pca(model, train_loader, device, variance, save_path, sample_cap=120000):
    model.eval(); arrays=[]; count=0; started=time.perf_counter()
    with torch.inference_mode():
        for batch in train_loader:
            z=model.backbone(batch["image"].to(device)); tok=z.permute(0,2,3,1).reshape(-1,z.shape[1]).cpu().numpy()
            if len(tok)>2000: tok=tok[np.linspace(0,len(tok)-1,2000,dtype=int)]
            arrays.append(tok); count+=len(tok)
            if count>=sample_cap: break
    x=np.concatenate(arrays,axis=0)[:sample_cap]
    if x.shape[0]<2: raise RuntimeError("PCA needs at least two training feature tokens.")
    # IncrementalPCA accepts an integer component count, so fit full rank and
    # retain the smallest prefix that reaches the requested variance threshold.
    if len(x)>100000:
        d=x.shape[1]; batch=max(2048,d*2); usable=(len(x)//batch)*batch
        if usable<batch: raise RuntimeError("Too few feature tokens for IncrementalPCA.")
        pca=IncrementalPCA(n_components=d,batch_size=batch).fit(x[:usable])
        cumulative=np.cumsum(pca.explained_variance_ratio_)
        k=min(d,int(np.searchsorted(cumulative,variance)+1))
        pca.components_=pca.components_[:k]; pca.explained_variance_=pca.explained_variance_[:k]
        pca.explained_variance_ratio_=pca.explained_variance_ratio_[:k]; pca.singular_values_=pca.singular_values_[:k]
        pca.n_components_=k; pca.n_components=k
        x=x[:usable]
    else:
        pca=PCA(n_components=variance,svd_solver="full",random_state=42).fit(x)
    elapsed=time.perf_counter()-started
    Path(save_path).parent.mkdir(parents=True,exist_ok=True); joblib.dump(pca,save_path)
    return pca,{"original_dim":int(x.shape[1]),"reduced_dim":int(pca.n_components_),"explained_variance":float(pca.explained_variance_ratio_.sum()),"reduction_pct":float(100*(1-pca.n_components_/x.shape[1])),"fit_seconds":elapsed,"fit_sample_tokens":int(len(x)),"fit_memory_mb_estimate":float(x.nbytes/1e6)}

def evaluate(model, data, device, pca):
    model.eval(); vals=[]; losses=[]; pca_seconds=0.; feature_seconds=0.; t0=time.perf_counter()
    with torch.inference_mode():
        for b in data:
            x=b["image"].to(device); ids=b["input_ids"].to(device); mask=b["attention_mask"].to(device); y=b["bbox"].to(device)
            pred=model(x,ids,mask,pca,profile=True)["bbox"]; losses.append(F.smooth_l1_loss(pred,y).item()); vals.extend(iou(pred,y).cpu().tolist())
            pca_seconds+=model.last_pca_seconds
            feature_seconds+=model.last_feature_seconds
    elapsed=time.perf_counter()-t0
    return {"val_loss":float(np.mean(losses)) if losses else None,"mean_iou":float(np.mean(vals)) if vals else None,"grounding_acc_iou50":float(np.mean(np.asarray(vals)>=.5)) if vals else None,"inference_ms_per_sample":1000*elapsed/max(1,len(vals)),"feature_extraction_ms_per_sample":1000*feature_seconds/max(1,len(vals)),"pca_transform_seconds":pca_seconds}

def train_one(args, backbone, use_pca, seed, tokenizer):
    seed_all(seed); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    pca_tag=f"pca{int(args.pca_variance*100)}" if use_pca else "nopca"
    name=f"{backbone}_{pca_tag}_seed{seed}"; out=Path(args.output)/name; out.mkdir(parents=True,exist_ok=True)
    model=GroundingBiGRU(backbone,pca_dim=None,weights=args.weights,text_model=args.text_model).to(device)
    tr=loader(args,"train",tokenizer,True,args.limit); va=loader(args,"val",tokenizer,False,args.val_limit,False)
    pca=None; pca_stats={"original_dim":model.backbone.channels,"reduced_dim":model.backbone.channels,"explained_variance":None,"reduction_pct":0.,"fit_seconds":0.,"transform_seconds":0.}
    if use_pca:
        pca,pca_stats=fit_pca(model,tr,device,args.pca_variance,out/"pca.joblib")
        model.visual_projection= torch.nn.Linear(pca.n_components_,256).to(device)
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode="min",patience=1,factor=.5)
    best=float("inf"); patience=0; history=[]; started=time.perf_counter(); ck=out/"best.pt"; start_epoch=0
    latest=out/"latest.pt"
    if args.resume and latest.exists():
        saved=torch.load(latest,map_location=device,weights_only=False); model.load_state_dict(saved["model_state_dict"])
        if "optimizer_state_dict" in saved: optim.load_state_dict(saved["optimizer_state_dict"])
        if "scheduler_state_dict" in saved: sched.load_state_dict(saved["scheduler_state_dict"])
        start_epoch=int(saved.get("epoch",0)); best=float(saved.get("best_val_loss",best))
        print(f"Resuming {name} at epoch {start_epoch}",flush=True)
    for epoch in range(start_epoch,args.epochs):
        model.train(); total=0; n=0
        for b in tr:
            images=b["image"].to(device); ids=b["input_ids"].to(device); mask=b["attention_mask"].to(device); target=b["bbox"].to(device)
            optim.zero_grad(set_to_none=True); pred=model(images,ids,mask,pca)["bbox"]
            loss=F.smooth_l1_loss(pred,target)+.5*(1-iou(pred,target).mean()); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optim.step(); total+=loss.item(); n+=1
        metrics=evaluate(model,va,device,pca); tr_loss=total/max(1,n); sched.step(metrics["val_loss"])
        history.append({"epoch":epoch+1,"train_loss":tr_loss,**metrics})
        print(f"{name} epoch {epoch+1}/{args.epochs}: train={tr_loss:.4f} val={metrics['val_loss']:.4f} mIoU={metrics['mean_iou']:.4f}",flush=True)
        torch.save({"model_state_dict":model.state_dict(),"optimizer_state_dict":optim.state_dict(),"scheduler_state_dict":sched.state_dict(),"best_val_loss":best,"backbone":backbone,"use_pca":use_pca,"seed":seed,"epoch":epoch+1,"pca_path":"pca.joblib" if use_pca else None,"pca_stats":pca_stats,"args":vars(args)},latest)
        if metrics["val_loss"]<best:
            best=metrics["val_loss"]; patience=0; torch.save({"model_state_dict":model.state_dict(),"backbone":backbone,"use_pca":use_pca,"seed":seed,"epoch":epoch+1,"pca_path":"pca.joblib" if use_pca else None,"pca_stats":pca_stats,"args":vars(args)},ck)
        else: patience+=1
        if patience>=args.early_stop: break
    elapsed=time.perf_counter()-started
    with open(out/"training_history.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
    best_ck=torch.load(ck,map_location=device,weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])
    metrics=evaluate(model,loader(args,"testA",tokenizer,False,args.test_limit,False),device,pca)
    pca_stats["original_dim"]=model.backbone.channels
    pca_stats["reduced_dim"]=pca.n_components_ if pca is not None else model.backbone.channels
    return {"configuration":name,"backbone":backbone,"pca":use_pca,"seed":seed,"train_seconds":elapsed,"peak_gpu_memory_mb":torch.cuda.max_memory_allocated(device)/1e6 if device.type=="cuda" else None,"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"total_parameters":sum(p.numel() for p in model.parameters()),"model_size_mb":ck.stat().st_size/1e6,**pca_stats,**metrics,"checkpoint":str(ck)}

def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description="RefCOCO grounding experiments with YOLO26/EfficientNet-B0 + BiGRU")
    p.add_argument("command",choices=["validate","train","all","smoke","infer"])
    p.add_argument("--records",default=str(root/"data/processed/refcoco_records.json")); p.add_argument("--images",default="/content/InstanceVG_data/train2014"); p.add_argument("--output",default=str(root/"results/hybrid")); p.add_argument("--backbone",choices=["yolo26","efficientnet_b0"],default="efficientnet_b0"); p.add_argument("--pca",action="store_true"); p.add_argument("--pca-variance",type=float,choices=[.90,.95,.99],default=.95); p.add_argument("--weights",default=None); p.add_argument("--text-model",default="google/mobilebert-uncased"); p.add_argument("--epochs",type=int,default=10); p.add_argument("--batch-size",type=int,default=8); p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--seed",type=int,default=42); p.add_argument("--seeds",type=int,nargs="+",default=[42,123,2026]); p.add_argument("--early-stop",type=int,default=3); p.add_argument("--workers",type=int,default=0); p.add_argument("--max-length",type=int,default=40); p.add_argument("--limit",type=int,default=None); p.add_argument("--val-limit",type=int,default=None); p.add_argument("--test-limit",type=int,default=None); p.add_argument("--checkpoint",default=None); p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.command=="validate": print(json.dumps(validate_dataset(a.records,a.images,a.output),indent=2)); return
    if a.command=="smoke": a.epochs=1; a.limit=a.limit or 2; a.val_limit=a.val_limit or 2; a.test_limit=a.test_limit or 2; a.seeds=[a.seed]; configs=[("efficientnet_b0",False),("efficientnet_b0",True),("yolo26",False),("yolo26",True)]
    elif a.command=="all": configs=[("efficientnet_b0",False),("efficientnet_b0",True),("yolo26",False),("yolo26",True)]
    elif a.command=="train": configs=[(a.backbone,a.pca)]
    else: configs=[]
    if a.command=="infer":
        if not a.checkpoint: p.error("infer requires --checkpoint")
        tok=AutoTokenizer.from_pretrained(a.text_model); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); ck=torch.load(a.checkpoint,map_location=device,weights_only=False); pc=joblib.load(Path(a.checkpoint).parent/ck["pca_path"]) if ck["use_pca"] else None; m=GroundingBiGRU(ck["backbone"],pc.n_components_ if pc else None,a.weights,a.text_model).to(device); m.load_state_dict(ck["model_state_dict"])
        ds=GroundingDataset(a.records,a.images,"testA",tok,limit=a.test_limit); m.eval()
        with torch.inference_mode():
            for b in DataLoader(ds,batch_size=1): print(json.dumps({"bbox":m(b["image"].to(device),b["input_ids"].to(device),b["attention_mask"].to(device),pc)["bbox"].cpu().tolist()}))
        return
    tok=AutoTokenizer.from_pretrained(a.text_model); results=[]
    for backbone,pca in configs:
        for seed in a.seeds: results.append(train_one(a,backbone,pca,seed,tok))
    if results:
        Path(a.output).mkdir(parents=True,exist_ok=True)
        with open(Path(a.output)/"performance_results.csv","w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
        (Path(a.output)/"performance_analysis.md").write_text("# RefCOCO Hybrid Results\n\nScores below come from completed runs. Validation uses official `val`; the held-out evaluation uses official `testA`.\n\n"+"\n".join(f"- **{r['configuration']}**: mIoU={r['mean_iou']:.4f}, grounding accuracy IoU≥0.5={r['grounding_acc_iou50']:.4f}" for r in results),encoding="utf-8")
if __name__=="__main__": main()
