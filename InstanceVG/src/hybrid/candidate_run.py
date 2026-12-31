"""Train/evaluate the ten candidate-based model/PCA configurations."""
from __future__ import annotations
import argparse,csv,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.decomposition import PCA,IncrementalPCA
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report,confusion_matrix
import joblib
from .candidate_data import CandidateGroundingDataset,collate_candidates
from .candidate_models import CandidateGrounder
from .feature_cache import prepare_feature_cache

ARCH={"resnet18_bigru":("resnet18","bigru"),"efficientnet_b0_distilbert":("efficientnet_b0","distilbert"),"mobilenetv4_bigru":("mobilenet_v4","bigru"),"yolo26_bigru":("yolo26","bigru"),"efficientnet_b0_bigru":("efficientnet_b0","bigru")}

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def make_loader(a,split,tok,augment=False,limit=None,shuffle=None,feature_cache=None):
    ds=CandidateGroundingDataset(a.records,a.instances,a.images,split,tok,a.max_length,augment,limit,feature_cache)
    generator=torch.Generator().manual_seed(torch.initial_seed())
    return DataLoader(ds,batch_size=a.batch_size,shuffle=(split=="train" if shuffle is None else shuffle),num_workers=a.workers,pin_memory=torch.cuda.is_available(),collate_fn=collate_candidates,generator=generator)

def fit_pca(model,data,device,variance,path,cap=120000):
    model.eval(); batches=[]; count=0;feature_seconds=0.
    with torch.inference_mode():
        for b in data:
            if "visual_features" in b:
                f=b["visual_features"].to(device,dtype=torch.float32,non_blocking=device.type=="cuda")
            else:
                if device.type=="cuda":torch.cuda.synchronize(device)
                ft=time.perf_counter();f=model.backbone(b["image"].to(device))
                if device.type=="cuda":torch.cuda.synchronize(device)
                feature_seconds+=time.perf_counter()-ft
            x=f.permute(0,2,3,1).reshape(-1,f.shape[1]).cpu().numpy()
            if len(x)>2000:x=x[np.linspace(0,len(x)-1,2000,dtype=int)]
            batches.append(x);count+=len(x)
            if count>=cap:break
    x=np.concatenate(batches,axis=0)[:cap]
    fit_start=time.perf_counter()
    if len(x)>100000:
        d=x.shape[1];bs=max(2048,2*d); usable=len(x)//bs*bs
        p=IncrementalPCA(n_components=d,batch_size=bs).fit(x[:usable]); cum=np.cumsum(p.explained_variance_ratio_);k=min(d,int(np.searchsorted(cum,variance)+1))
        p.components_=p.components_[:k];p.explained_variance_=p.explained_variance_[:k];p.explained_variance_ratio_=p.explained_variance_ratio_[:k];p.singular_values_=p.singular_values_[:k];p.n_components_=k;p.n_components=k;x=x[:usable]
    else:p=PCA(n_components=variance,svd_solver="full",random_state=42).fit(x)
    elapsed=time.perf_counter()-fit_start;Path(path).parent.mkdir(parents=True,exist_ok=True);joblib.dump(p,path)
    return p,{"original_feature_dim":int(x.shape[1]),"reduced_feature_dim":int(p.n_components_),"retained_variance":float(p.explained_variance_ratio_.sum()),"dimension_reduction_pct":float(100*(1-p.n_components_/x.shape[1])),"pca_fit_seconds":elapsed,"pca_feature_extraction_seconds":feature_seconds,"pca_fit_memory_estimate_mb":float(x.nbytes/1e6),"pca_storage_mb":Path(path).stat().st_size/1e6}

def evaluate(model,data,device,pca,report_path=None):
    model.eval(); selected=[]; targets=[];ious=[]; losses=[]; feature_t=0.;pca_t=0.;start=time.perf_counter()
    with torch.inference_mode():
        for b in data:
            if "visual_features" in b:
                args=[b[k].to(device) for k in ("input_ids","attention_mask","candidates","candidate_mask")]
                o=model(None,*args[:2],*args[2:],pca_transform=pca,profile=True,cached_features=b["visual_features"])
            else:
                args=[b[k].to(device) for k in ("image","input_ids","attention_mask","candidates","candidate_mask")]
                o=model(*args,pca_transform=pca,profile=True)
            ti=b["target_index"].to(device); boxes=b["target_box"].to(device)
            losses.append(nn.functional.cross_entropy(o["logits"],ti).item()); selected.extend(o["selected_index"].cpu().tolist());targets.extend(ti.cpu().tolist());ious.extend(box_iou(o["bbox"],boxes).cpu().tolist());feature_t+=model.last_feature_seconds;pca_t+=model.last_pca_seconds
            if report_path:
                chosen=b["categories"].to(device).gather(1,o["selected_index"][:,None]).squeeze(1).cpu().tolist(); targetcats=b["categories"].to(device).gather(1,ti[:,None]).squeeze(1).cpu().tolist()
                if "pcat" not in locals():pcat=[];tcat=[]
                pcat.extend(chosen);tcat.extend(targetcats)
    elapsed=time.perf_counter()-start
    acc=accuracy_score(targets,selected) if targets else 0.
    prec,rec,f1,_=precision_recall_fscore_support(targets,selected,average="micro",zero_division=0)
    loc50=float(np.mean(np.array(ious)>=.5)) if ious else 0.;loc75=float(np.mean(np.array(ious)>=.75)) if ious else 0.
    result={"candidate_accuracy":acc,"candidate_micro_precision":prec,"candidate_micro_recall":rec,"candidate_micro_f1":f1,"mean_iou":float(np.mean(ious)) if ious else 0.,"grounding_accuracy_iou50":loc50,"grounding_accuracy_iou75":loc75,"bbox_overlap_precision_iou50":loc50,"bbox_overlap_recall_iou50":loc50,"bbox_overlap_f1_iou50":loc50,"validation_loss":float(np.mean(losses)) if losses else None,"inference_ms_per_sample":elapsed*1000/max(1,len(targets)),"throughput_samples_sec":len(targets)/max(elapsed,1e-9),"feature_extraction_ms_per_sample":feature_t*1000/max(1,len(targets)),"pca_transform_ms_per_sample":pca_t*1000/max(1,len(targets))}
    if report_path and targets:
        Path(report_path).parent.mkdir(parents=True,exist_ok=True)
        Path(str(report_path)+".json").write_text(classification_report(tcat,pcat,output_dict=False,zero_division=0),encoding="utf-8")
        cm=confusion_matrix(tcat,pcat);np.savetxt(str(report_path)+"_confusion.csv",cm,fmt="%d",delimiter=",")
        result["category_macro_f1"]=precision_recall_fscore_support(tcat,pcat,average="macro",zero_division=0)[2]
        result["category_weighted_f1"]=precision_recall_fscore_support(tcat,pcat,average="weighted",zero_division=0)[2]
    return result

def box_iou(a,b):
    a1=a[:,:2]-a[:,2:]/2;a2=a[:,:2]+a[:,2:]/2;b1=b[:,:2]-b[:,2:]/2;b2=b[:,:2]+b[:,2:]/2
    inter=(torch.minimum(a2,b2)-torch.maximum(a1,b1)).clamp(min=0).prod(-1);area1=(a2-a1).clamp(min=0).prod(-1);area2=(b2-b1).clamp(min=0).prod(-1);return inter/(area1+area2-inter+1e-8)

def train_one(a,name,pca_on,seed,tok):
    seed_all(seed);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    visual,text=ARCH[name];tag=f"pca{int(a.variance*100)}" if pca_on else "nopca";run=f"{name}_{tag}_seed{seed}";out=Path(a.output)/run;out.mkdir(parents=True,exist_ok=True)
    result_path=out/"result_rows.json"
    if result_path.exists():
        print(f"{run}: completed result found; reusing saved metrics",flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))
    cache_path=None;cache_seconds=0.;cache_reused=False
    if a.command!="smoke" and not a.no_feature_cache:
        cache_path,cache_seconds,cache_reused=prepare_feature_cache(a.records,a.images,a.feature_cache_dir,visual,a.weights,a.cache_batch_size,a.workers,device)
    model=CandidateGrounder(visual,text,weights=a.weights,text_model=a.distilbert).to(device)
    if cache_path is not None:
        cache_channels=int(np.load(Path(cache_path)/"features.npy",mmap_mode="r",max_header_size=10000).shape[1])
        model.backbone.channels=cache_channels
        if isinstance(model.visual_projection,nn.LazyLinear):
            model.visual_projection=nn.Linear(cache_channels,256).to(device)
    tr=make_loader(a,"train",tok,cache_path is None,a.train_limit,feature_cache=cache_path);va=make_loader(a,"val",tok,False,a.val_limit,False,cache_path);pca=None;ps={"original_feature_dim":model.backbone.channels,"reduced_feature_dim":model.backbone.channels,"retained_variance":None,"dimension_reduction_pct":0.,"pca_fit_seconds":0.,"pca_transform_ms_per_sample":0.,"pca_storage_mb":0.}
    if pca_on:
        pca,ps=fit_pca(model,tr,device,a.variance,out/"pca.joblib");model.visual_projection=nn.Linear(pca.n_components_,256).to(device)
        tr=make_loader(a,"train",tok,cache_path is None,a.train_limit,feature_cache=cache_path)
    # Reset stochastic training streams after PCA extraction so paired runs share
    # their sample order, augmentation randomness, and dropout seed.
    seed_all(seed)
    opt=torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],lr=a.lr);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",patience=1,factor=.5);best=float("inf");wait=0;start=0;history=[];latest=out/"latest.pt";bestpath=out/"best.pt";history_path=out/"training_history.csv";clock=time.perf_counter()
    # Recover interrupted runs automatically whenever an epoch checkpoint exists.
    # A finished run is identified by result_rows.json above and is never retrained.
    if (a.resume or latest.exists()) and latest.exists():
        ck=torch.load(latest,map_location=device,weights_only=False);model.load_state_dict(ck["model_state_dict"]);opt.load_state_dict(ck["optimizer_state_dict"]);sched.load_state_dict(ck["scheduler_state_dict"]);start=ck["epoch"];best=ck["best_val_loss"]
        if history_path.exists():
            with history_path.open(encoding="utf-8",newline="") as f: history=list(csv.DictReader(f))
    for epoch in range(start,a.epochs):
        model.train();model.backbone.eval();total=0.;steps=0
        for b in tr:
            x=[b[k].to(device) for k in ("image","input_ids","attention_mask","candidates","candidate_mask")];target=b["target_index"].to(device);opt.zero_grad(set_to_none=True);outp=model(*x,pca_transform=pca);loss=nn.functional.cross_entropy(outp["logits"],target);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=loss.item();steps+=1
        val=evaluate(model,va,device,pca);sched.step(val["validation_loss"]);hist={"epoch":epoch+1,"train_loss":total/max(1,steps),**val};history.append(hist);print(f"{run} epoch={epoch+1}/{a.epochs} loss={hist['train_loss']:.4f} val_acc={val['candidate_accuracy']:.4f} mIoU={val['mean_iou']:.4f}",flush=True)
        state={"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict(),"scheduler_state_dict":sched.state_dict(),"epoch":epoch+1,"best_val_loss":best,"architecture":name,"visual":visual,"text_kind":text,"use_pca":pca_on,"pca_path":"pca.joblib" if pca_on else None,"args":vars(a)};torch.save(state,latest)
        if val["validation_loss"]<best:best=val["validation_loss"];wait=0;state["best_val_loss"]=best;torch.save(state,bestpath)
        else:wait+=1
        with history_path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=history[0].keys());w.writeheader();w.writerows(history)
        if wait>=a.patience:break
    runtime=time.perf_counter()-clock;ck=torch.load(bestpath,map_location=device,weights_only=False);model.load_state_dict(ck["model_state_dict"])
    outputs=[]
    for split,lim in (("testA",a.test_limit),("testB",a.test_limit)):
        m=evaluate(model,make_loader(a,split,tok,False,lim,False,cache_path),device,pca,out/f"{split}_category_report")
        outputs.append({"split":split,**m})
    # Combined result is the pooled predictions from the same independent testA/testB evaluations.
    for split in ("testA","testB"):
        for row in outputs:
            if row["split"]==split: row["training_seconds"]=runtime;break
    combined={"split":"testA+testB"}
    nA=len(CandidateGroundingDataset(a.records,a.instances,a.images,"testA",tok,a.max_length,False,a.test_limit));nB=len(CandidateGroundingDataset(a.records,a.instances,a.images,"testB",tok,a.max_length,False,a.test_limit));n=max(1,nA+nB)
    for metric in ("candidate_accuracy","candidate_micro_precision","candidate_micro_recall","candidate_micro_f1","mean_iou","grounding_accuracy_iou50","grounding_accuracy_iou75","bbox_overlap_precision_iou50","bbox_overlap_recall_iou50","bbox_overlap_f1_iou50","validation_loss"):
        combined[metric]=(outputs[0].get(metric,0)*nA+outputs[1].get(metric,0)*nB)/n
    combined["inference_ms_per_sample"]=(outputs[0]["inference_ms_per_sample"]*nA+outputs[1]["inference_ms_per_sample"]*nB)/n
    combined["throughput_samples_sec"]=1000/max(1e-9,combined["inference_ms_per_sample"]);combined["training_seconds"]=runtime;outputs.append(combined)
    params=sum(q.numel() for q in model.parameters());trainable=sum(q.numel() for q in model.parameters() if q.requires_grad)
    for r in outputs:r.update({"configuration":run,"algorithm":name,"pca":pca_on,"seed":seed,"training_seconds":runtime,"total_parameters":params,"trainable_parameters":trainable,"checkpoint_size_mb":bestpath.stat().st_size/1e6,"peak_gpu_memory_mb":torch.cuda.max_memory_allocated(device)/1e6 if device.type=="cuda" else None,"feature_cache_build_seconds":cache_seconds,"feature_cache_reused":cache_reused,**ps,"checkpoint":str(bestpath)})
    result_path.write_text(json.dumps(outputs,indent=2),encoding="utf-8")
    return outputs

def main():
    root=Path(__file__).resolve().parents[2];p=argparse.ArgumentParser();p.add_argument("command",choices=["preprocess","train","all","smoke","compare","infer"]);p.add_argument("--records",default=str(root/"data/processed/refcoco_records.json"));p.add_argument("--instances",default=str(root/"data/annotations/instances.json"));p.add_argument("--images",default="/content/InstanceVG_data/train2014");p.add_argument("--output",default=str(root/"results/candidate"));p.add_argument("--feature-cache-dir",default=str(root/"results/feature_cache"));p.add_argument("--cache-batch-size",type=int,default=16);p.add_argument("--no-feature-cache",action="store_true");p.add_argument("--algorithm",choices=list(ARCH),default="resnet18_bigru");p.add_argument("--pca",action="store_true");p.add_argument("--variance",type=float,choices=[.90,.95,.99],default=.95);p.add_argument("--epochs",type=int,default=10);p.add_argument("--batch-size",type=int,default=8);p.add_argument("--lr",type=float,default=1e-4);p.add_argument("--patience",type=int,default=3);p.add_argument("--seed",type=int,default=42);p.add_argument("--seeds",type=int,nargs="+",default=[42]);p.add_argument("--workers",type=int,default=0);p.add_argument("--max-length",type=int,default=40);p.add_argument("--train-limit",type=int);p.add_argument("--val-limit",type=int);p.add_argument("--test-limit",type=int);p.add_argument("--weights");p.add_argument("--distilbert",default="distilbert-base-uncased");p.add_argument("--resume",action="store_true");p.add_argument("--checkpoint");p.add_argument("--split",choices=["train","val","testA","testB"],default="testA");a=p.parse_args()
    if a.command=="preprocess":
        from .preprocess_report import make_report
        print(json.dumps(make_report(a.records,a.instances,a.images,a.output),indent=2));return
    if a.command=="compare":
        from .candidate_compare import generate
        generate(a.output);return
    if a.command=="infer":
        if not a.checkpoint:p.error("infer requires --checkpoint")
        tok=AutoTokenizer.from_pretrained(a.distilbert);device=torch.device("cuda" if torch.cuda.is_available() else "cpu");ck=torch.load(a.checkpoint,map_location=device,weights_only=False);pc=joblib.load(Path(a.checkpoint).parent/ck["pca_path"]) if ck["use_pca"] else None
        model=CandidateGrounder(ck["visual"],ck["text_kind"],weights=a.weights,text_model=a.distilbert).to(device)
        if pc is not None:model.visual_projection=nn.Linear(pc.n_components_,256).to(device)
        model.load_state_dict(ck["model_state_dict"]);model.eval();dl=make_loader(a,a.split,tok,False,a.test_limit,False)
        with torch.inference_mode():
            for batch in dl:
                args=[batch[k].to(device) for k in ("image","input_ids","attention_mask","candidates","candidate_mask")];pred=model(*args,pca_transform=pc)
                for i,idx in enumerate(pred["selected_index"].cpu().tolist()):print(json.dumps({"image_id":batch["image_id"][i],"expression":batch["expression"][i],"candidate_index":idx,"bbox":pred["bbox"][i].cpu().tolist()}))
        return
    tok=AutoTokenizer.from_pretrained(a.distilbert);configs=list(ARCH) if a.command in ("all","smoke") else [a.algorithm]
    if a.command=="smoke":a.epochs=1;a.train_limit=a.train_limit or 2;a.val_limit=a.val_limit or 2;a.test_limit=a.test_limit or 2;a.seeds=[a.seed]
    rows=[]; total_runs=len(configs)*(2 if a.command in ("all","smoke") else 1)*len(a.seeds); completed=0; total_clock=time.perf_counter()
    for alg in configs:
        for pca in (False,True) if a.command in ("all","smoke") else (a.pca,):
            for seed in a.seeds:
                run_clock=time.perf_counter();rows.extend(train_one(a,alg,pca,seed,tok));completed+=1
                elapsed=time.perf_counter()-total_clock;remaining=elapsed/max(1,completed)*(total_runs-completed)
                print(f"Progress {completed}/{total_runs}; last configuration {time.perf_counter()-run_clock:.1f}s; elapsed {elapsed/60:.1f} min; estimated remaining {remaining/60:.1f} min",flush=True)
    Path(a.output).mkdir(parents=True,exist_ok=True)
    if rows:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with open(Path(a.output)/"performance_results.csv","w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
        hist=Path(a.output)/"training_history.csv"
        histories=[]
        for path in Path(a.output).glob("*/training_history.csv"):
            for r in csv.DictReader(open(path,encoding="utf-8")):histories.append({"configuration":path.parent.name,**r})
        if histories:
            with open(hist,"w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=histories[0].keys());w.writeheader();w.writerows(histories)
if __name__=="__main__":main()
