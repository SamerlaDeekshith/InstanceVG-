"""Create result tables and paper-ready comparisons from completed runs only."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import joblib

def main():
    p=argparse.ArgumentParser(); p.add_argument("--results",default="results/hybrid/performance_results.csv"); p.add_argument("--output",default="results/hybrid"); a=p.parse_args()
    src=Path(a.results); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(src)
    df.to_excel(out/"performance_results.xlsx",index=False)
    numeric=[c for c in ("mean_iou","grounding_acc_iou50","train_seconds","inference_ms_per_sample","reduction_pct","explained_variance","model_size_mb") if c in df]
    group=df.groupby(["backbone","pca"])[numeric].agg(["mean","std"]).reset_index()
    base=df[df.pca==False].set_index(["backbone","seed"]); reduced=df[df.pca==True].set_index(["backbone","seed"])
    pairs=base.join(reduced,lsuffix="_without_pca",rsuffix="_with_pca",how="inner")
    analysis=[]
    for (backbone,seed),r in pairs.iterrows():
        def pct(old,new): return (100*(old-new)/old) if pd.notna(old) and old else None
        analysis.append({"backbone":backbone,"seed":seed,"mean_iou_without_pca":r.mean_iou_without_pca,"mean_iou_with_pca":r.mean_iou_with_pca,"mean_iou_delta":r.mean_iou_with_pca-r.mean_iou_without_pca,"grounding_accuracy_delta_pp":100*(r.grounding_acc_iou50_with_pca-r.grounding_acc_iou50_without_pca),"dimension_reduction_pct":r.reduction_pct_with_pca,"train_time_reduction_pct":pct(r.train_seconds_without_pca,r.train_seconds_with_pca),"inference_time_reduction_pct":pct(r.inference_ms_per_sample_without_pca,r.inference_ms_per_sample_with_pca),"memory_reduction_pct":pct(r.peak_gpu_memory_mb_without_pca,r.peak_gpu_memory_mb_with_pca) if "peak_gpu_memory_mb_without_pca" in r else None,"retained_variance":r.explained_variance_with_pca})
    if analysis: pd.DataFrame(analysis).to_csv(out/"pca_analysis.csv",index=False)
    else: group.to_csv(out/"pca_analysis.csv",index=False)
    # Keep figures descriptive of the available grounding metrics.
    for metric,title,ylabel in [("mean_iou","Mean IoU across configurations","Mean IoU"),("grounding_acc_iou50","Grounding accuracy by configuration","Accuracy at IoU 0.5"),("train_seconds","Training time by configuration","Seconds"),("inference_ms_per_sample","Inference latency by configuration","Milliseconds/sample"),("feature_extraction_ms_per_sample","Feature extraction latency","Milliseconds/sample")]:
        if metric not in df: continue
        fig,ax=plt.subplots(figsize=(8,5)); labels=df.configuration.astype(str); ax.bar(labels,df[metric]); ax.set_title(title); ax.set_ylabel(ylabel); ax.tick_params(axis="x",rotation=30); fig.tight_layout(); fig.savefig(out/f"{metric}.png",dpi=300); fig.savefig(out/f"{metric}.pdf"); plt.close(fig)
    if {"original_dim","reduced_dim"}.issubset(df.columns):
        fig,ax=plt.subplots(figsize=(8,5)); x=range(len(df)); ax.bar([i-.2 for i in x],df.original_dim,width=.4,label="Original"); ax.bar([i+.2 for i in x],df.reduced_dim,width=.4,label="After PCA"); ax.set_xticks(list(x),df.configuration.astype(str),rotation=30,ha="right"); ax.set_ylabel("Feature channels"); ax.legend(); ax.set_title("Spatial feature dimension before and after PCA"); fig.tight_layout(); fig.savefig(out/"feature_dimensions.png",dpi=300); fig.savefig(out/"feature_dimensions.pdf"); plt.close(fig)
    if "peak_gpu_memory_mb" in df and df.peak_gpu_memory_mb.notna().any():
        fig,ax=plt.subplots(figsize=(8,5)); ax.bar(df.configuration.astype(str),df.peak_gpu_memory_mb); ax.tick_params(axis="x",rotation=30); ax.set_ylabel("Peak allocated GPU memory (MB)"); ax.set_title("Peak GPU memory by configuration"); fig.tight_layout(); fig.savefig(out/"memory_comparison.png",dpi=300); fig.savefig(out/"memory_comparison.pdf"); plt.close(fig)
    histories=list(out.glob("*/training_history.csv"))
    if histories:
        fig,ax=plt.subplots(figsize=(8,5))
        for path in histories:
            h=pd.read_csv(path); ax.plot(h.epoch,h.train_loss,label=f"{path.parent.name} train"); ax.plot(h.epoch,h.val_loss,linestyle="--",label=f"{path.parent.name} val")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Smooth L1 + IoU loss"); ax.legend(fontsize=7); ax.set_title("Training and validation loss"); fig.tight_layout(); fig.savefig(out/"training_validation_loss.png",dpi=300); fig.savefig(out/"training_validation_loss.pdf"); plt.close(fig)
    pca_paths=list(out.glob("*/pca.joblib"))
    if pca_paths:
        fig,ax=plt.subplots(figsize=(8,5))
        for path in pca_paths:
            pc=joblib.load(path); ax.plot(range(1,len(pc.explained_variance_ratio_)+1),pc.explained_variance_ratio_.cumsum(),label=path.parent.name)
        ax.set_xlabel("Retained components"); ax.set_ylabel("Cumulative explained variance"); ax.set_ylim(0,1.02); ax.legend(fontsize=7); ax.set_title("PCA cumulative explained variance"); fig.tight_layout(); fig.savefig(out/"pca_explained_variance.png",dpi=300); fig.savefig(out/"pca_explained_variance.pdf"); plt.close(fig)
    print(f"Wrote Excel, PCA comparison, and applicable plots under {out}")
if __name__=="__main__": main()
