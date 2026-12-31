"""Produce the requested ten-run tables, historical comparison and figures."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import joblib

HIST=[{"algorithm":"resnet18_bigru","paper_accuracy_pct":80.34},{"algorithm":"efficientnet_b0_distilbert","paper_accuracy_pct":79.33},{"algorithm":"mobilenetv4_bigru","paper_accuracy_pct":78.66}]
def _plot(df,metric,title,ylabel,path,paired=False):
    fig,ax=plt.subplots(figsize=(10,5));
    if paired:
        for alg,g in df.groupby("algorithm"):
            g=g.sort_values("pca");ax.plot(g.pca.astype(str),g[metric],marker="o",label=alg)
        ax.set_xlabel("PCA configuration")
    else:
        ax.bar(df.algorithm.astype(str),df[metric]);ax.tick_params(axis="x",rotation=28)
    ax.set_title(title);ax.set_ylabel(ylabel);ax.legend(fontsize=8) if paired else None;fig.tight_layout();fig.savefig(path.with_suffix(".png"),dpi=300);fig.savefig(path.with_suffix(".pdf"));plt.close(fig)

def generate(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);source=out/"performance_results.csv"
    hist=pd.DataFrame(HIST);hist.to_csv(out/"historical_paper_results.csv",index=False)
    hist.to_csv(out/"table1_historical_paper.csv",index=False)
    if not source.exists():
        hist_out=hist.rename(columns={"paper_accuracy_pct":"historical_accuracy_pct"}).copy();hist_out["reproduced_accuracy"]="pending";hist_out["reproduction_status"]="pending";hist_out.to_csv(out/"existing_algorithms_comparison.csv",index=False)
        all_names=["resnet18_bigru","efficientnet_b0_distilbert","mobilenetv4_bigru","yolo26_bigru","efficientnet_b0_bigru"]
        pending=pd.DataFrame([{"algorithm":a,"pca":p,"split":s,"status":"pending"} for a in all_names for p in (False,True) for s in ("testA","testB","testA+testB")])
        pending.to_csv(source,index=False);pd.DataFrame([{"algorithm":a,"status":"pending"} for a in all_names]).to_csv(out/"pca_comparison.csv",index=False);pd.DataFrame([{"algorithm":a,"pca":p,"status":"pending"} for a in all_names for p in (False,True)]).to_csv(out/"computational_efficiency.csv",index=False);pd.DataFrame([{"algorithm":a,"pca":p,"status":"pending"} for a in all_names for p in (False,True)]).to_csv(out/"feature_dimensionality.csv",index=False)
        pd.DataFrame([{"algorithm":a,"status":"pending"} for a in all_names[:3]]).to_csv(out/"table2_existing_reproduction.csv",index=False);pd.DataFrame([{"algorithm":a,"status":"pending"} for a in all_names for p in (False,) ]).to_csv(out/"table3_without_pca.csv",index=False);pd.DataFrame([{"algorithm":a,"status":"pending"} for a in all_names]).to_csv(out/"table4_with_pca.csv",index=False)
        pending.to_csv(out/"table5_pca_comparison.csv",index=False);pending.to_csv(out/"table6_computational_efficiency.csv",index=False);pending.to_csv(out/"table7_feature_dimensions.csv",index=False)
        with pd.ExcelWriter(out/"performance_results.xlsx",engine="openpyxl") as writer:
            hist.to_excel(writer,sheet_name="historical paper",index=False);pending.to_excel(writer,sheet_name="actual results pending",index=False)
        print("No candidate runs yet. Historical values are separate; all experiment rows are marked pending.");return
    df=pd.read_csv(source);combined=df[df.split=="testA+testB"].copy();primary=["algorithm","pca","candidate_accuracy","candidate_micro_precision","candidate_micro_recall","candidate_micro_f1","mean_iou","training_seconds","inference_ms_per_sample"]
    aggregate_metrics=[c for c in primary if c not in ("algorithm","pca")]+["grounding_accuracy_iou50","grounding_accuracy_iou75","peak_gpu_memory_mb","checkpoint_size_mb","original_feature_dim","reduced_feature_dim","dimension_reduction_pct","retained_variance"]
    summary=combined.groupby(["algorithm","pca"],dropna=False)[aggregate_metrics].agg(["mean","std"]).reset_index()
    summary.columns=["_".join(str(x) for x in col if str(x)!="") if isinstance(col,tuple) else col for col in summary.columns]
    summary.to_csv(out/"multi_seed_summary.csv",index=False)
    reproduced=combined[combined.algorithm.isin([x["algorithm"] for x in HIST])][["algorithm","pca","candidate_accuracy","candidate_micro_precision","candidate_micro_recall","candidate_micro_f1","mean_iou"]].copy();reproduced.insert(1,"source","actual_reproduction");historical=hist.rename(columns={"paper_accuracy_pct":"candidate_accuracy"});historical["candidate_accuracy"]=historical.candidate_accuracy/100;historical.insert(1,"source","paper_historical");pd.concat([historical,reproduced],ignore_index=True,sort=False).to_csv(out/"existing_algorithms_comparison.csv",index=False)
    no=df[(df.split=="testA+testB")&(df.pca==False)];yes=df[(df.split=="testA+testB")&(df.pca==True)];metrics=["candidate_accuracy","candidate_micro_precision","candidate_micro_recall","candidate_micro_f1","mean_iou","inference_ms_per_sample","training_seconds","peak_gpu_memory_mb","dimension_reduction_pct"]
    base=no.set_index(["algorithm","seed"]);pca=yes.set_index(["algorithm","seed"]);pairs=base.join(pca,lsuffix="_no_pca",rsuffix="_pca",how="inner");rows=[]
    for (alg,seed),r in pairs.iterrows():
        b=lambda k:r[k+"_no_pca"];q=lambda k:r[k+"_pca"]
        d={"algorithm":alg,"seed":seed,"candidate_accuracy_no_pca":b("candidate_accuracy"),"candidate_accuracy_pca":q("candidate_accuracy"),"accuracy_change_percentage_points":100*(q("candidate_accuracy")-b("candidate_accuracy")),"precision_delta":q("candidate_micro_precision")-b("candidate_micro_precision"),"recall_delta":q("candidate_micro_recall")-b("candidate_micro_recall"),"f1_delta":q("candidate_micro_f1")-b("candidate_micro_f1"),"mean_iou_delta":q("mean_iou")-b("mean_iou")}
        for field,col in (("training_seconds","training_time_reduction_pct"),("inference_ms_per_sample","inference_time_reduction_pct"),("peak_gpu_memory_mb","memory_reduction_pct"),("checkpoint_size_mb","checkpoint_size_reduction_pct")):
            d[col]=100*(b(field)-q(field))/b(field) if pd.notna(b(field)) and b(field) else None
        d.update({"feature_dimension_reduction_pct":q("dimension_reduction_pct"),"retained_variance":q("retained_variance")});rows.append(d)
    pca_table=pd.DataFrame(rows);pca_table.to_csv(out/"pca_comparison.csv",index=False)
    pca_table.to_csv(out/"table5_pca_comparison.csv",index=False)
    effcols=["algorithm","pca","training_seconds","inference_ms_per_sample","feature_extraction_ms_per_sample","pca_transform_ms_per_sample","throughput_samples_sec","total_parameters","trainable_parameters","checkpoint_size_mb","pca_storage_mb","peak_gpu_memory_mb"]
    df[df.split=="testA+testB"][effcols].to_csv(out/"computational_efficiency.csv",index=False)
    df[df.split=="testA+testB"][effcols].to_csv(out/"table6_computational_efficiency.csv",index=False)
    df[df.split=="testA+testB"][["algorithm","pca","original_feature_dim","reduced_feature_dim","retained_variance","dimension_reduction_pct","pca_fit_seconds","pca_storage_mb"]].to_csv(out/"feature_dimensionality.csv",index=False)
    df[df.split=="testA+testB"][["algorithm","pca","original_feature_dim","reduced_feature_dim","retained_variance","dimension_reduction_pct","pca_fit_seconds","pca_storage_mb"]].to_csv(out/"table7_feature_dimensions.csv",index=False)
    no[primary].to_csv(out/"table3_without_pca.csv",index=False);yes[primary].to_csv(out/"table4_with_pca.csv",index=False)
    all_sheets={"all test splits":df,"historical":hist,"existing reproduced":reproduced,"multi seed summary":summary,"PCA comparison":pca_table,"efficiency":df[df.split=="testA+testB"][effcols],"dimensions":df[df.split=="testA+testB"][["algorithm","pca","original_feature_dim","reduced_feature_dim","retained_variance","dimension_reduction_pct","pca_fit_seconds","pca_storage_mb"]]}
    with pd.ExcelWriter(out/"performance_results.xlsx",engine="openpyxl") as writer:
        for name,sheet in all_sheets.items():sheet.to_excel(writer,sheet_name=name[:31],index=False)
    for met,title,label in (("candidate_accuracy","Candidate selection accuracy before and after PCA","Accuracy"),("candidate_micro_precision","Candidate micro precision before and after PCA","Precision"),("candidate_micro_recall","Candidate micro recall before and after PCA","Recall"),("candidate_micro_f1","Candidate micro F1 before and after PCA","F1"),("mean_iou","Mean IoU comparison","Mean IoU")):
        _plot(combined,met,title,label,out/("comparison_"+met),True)
    for met,title,label in (("training_seconds","Training time","Seconds"),("inference_ms_per_sample","Inference latency","Milliseconds/sample"),("peak_gpu_memory_mb","Peak GPU memory","MB"),("checkpoint_size_mb","Checkpoint size","MB")):
        _plot(combined,met,title,label,out/("comparison_"+met),False)
    _plot(combined,"dimension_reduction_pct","Feature dimensionality reduction","Reduction (%)",out/"feature_dimensionality_reduction",False)
    hp=out/"historical_paper_results.png";fig,ax=plt.subplots(figsize=(9,5));ax.bar(hist.algorithm,hist.paper_accuracy_pct,color="#777777",label="Historical paper");sub=combined[combined.algorithm.isin(hist.algorithm)].copy();ax.scatter(sub.algorithm,sub.candidate_accuracy*100,color="#d04a35",marker="D",label="Actual reproduction");ax.set_ylabel("Candidate accuracy (%)");ax.tick_params(axis="x",rotation=25);ax.legend();ax.set_title("Historical paper results and actual reproductions");fig.tight_layout();fig.savefig(hp,dpi=300);fig.savefig(hp.with_suffix(".pdf"));plt.close(fig)
    for path in out.glob("*/training_history.csv"):
        h=pd.read_csv(path);fig,ax=plt.subplots(figsize=(7,4));ax.plot(h.epoch,h.train_loss,label="Train");ax.plot(h.epoch,h.validation_loss,label="Validation");ax.set(xlabel="Epoch",ylabel="Candidate cross-entropy",title=path.parent.name);ax.legend();fig.tight_layout();fig.savefig(out/(path.parent.name+"_loss.png"),dpi=300);fig.savefig(out/(path.parent.name+"_loss.pdf"));plt.close(fig)
    for path in out.glob("*/pca.joblib"):
        obj=joblib.load(path);fig,ax=plt.subplots(figsize=(7,4));ax.plot(range(1,len(obj.explained_variance_ratio_)+1),obj.explained_variance_ratio_.cumsum());ax.set(xlabel="Components",ylabel="Cumulative explained variance",title=path.parent.name);fig.tight_layout();fig.savefig(out/(path.parent.name+"_pca.png"),dpi=300);fig.savefig(out/(path.parent.name+"_pca.pdf"));plt.close(fig)
    eligible=combined[combined.algorithm.isin([x["algorithm"] for x in HIST])]
    best=combined.sort_values("candidate_accuracy",ascending=False).iloc[0]
    edge=combined.assign(accuracy_per_second=combined.candidate_accuracy/(combined.training_seconds.clip(lower=1))).sort_values("accuracy_per_second",ascending=False).iloc[0]
    pca_effect=pca_table.groupby("algorithm").accuracy_change_percentage_points.mean().to_dict() if len(pca_table) else {}
    lines=["# Candidate-grounding performance analysis","","## Evaluation protocol","","All five model families use the same per-image COCO instance-annotation candidate pool. The target index is used only as a training/evaluation label. Prediction sees candidate boxes and expression features. The reference paper does not specify candidate generation, so these annotation-based results should not be treated as a directly comparable detector-proposal reproduction.","","## Measured results","",f"The best measured candidate accuracy is **{best.algorithm}** (PCA={bool(best.pca)}): {best.candidate_accuracy:.4f}, mean IoU {best.mean_iou:.4f}.",f"The highest candidate-accuracy-per-training-second setting is **{edge.algorithm}** (PCA={bool(edge.pca)}), at {edge.accuracy_per_second:.6g} accuracy/second. This is a rough compute trade-off, not a device-specific edge benchmark.","","Candidate micro precision, recall and F1 equal candidate accuracy for this one-choice multiclass task. Localization is separately reported with mean IoU and grounding success at IoU 0.5 and 0.75.","","## Historical comparison","","Historical paper values and measured reproductions are in `existing_algorithms_comparison.csv`. Candidate pools may differ because the paper does not state its generation method.","","## PCA effect",""]
    for alg,delta in pca_effect.items(): lines.append(f"- `{alg}`: average paired candidate-accuracy change {delta:+.3f} percentage points (PCA minus no PCA).")
    lines += ["","## Multi-seed summary","","`multi_seed_summary.csv` reports mean and standard deviation across available seeds; standard deviation is blank for a single seed.","","The detailed metrics, timing, memory, model size, parameter counts and feature dimensions are in `performance_results.csv`, `computational_efficiency.csv` and `feature_dimensionality.csv`."]
    (out/"performance_analysis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Wrote comparison tables and PNG/PDF figures to {out}")
