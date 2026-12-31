"""Candidate-based grounding architectures used for the ten primary experiments."""
from __future__ import annotations
import time
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
from .models import VisualBackbone

class CandidateGrounder(nn.Module):
    """Scores COCO object candidates and returns the selected proposal box."""
    def __init__(self, architecture, text_kind, vocab_size=30522, weights=None, text_model="distilbert-base-uncased", hidden=128, dropout=.2):
        super().__init__(); self.architecture=architecture; self.text_kind=text_kind; self.backbone=VisualBackbone(architecture,weights); self.last_feature_seconds=0.; self.last_pca_seconds=0.
        self.visual_projection=nn.Linear(self.backbone.channels,256) if self.backbone.channels else nn.LazyLinear(256)
        if text_kind=="distilbert":
            self.text_encoder=AutoModel.from_pretrained(text_model); self.text_width=self.text_encoder.config.hidden_size; self.embedding=None; self.text_gru=None
        else:
            self.text_encoder=None; self.embedding=nn.Embedding(vocab_size,256,padding_idx=0); self.text_gru=nn.GRU(256,hidden,num_layers=2,batch_first=True,bidirectional=True,dropout=dropout); self.text_width=hidden*2
        self.text_projection=nn.Identity() if self.text_width==256 else nn.Linear(self.text_width,256)
        self.scorer=nn.Sequential(nn.Linear(516,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dropout),nn.Linear(256,1))

    def encode_text(self,input_ids,attention_mask):
        if self.text_kind=="distilbert":
            tokens=self.text_encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
            pooled=(tokens*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True).clamp(min=1)
        else:
            tokens,_=self.text_gru(self.embedding(input_ids)); pooled=(tokens*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True).clamp(min=1)
        return self.text_projection(pooled)

    def forward(self,images,input_ids,attention_mask,candidates,candidate_mask,pca_transform=None,profile=False,cached_features=None):
        self.backbone.eval()
        if cached_features is not None:
            fmap=cached_features.to(device=input_ids.device,dtype=torch.float32,non_blocking=input_ids.is_cuda)
            self.last_feature_seconds=0.
        elif profile and images.is_cuda:
            ev0=torch.cuda.Event(enable_timing=True); ev1=torch.cuda.Event(enable_timing=True); ev0.record(); fmap=self.backbone(images); ev1.record(); ev1.synchronize(); self.last_feature_seconds=ev0.elapsed_time(ev1)/1000
        else:
            t0=time.perf_counter() if profile else 0.; fmap=self.backbone(images); self.last_feature_seconds=time.perf_counter()-t0 if profile else 0.
        b,c,h,w=fmap.shape
        if pca_transform is not None:
            t0=time.perf_counter(); arr=fmap.permute(0,2,3,1).reshape(-1,c).detach().cpu().numpy(); arr=pca_transform.transform(arr)
            fmap=torch.as_tensor(arr,device=fmap.device,dtype=fmap.dtype).reshape(b,h,w,-1).permute(0,3,1,2).contiguous()
            if profile and fmap.is_cuda:
                torch.cuda.synchronize(fmap.device)
            self.last_pca_seconds=time.perf_counter()-t0
        else: self.last_pca_seconds=0.
        fmap=self.visual_projection(fmap.permute(0,2,3,1)).permute(0,3,1,2)
        _,k,_=candidates.shape
        # A 3x3 sample grid inside each candidate preserves local appearance and geometry.
        cx,cy,bw,bh=candidates.unbind(-1); xs=cx.unsqueeze(-1)+(torch.arange(3,device=fmap.device,dtype=fmap.dtype)-1)*bw.unsqueeze(-1)*.35; ys=cy.unsqueeze(-1)+(torch.arange(3,device=fmap.device,dtype=fmap.dtype)-1)*bh.unsqueeze(-1)*.35
        gx=xs[:,:,:,None].expand(-1,-1,-1,3)*2-1; gy=ys[:,:,None,:].expand(-1,-1,3,-1)*2-1; grid=torch.stack((gx,gy),-1).reshape(b*k,3,3,2)
        grid=grid.reshape(b,k,3,3,2)
        # Sample one image at a time to avoid materializing B*K copies of the
        # full feature map (which can exhaust GPU memory for crowded COCO scenes).
        roi=torch.stack([
            F.grid_sample(
                fmap[i:i+1].expand(k,-1,-1,-1),
                grid[i],
                mode="bilinear",padding_mode="border",align_corners=False,
            ).mean((2,3))
            for i in range(b)
        ],dim=0)
        lang=self.encode_text(input_ids,attention_mask)
        lang=lang[:,None,:].expand(-1,k,-1)
        logits=self.scorer(torch.cat((roi,lang,candidates),-1)).squeeze(-1).masked_fill(~candidate_mask,-1e9)
        probs=logits.softmax(-1); selected=logits.argmax(-1); boxes=candidates.gather(1,selected[:,None,None].expand(-1,1,4)).squeeze(1)
        return {"logits":logits,"probabilities":probs,"selected_index":selected,"bbox":boxes}
