"""YOLO26/EfficientNet visual features, optional PCA, and text-conditioned BiGRU grounding."""
from __future__ import annotations

from typing import Any

import torch
import time
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel


class VisualBackbone(nn.Module):
    """A frozen spatial feature extractor. YOLO uses its actual YOLO26 neck output."""
    def __init__(self, kind: str, weights: str | None = None):
        super().__init__()
        self.kind = kind
        self._yolo_hook = None
        if kind in {"efficientnet_b0", "resnet18", "mobilenet_v4"}:
            import timm
            model_name={"efficientnet_b0":"efficientnet_b0.ra_in1k","resnet18":"resnet18.a1_in1k","mobilenet_v4":"mobilenetv4_conv_small.e1200_r224_in1k"}[kind]
            kwargs={"features_only":True}
            if kind=="efficientnet_b0": kwargs["out_indices"]=(4,)
            if kind=="resnet18": kwargs["out_indices"]=(4,)
            if weights is not None: kwargs["pretrained"]=False
            else: kwargs["pretrained"]=True
            self.model=timm.create_model(model_name,**kwargs)
            if weights:
                state = torch.load(weights, map_location="cpu", weights_only=True)
                self.model.load_state_dict(state.get("model", state), strict=False)
            self.channels = self.model.feature_info.channels()[-1]
        elif kind == "yolo26":
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError("YOLO26 requires the ultralytics package; install the project's requirements.") from exc
            # Deliberately request YOLO26 weights; never fall back to a different YOLO generation.
            self.model = YOLO(weights or "yolo26n.pt").model
            self.model.eval()
            modules = getattr(self.model, "model", None)
            if modules is None or len(modules) < 2:
                raise RuntimeError("This Ultralytics build does not expose the expected YOLO26 model layers.")
            self._yolo_hook = modules[-1].register_forward_pre_hook(self._capture_yolo_input)
            self._captured: Any = None
            self.channels = None
        else:
            raise ValueError(f"Unsupported backbone: {kind}")
        for p in self.parameters():
            p.requires_grad_(False)

    def _capture_yolo_input(self, module, inputs):
        self._captured = inputs[0]

    def forward(self, images):
        with torch.no_grad():
            if self.kind in {"efficientnet_b0", "resnet18", "mobilenet_v4"}:
                return self.model(images)[-1]
            self._captured = None
            self.model(images)
            feat = self._captured
            if isinstance(feat, (tuple, list)):
                # Select the finest neck map, preserving its real H×W ordering.
                feat = max(feat, key=lambda x: x.shape[-2] * x.shape[-1])
            if not isinstance(feat, torch.Tensor) or feat.ndim != 4:
                raise RuntimeError("YOLO26 neck hook did not return a spatial feature map.")
            self.channels = feat.shape[1]
            return feat


class GroundingBiGRU(nn.Module):
    """Spatial tokens remain in raster order; query text attends into visual tokens."""
    def __init__(self, backbone: str, pca_dim: int | None = None, weights: str | None = None,
                 text_model: str = "google/mobilebert-uncased", hidden: int = 192,
                 dropout: float = 0.2):
        super().__init__()
        self.backbone = VisualBackbone(backbone, weights)
        self.pca_dim = pca_dim
        self.last_pca_seconds = 0.0
        self.last_feature_seconds = 0.0
        self.text_encoder = AutoModel.from_pretrained(text_model)
        text_dim = self.text_encoder.config.hidden_size
        self.text_projection = nn.Linear(text_dim, 256)
        visual_dim = pca_dim or self.backbone.channels
        self.visual_projection = nn.Linear(visual_dim, 256) if visual_dim is not None else nn.LazyLinear(256)
        self.cross_attention = nn.MultiheadAttention(256, 8, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(256)
        self.bigru = nn.GRU(256, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(hidden * 2, 1)
        self.size = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 2), nn.Sigmoid())

    def forward(self, images, input_ids, attention_mask, pca_transform=None, profile=False):
        self.backbone.eval()
        if profile and images.is_cuda:
            start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True); start.record()
            feature = self.backbone(images); end.record(); end.synchronize(); self.last_feature_seconds=start.elapsed_time(end)/1000
        else:
            t0=time.perf_counter() if profile else 0.0
            feature = self.backbone(images)
            self.last_feature_seconds=time.perf_counter()-t0 if profile else 0.0
        b, c, h, w = feature.shape
        visual = feature.flatten(2).transpose(1, 2)
        if pca_transform is not None:
            # sklearn PCA is fixed, learned only from training-set tokens.
            device = visual.device
            t0=time.perf_counter()
            flat = visual.detach().reshape(-1, c).cpu().numpy()
            flat = pca_transform.transform(flat)
            self.last_pca_seconds=time.perf_counter()-t0
            visual = torch.as_tensor(flat, device=device, dtype=feature.dtype).reshape(b, h*w, -1)
        visual = self.visual_projection(visual)
        text = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        text = self.text_projection(text)
        attended, _ = self.cross_attention(visual, text, text, key_padding_mask=(attention_mask == 0), need_weights=False)
        fused = self.norm(visual + attended)
        encoded, _ = self.bigru(fused)
        encoded = self.dropout(encoded)
        weights = F.softmax(self.attention(encoded).squeeze(-1), dim=1)
        yy, xx = torch.meshgrid(
            (torch.arange(h, device=images.device, dtype=images.dtype)+0.5)/h,
            (torch.arange(w, device=images.device, dtype=images.dtype)+0.5)/w,
            indexing="ij")
        coords = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
        center = (weights.unsqueeze(-1) * coords.unsqueeze(0)).sum(dim=1)
        pooled = (weights.unsqueeze(-1) * encoded).sum(dim=1)
        return {"bbox": torch.cat((center, self.size(pooled)), dim=-1), "confidence": torch.sigmoid(self.attention(pooled))}

