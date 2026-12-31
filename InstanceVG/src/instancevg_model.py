import torch
import torch.nn as nn
import timm

from transformers import AutoModel

from src.fusion import VisualLanguageFusion
from src.grounding_head_v2 import GroundingHead


class InstanceVGModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.visual_encoder = timm.create_model(
            "mobilenetv4_conv_small.e1200_r224_in1k",
            pretrained=True,
            features_only=True
        )

        self.text_encoder = AutoModel.from_pretrained(
            "google/mobilebert-uncased",
            output_hidden_states=True
        )

        self.fusion = VisualLanguageFusion(
            visual_channels=(32, 32, 64, 96, 960),
            text_dim=512,
            fusion_dim=256,
            num_heads=8
        )

        self.grounding_head = GroundingHead(
            input_dim=256,
            hidden_dim=256
        )

    def forward(self, images, input_ids, attention_mask):

        visual_features = self.visual_encoder(images)

        text_output = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        text_features = text_output.hidden_states[22]

        fusion_output = self.fusion(
            visual_features,
            text_features,
            attention_mask
        )

        predictions = self.grounding_head(
            fusion_output["fused_visual_tokens"],
            fusion_output["spatial_shapes"]
        )

        return {
            "bbox": predictions["bbox"],
            "confidence": predictions["confidence"],
            "spatial_attention": predictions["spatial_attention"],
            "spatial_shapes": fusion_output["spatial_shapes"]
        }