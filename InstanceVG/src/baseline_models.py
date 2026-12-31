
import torch
import torch.nn as nn
import timm

from src.fusion import VisualLanguageFusion
from src.grounding_head_v2 import GroundingHead


class CNNLSTMModel(nn.Module):

    def __init__(self):
        super().__init__()

        # CNN visual encoder
        self.visual_encoder = timm.create_model(
            "mobilenetv4_conv_small.e1200_r224_in1k",
            pretrained=True,
            features_only=True
        )

        # LSTM text encoder
        self.embedding = nn.Embedding(
            30522, 256,
            padding_idx=0
        )

        self.text_encoder = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )

        # Cross-modal fusion
        self.fusion = VisualLanguageFusion(
            visual_channels=(32, 32, 64, 96, 960),
            text_dim=256,
            fusion_dim=256,
            num_heads=8
        )

        self.grounding_head = GroundingHead(
            input_dim=256,
            hidden_dim=256
        )

    def forward(self, images, input_ids, attention_mask):

        visual_features = self.visual_encoder(images)

        embedded_text = self.embedding(input_ids)

        text_features, _ = self.text_encoder(embedded_text)

        fusion_output = self.fusion(
            visual_features,
            text_features,
            attention_mask
        )

        predictions = self.grounding_head(
            fusion_output["fused_visual_tokens"],
            fusion_output["spatial_shapes"]
        )

        return predictions


class CNNTransformerModel(nn.Module):

    def __init__(self):
        super().__init__()

        # CNN visual encoder
        self.visual_encoder = timm.create_model(
            "mobilenetv4_conv_small.e1200_r224_in1k",
            pretrained=True,
            features_only=True
        )

        # Transformer text encoder
        self.embedding = nn.Embedding(
            30522, 256,
            padding_idx=0
        )

        self.position_embedding = nn.Embedding(
            40, 256
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True
        )

        self.text_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        # Cross-modal fusion
        self.fusion = VisualLanguageFusion(
            visual_channels=(32, 32, 64, 96, 960),
            text_dim=256,
            fusion_dim=256,
            num_heads=8
        )

        self.grounding_head = GroundingHead(
            input_dim=256,
            hidden_dim=256
        )

    def forward(self, images, input_ids, attention_mask):

        visual_features = self.visual_encoder(images)

        positions = torch.arange(
            input_ids.shape[1],
            device=input_ids.device
        ).unsqueeze(0)

        embedded_text = (
            self.embedding(input_ids)
            + self.position_embedding(positions)
        )

        text_features = self.text_encoder(
            embedded_text,
            src_key_padding_mask=(attention_mask == 0)
        )

        fusion_output = self.fusion(
            visual_features,
            text_features,
            attention_mask
        )

        predictions = self.grounding_head(
            fusion_output["fused_visual_tokens"],
            fusion_output["spatial_shapes"]
        )

        return predictions
