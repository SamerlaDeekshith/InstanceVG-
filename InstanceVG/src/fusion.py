import torch
import torch.nn as nn


class VisualLanguageFusion(nn.Module):

    def __init__(
        self,
        visual_channels=(32, 32, 64, 96, 960),
        text_dim=512,
        fusion_dim=256,
        num_heads=8
    ):
        super().__init__()

        # Project each visual feature level to 256 dimensions
        self.visual_projections = nn.ModuleList([
            nn.Conv2d(channels, fusion_dim, kernel_size=1)
            for channels in visual_channels
        ])

        # Project text features to 256 dimensions
        self.text_projection = nn.Linear(text_dim, fusion_dim)

        # Cross-attention between visual and text features
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.layer_norm = nn.LayerNorm(fusion_dim)

    def forward(self, visual_features, text_features, text_attention_mask=None):

        if len(visual_features) != len(self.visual_projections):
            raise ValueError("Unexpected number of visual feature levels.")

        visual_tokens = []
        spatial_shapes = []

        # Convert all visual feature maps into token sequences
        for feature, projection in zip(
            visual_features,
            self.visual_projections
        ):
            projected = projection(feature)

            batch_size, channels, height, width = projected.shape

            spatial_shapes.append((height, width))

            tokens = projected.flatten(2).transpose(1, 2)

            visual_tokens.append(tokens)

        # Combine tokens from all five visual levels
        visual_tokens = torch.cat(visual_tokens, dim=1)

        # Project language features
        text_tokens = self.text_projection(text_features)

        # Prepare padding mask for text
        padding_mask = None

        if text_attention_mask is not None:
            padding_mask = text_attention_mask == 0

        # Visual tokens attend to the text tokens
        attention_output, attention_weights = self.cross_attention(
            query=visual_tokens,
            key=text_tokens,
            value=text_tokens,
            key_padding_mask=padding_mask,
            need_weights=False
        )

        # Residual connection and normalization
        fused_visual_tokens = self.layer_norm(
            visual_tokens + attention_output
        )

        return {
            "fused_visual_tokens": fused_visual_tokens,
            "projected_text_tokens": text_tokens,
            "spatial_shapes": spatial_shapes
        }