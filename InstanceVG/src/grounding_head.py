import torch
import torch.nn as nn
import torch.nn.functional as F


class GroundingHead(nn.Module):

    def __init__(self, input_dim=256, hidden_dim=256):
        super().__init__()

        # Learn the importance of each spatial visual token
        self.spatial_attention = nn.Linear(input_dim, 1)

        # Predict bounding-box width and height
        self.size_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2),
            nn.Sigmoid()
        )

        # Predict confidence
        self.confidence_predictor = nn.Sequential(
            nn.Linear(input_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, fused_visual_tokens, spatial_shapes):

        # Calculate spatial attention weights
        scores = self.spatial_attention(
            fused_visual_tokens
        ).squeeze(-1)

        weights = F.softmax(scores, dim=1)

        # Generate normalized spatial coordinates
        coordinates = []

        for height, width in spatial_shapes:

            y = (torch.arange(
                height,
                device=fused_visual_tokens.device,
                dtype=fused_visual_tokens.dtype
            ) + 0.5) / height

            x = (torch.arange(
                width,
                device=fused_visual_tokens.device,
                dtype=fused_visual_tokens.dtype
            ) + 0.5) / width

            yy, xx = torch.meshgrid(y, x, indexing="ij")

            level_coordinates = torch.stack(
                [xx.reshape(-1), yy.reshape(-1)],
                dim=-1
            )

            coordinates.append(level_coordinates)

        coordinates = torch.cat(coordinates, dim=0)

        # Predict box center using spatial attention
        center = torch.sum(
            weights.unsqueeze(-1) * coordinates.unsqueeze(0),
            dim=1
        )

        # Aggregate visual features using attention
        pooled_features = torch.sum(
            weights.unsqueeze(-1) * fused_visual_tokens,
            dim=1
        )

        # Predict width and height
        size = self.size_predictor(pooled_features)

        # Combine center and size
        bbox = torch.cat([center, size], dim=-1)

        # Predict confidence
        confidence = self.confidence_predictor(
            pooled_features
        )

        return {
            "bbox": bbox,
            "confidence": confidence,
            "spatial_attention": weights
        }