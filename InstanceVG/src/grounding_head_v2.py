import torch
import torch.nn as nn
import torch.nn.functional as F


class GroundingHead(nn.Module):

    def __init__(self, input_dim=256, hidden_dim=256):
        super().__init__()

        # Include spatial coordinates with visual features
        self.spatial_projection = nn.Sequential(
            nn.Linear(input_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # Predict a score for each spatial location
        self.attention_predictor = nn.Linear(hidden_dim, 1)

        # Predict a bounding-box candidate at each location
        self.box_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid()
        )

        # Predict confidence from the combined features
        self.confidence_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, fused_visual_tokens, spatial_shapes):

        batch_size = fused_visual_tokens.shape[0]

        coordinates = []

        for height, width in spatial_shapes:

            y = (
                torch.arange(
                    height,
                    device=fused_visual_tokens.device,
                    dtype=fused_visual_tokens.dtype
                ) + 0.5
            ) / height

            x = (
                torch.arange(
                    width,
                    device=fused_visual_tokens.device,
                    dtype=fused_visual_tokens.dtype
                ) + 0.5
            ) / width

            yy, xx = torch.meshgrid(y, x, indexing="ij")

            level_coordinates = torch.stack(
                [xx.reshape(-1), yy.reshape(-1)],
                dim=-1
            )

            coordinates.append(level_coordinates)

        coordinates = torch.cat(coordinates, dim=0)

        coordinates = coordinates.unsqueeze(0).expand(
            batch_size, -1, -1
        )

        # Combine visual features and spatial coordinates
        spatial_features = torch.cat(
            [fused_visual_tokens, coordinates],
            dim=-1
        )

        hidden_features = self.spatial_projection(
            spatial_features
        )

        # Calculate attention scores
        scores = self.attention_predictor(
            hidden_features
        ).squeeze(-1)

        weights = F.softmax(scores, dim=1)

        # Generate bounding-box candidates
        candidate_boxes = self.box_predictor(
            hidden_features
        )

        # Combine candidates using attention weights
        bbox = torch.sum(
            weights.unsqueeze(-1) * candidate_boxes,
            dim=1
        )

        # Calculate confidence
        pooled_features = torch.sum(
            weights.unsqueeze(-1) * hidden_features,
            dim=1
        )

        confidence = self.confidence_predictor(
            pooled_features
        )

        return {
            "bbox": bbox,
            "confidence": confidence,
            "spatial_attention": weights
        }