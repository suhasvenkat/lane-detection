"""PolyLaneNet — curve-based lane detection via polynomial regression."""
import torch
import torch.nn as nn
import torchvision.models as tv


class PolyLaneNet(nn.Module):
    def __init__(self, num_lanes=4, num_points=5, backbone="resnet34"):
        super().__init__()
        self.num_lanes = num_lanes
        self.num_points = num_points

        backbone_fn = getattr(tv, backbone)
        bb = backbone_fn(weights="DEFAULT")
        self.features = nn.Sequential(*list(bb.children())[:-2])  # strip avgpool + fc
        feat_dim = 512

        # per-lane head: polynomial coeffs + visibility + start/end y
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_lanes * (num_points + 1 + 2)),  # coeffs + vis + start_y + end_y
        )

    def forward(self, x):
        feats = self.features(x)
        out = self.head(feats)
        B = x.size(0)
        out = out.view(B, self.num_lanes, self.num_points + 3)
        coeffs = out[:, :, :self.num_points]           # polynomial coefficients
        visibility = torch.sigmoid(out[:, :, self.num_points])   # lane present?
        start_y = torch.sigmoid(out[:, :, self.num_points + 1])  # normalised 0-1
        end_y = torch.sigmoid(out[:, :, self.num_points + 2])
        return {"coeffs": coeffs, "visibility": visibility, "start_y": start_y, "end_y": end_y}
