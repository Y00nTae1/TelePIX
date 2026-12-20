"""B consumes only the two camera slots and their observation mask."""
import math

import torch
from torch import nn
from torchvision.models import resnet18


def classify(logit):
    if type(logit) not in (float, int) or not math.isfinite(logit):
        raise ValueError("Invalid decision logit")
    return logit >= 0


def masked_max(features, mask):
    if not mask.any(dim=1).all():
        raise ValueError("No observed image")
    return features.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)


def validate(pixels, mask):
    if not (isinstance(pixels, torch.Tensor) and pixels.dtype == torch.float32
            and pixels.ndim == 5 and pixels.shape[0] > 0
            and pixels.shape[1:] == (2, 3, 256, 256)):
        raise ValueError("Expected FP32 N x 2 x 3 x 256 x 256")
    if not (isinstance(mask, torch.Tensor) and mask.dtype == torch.bool
            and mask.shape == pixels.shape[:2] and mask.device == pixels.device):
        raise ValueError("Expected bool N x 2 mask")


class Decision(nn.Module):
    def __init__(self, stats):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.head = nn.Linear(512, 1)
        for key in ("mean", "processor_std"):
            self.register_buffer(key, torch.tensor(stats[key], dtype=torch.float32).view(1, 3, 1, 1))

    def normalize(self, observed):
        if not torch.isfinite(observed).all() or observed.amin() < 0 or observed.amax() > 255:
            raise ValueError("Invalid observed RGB")
        return (observed / 255 - self.mean) / self.processor_std

    def forward(self, pixels, mask):
        validate(pixels, mask)
        if not mask.any(dim=1).all():
            raise ValueError("Separate unobserved parts before forward")
        valid = self.encoder(self.normalize(pixels[mask]))
        # Each (part, slot) is unique. No unobserved pixel reaches batch norm.
        packed = valid.new_zeros((*mask.shape, valid.shape[-1]))
        packed[mask] = valid
        features = masked_max(packed, mask)
        if not self.training and features.device.type == "cpu":
            # A batched CPU Linear can choose different reductions by row position.
            return torch.cat([self.head(row.contiguous()) for row in features.split(1)]).flatten()
        return self.head(features).flatten()

    @torch.inference_mode()
    def predict(self, pixels, mask):
        validate(pixels, mask)
        if self.training:
            raise RuntimeError("Inference requires eval mode")
        keep = mask.any(dim=1)
        results = [dict(status="UNOBSERVED", logit=None, score=None, defect=None)
                   for _ in range(len(mask))]
        if keep.any():
            logits = self(pixels[keep], mask[keep])
            indices = keep.nonzero().flatten().tolist()
            complete = mask[keep].all(dim=1).tolist()
            for i, full, z, score in zip(indices, complete, logits.tolist(),
                                        logits.sigmoid().tolist(), strict=True):
                results[i] = dict(status="PUBLISHED" if full else "INCOMPLETE",
                                  logit=z, score=score, defect=classify(z))
        return results
