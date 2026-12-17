"""PyTorch components for the paired wrist-direction experiment.

Inputs to the encoder are two channels per time step, not raw keypoints.
Run in float32 and cast the resulting slots to the LM embedding dtype.
"""

import torch
from torch import nn
from torch.nn import functional as F


def direction_track(wrist, shoulder, valid, scale, *, relative):
    """One track. Ordinates and median box height use the same square crop units."""
    if wrist.ndim != 1 or wrist.shape != shoulder.shape or wrist.shape != valid.shape:
        raise ValueError("Expected matching vectors of wrist, shoulder and validity")
    if valid.dtype != torch.bool or not len(wrist):
        raise ValueError("Use a nonempty boolean mask for jointly observed points")
    y = (wrist - shoulder if relative else wrist).float().masked_fill(~valid, 0)
    mean = y.sum() / valid.sum().clamp_min(1)
    y = ((y - mean) / max(0.01, float(scale))).clamp(-2, 2)
    return torch.stack((y.masked_fill(~valid, 0), valid.float()), -1)


class Odd(nn.Module):
    """An order-sensitive encoding with z(reverse(x)) = -z(x)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, 3, padding=1), nn.GELU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, track):
        if track.ndim != 3 or track.size(-1) != 2:
            raise ValueError("Expected [batch, time, 2]")
        x = track.transpose(1, 2) * track.new_tensor([4.0, 1.0]).view(1, 2, 1)
        both = self.net(torch.cat((x, x.flip(2)), dim=0)).squeeze(2)
        forward, backward = both.chunk(2)
        return (forward - backward) * 0.5


class SlotProject(nn.Module):
    """Use direction-pretrained encoder weights and learn eight prompt vectors."""

    def __init__(self, hidden, encoder_state):
        super().__init__()
        self.encoder = Odd()
        self.encoder.load_state_dict(encoder_state)
        self.encoder.requires_grad_(False)
        self.project = nn.Linear(32, 8 * hidden, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, track):
        z = self.encoder(track)
        z = z * (z.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        return self.project(z).reshape(len(z), 8, -1)


def short_answer_batch(prompt, direction, *, begin, end, stop):
    """Teacher forcing. Prompt is left padded and excludes the answer opener.

    Read token IDs from the model/template in use. Each direction is one ID.
    The final prompt token predicts begin, and end predicts stop.
    """
    if prompt.ndim != 2 or not prompt.size(1) or direction.shape != (len(prompt),):
        raise ValueError("Expected a nonempty prompt and one direction ID per row")
    labels = torch.stack([
        torch.full_like(direction, begin), direction,
        torch.full_like(direction, end), torch.full_like(direction, stop),
    ], dim=1)
    return torch.cat([prompt, labels[:, :-1]], dim=1), labels


def short_answer_loss(hidden, lm_head, labels):
    """Mean cross entropy over all vocabulary entries at the four response steps."""
    if hidden.ndim != 3 or hidden.size(1) < 4 or labels.shape != (len(hidden), 4):
        raise ValueError("Expected causal hidden states and four target IDs per sample")
    logits = lm_head(hidden[:, -4:]).float()
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten())
