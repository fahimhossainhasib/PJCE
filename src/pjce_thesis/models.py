"""Checkpoint-compatible networks, extracted from the final experiment definition."""

import torch
from torch import nn


class Network(nn.Module):

    def __init__(self, width=250, outputs=4, layers=2):
        super().__init__()
        torch.manual_seed(42)
        blocks, previous = ([], 12)
        for _ in range(layers):
            blocks.extend([nn.Linear(previous, width), nn.SiLU(), nn.Dropout(0.1)])
            previous = width
        blocks.append(nn.Linear(previous, outputs))
        self.net = nn.Sequential(*blocks)

    def forward(self, inputs):
        return self.net(inputs)


def parameter_count(width, outputs, layers=2, members=1):
    return members * (
        13 * width + (layers - 1) * (width * width + width) + (width + 1) * outputs
    )


def load_networks(checkpoint, outputs):
    networks = []
    for state in checkpoint["states"]:
        model = Network(checkpoint["width"], outputs, checkpoint.get("layers", 2))
        model.load_state_dict(state)
        networks.append(model.eval())
    return networks
