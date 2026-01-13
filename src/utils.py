import torch
import numpy as np


def compute_U1(x: torch.Tensor) -> torch.Tensor:
    """First potential energy function."""
    x1, x2 = x[:, 0], x[:, 1]
    w1 = torch.sin(2 * np.pi * x1 / 4)
    term = 0.5 * ((torch.norm(x, dim=1) - 2) / 0.4) ** 2
    mix = torch.exp(-0.5 * ((x1 - 2) / 0.6) ** 2) + torch.exp(-0.5 * ((x1 + 2) / 0.6) ** 2) + 1e-10
    return term - torch.log(mix) - torch.log(torch.exp(-0.5 * ((x2 - w1) / 0.35) ** 2) + 1e-10)


def compute_U2(x: torch.Tensor) -> torch.Tensor:
    """Second potential energy function."""
    x1, x2 = x[:, 0], x[:, 1]
    w1 = torch.sin(2 * np.pi * x1 / 4)
    w2 = 3 * torch.exp(-0.5 * ((x1 - 1) / 0.6) ** 2)
    mix = torch.exp(-0.5 * ((x2 - w1) / 0.35) ** 2) + torch.exp(-0.5 * ((x2 - w1 + w2) / 0.35) ** 2) + 1e-10
    return -torch.log(mix)


def compute_U3(x: torch.Tensor) -> torch.Tensor:
    """Third potential energy function."""
    x1, x2 = x[:, 0], x[:, 1]
    w1 = torch.sin(2 * np.pi * x1 / 4)
    w3 = 3 / (1 + torch.exp(-(x1 - 1) / 0.3))
    mix = torch.exp(-0.5 * ((x2 - w1) / 0.4) ** 2) + torch.exp(-0.5 * ((x2 - w1 + w3) / 0.35) ** 2) + 1e-10
    return -torch.log(mix)


def compute_U4(x: torch.Tensor) -> torch.Tensor:
    """Fourth potential energy function."""
    x1, x2 = x[:, 0], x[:, 1]
    w1 = torch.sin(2 * np.pi * x1 / 4)
    w2 = 3 * torch.exp(-0.5 * ((x1 - 1) / 0.6) ** 2)
    mix = torch.exp(-0.5 * ((x2 - w1) / 0.4) ** 2) + torch.exp(-0.5 * ((x2 - w1 + w2) / 0.35) ** 2) + 1e-10
    return -torch.log(mix)


def get_potential_function(index: int):
    """Return potential energy function by index (1-4)."""
    potentials = {
        1: compute_U1,
        2: compute_U2,
        3: compute_U3,
        4: compute_U4,
    }
    return potentials.get(index, compute_U1)
