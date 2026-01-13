import torch
import torch.nn as nn
import torch.nn.init as init


class AffineCoupling(nn.Module):
    """Single affine coupling layer used by RealNVP."""

    def __init__(self, mask: torch.Tensor, hidden_dim: int) -> None:
        super().__init__()
        self.input_dim = mask.numel()
        self.hidden_dim = hidden_dim

        # Mask splits features into conditioned part (1) and transformed part (0).
        self.register_buffer("mask", mask)

        # Scale network
        self.scale_fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.scale_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.scale_fc3 = nn.Linear(self.hidden_dim, self.input_dim)
        self.scale = nn.Parameter(torch.Tensor(self.input_dim))
        init.normal_(self.scale)

        # Translation network
        self.translation_fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.translation_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.translation_fc3 = nn.Linear(self.hidden_dim, self.input_dim)

    def _compute_scale(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.relu(self.scale_fc1(x * self.mask))
        s = torch.relu(self.scale_fc2(s))
        s = torch.relu(self.scale_fc3(s)) * self.scale
        return s

    def _compute_translation(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.relu(self.translation_fc1(x * self.mask))
        t = torch.relu(self.translation_fc2(t))
        t = self.translation_fc3(t)
        return t

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Transform latent variable into observed variable
        s = self._compute_scale(x)
        t = self._compute_translation(x)

        y = self.mask * x + (1 - self.mask) * (x * torch.exp(s) + t)
        logdet = torch.sum((1 - self.mask) * s, dim=-1)
        return y, logdet

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Transform observed variable into latent variable
        s = self._compute_scale(y)
        t = self._compute_translation(y)

        x = self.mask * y + (1 - self.mask) * ((y - t) * torch.exp(-s))
        logdet = torch.sum((1 - self.mask) * (-s), dim=-1)
        return x, logdet


class RealNVP2D(nn.Module):
    """Vanilla RealNVP for 2D density estimation."""

    def __init__(self, masks: list[list[float]], hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        mask_tensors = [torch.tensor(m, dtype=torch.get_default_dtype()) for m in masks]
        self.masks = nn.ParameterList([nn.Parameter(m, requires_grad=False) for m in mask_tensors])
        self.affine_couplings = nn.ModuleList([
            AffineCoupling(self.masks[i], self.hidden_dim) for i in range(len(self.masks))
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Map latent z to observed x
        y = x
        logdet_tot = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for affine in self.affine_couplings:
            y, logdet = affine(y)
            logdet_tot = logdet_tot + logdet

        # Squash to [-4, 4] for stability
        logdet = torch.sum(torch.log(torch.abs(4 * (1 - torch.tanh(y) ** 2))), dim=-1)
        y = 4 * torch.tanh(y)
        logdet_tot = logdet_tot + logdet
        return y, logdet_tot

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Map observed x back to latent z
        x = y
        logdet_tot = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)

        # Invert squashing
        logdet = torch.sum(torch.log(torch.abs(1.0 / 4.0 * 1 / (1 - (x / 4) ** 2))), dim=-1)
        x = 0.5 * torch.log((1 + x / 4) / (1 - x / 4))
        logdet_tot = logdet_tot + logdet

        # Invert coupling layers in reverse order
        for affine in reversed(self.affine_couplings):
            x, logdet = affine.inverse(x)
            logdet_tot = logdet_tot + logdet
        return x, logdet_tot
