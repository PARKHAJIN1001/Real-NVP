import argparse
import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.optim as optim

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.models import RealNVP2D
from src.utils import compute_U1, compute_U2, compute_U3, compute_U4


def train_potential(potential_index: int = 1, num_steps: int = 5000, hidden_dim: int = 128, lr: float = 1e-4) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    potentials = [compute_U1, compute_U2, compute_U3, compute_U4]
    compute_U = potentials[potential_index - 1]

    masks = [
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    model = RealNVP2D(masks, hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for step in range(num_steps):
        z = torch.randn(1024, 2, device=device, dtype=torch.get_default_dtype())
        x, logdet = model(z)

        logp = -compute_U(x)
        loss = torch.mean(-logdet - logp)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 1000 == 0:
            print(f"Step {step + 1}/{num_steps}, Loss: {loss.item():.5f}")

    with torch.no_grad():
        z = torch.randn(1000, 2, device=device, dtype=torch.get_default_dtype())
        x, _ = model(z)
        x_np = x.cpu().numpy()

    plt.figure(figsize=(8, 6))
    plt.scatter(x_np[:, 0], x_np[:, 1], s=10)
    plt.xlabel(r"$X_1$")
    plt.ylabel(r"$X_2$")
    plt.xlim([-4, 4])
    plt.ylim([-4, 4])
    plt.title(f"Potential U{potential_index}")
    plt.savefig(os.path.join(PROJECT_ROOT, f"potential_U{potential_index}_results.png"))
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--potential_index", type=int, default=1, choices=range(1, 5), help="Potential function index (1-4)")
    parser.add_argument("--num_steps", type=int, default=5000)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train_potential(args.potential_index, args.num_steps, args.hidden_dim, args.lr)
