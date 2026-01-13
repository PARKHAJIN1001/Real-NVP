import math
import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from sklearn import datasets

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.models import RealNVP2D


def train_moon(num_steps: int = 5000, hidden_dim: int = 128, lr: float = 1e-4) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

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
        x_data, labels = datasets.make_moons(n_samples=512, noise=0.05)
        x = torch.tensor(x_data, device=device, dtype=torch.get_default_dtype())

        z, logdet = model.inverse(x)
        loss = torch.log(z.new_tensor([2 * math.pi])) + torch.mean(torch.sum(0.5 * z ** 2, dim=-1) - logdet)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 1000 == 0:
            print(f"Step {step + 1}/{num_steps}, Loss: {loss.item():.5f}")

    with torch.no_grad():
        x_test, label_test = datasets.make_moons(n_samples=1000, noise=0.05)
        x_test_t = torch.tensor(x_test, device=device, dtype=torch.get_default_dtype())
        z_test, _ = model.inverse(x_test_t)

        z_gen = torch.randn(1000, 2, device=device, dtype=torch.get_default_dtype())
        x_gen, _ = model(z_gen)

        x_test_np = x_test_t.cpu().numpy()
        z_test_np = z_test.cpu().numpy()
        z_gen_np = z_gen.cpu().numpy()
        x_gen_np = x_gen.cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].scatter(x_test_np[label_test == 0, 0], x_test_np[label_test == 0, 1], s=10)
    axes[0, 0].scatter(x_test_np[label_test == 1, 0], x_test_np[label_test == 1, 1], s=10)
    axes[0, 0].set_title("X sampled from Moon dataset")
    axes[0, 0].set_xlabel(r"$x_1$")
    axes[0, 0].set_ylabel(r"$x_2$")

    axes[0, 1].scatter(z_test_np[label_test == 0, 0], z_test_np[label_test == 0, 1], s=10)
    axes[0, 1].scatter(z_test_np[label_test == 1, 0], z_test_np[label_test == 1, 1], s=10)
    axes[0, 1].set_title("Z transformed from X")
    axes[0, 1].set_xlabel(r"$z_1$")
    axes[0, 1].set_ylabel(r"$z_2$")

    axes[1, 0].scatter(z_gen_np[:, 0], z_gen_np[:, 1], s=10)
    axes[1, 0].set_title("Z sampled from normal distribution")
    axes[1, 0].set_xlabel(r"$z_1$")
    axes[1, 0].set_ylabel(r"$z_2$")

    axes[1, 1].scatter(x_gen_np[:, 0], x_gen_np[:, 1], s=10)
    axes[1, 1].set_title("X transformed from Z")
    axes[1, 1].set_xlabel(r"$x_1$")
    axes[1, 1].set_ylabel(r"$x_2$")

    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_ROOT, "moon_results.png"))
    plt.show()


if __name__ == "__main__":
    train_moon()
