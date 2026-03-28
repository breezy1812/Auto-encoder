from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch


def to_image_tensor(batch: torch.Tensor) -> torch.Tensor:
    if batch.dim() == 2:
        return batch.view(batch.size(0), 1, 28, 28)
    return batch


def save_loss_curve(train_loss: list[float], val_loss: list[float], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_loss, label="train")
    ax.plot(val_loss, label="validation")
    ax.set_title("Reconstruction Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_reconstruction_grid(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    output_path: Path,
    noisy_inputs: torch.Tensor | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    originals = to_image_tensor(originals)
    reconstructions = to_image_tensor(reconstructions)
    noisy_inputs = None if noisy_inputs is None else to_image_tensor(noisy_inputs)

    columns = 3 if noisy_inputs is not None else 2
    row_count = originals.size(0)
    fig, axes = plt.subplots(row_count, columns, figsize=(columns * 2.6, row_count * 2.2))
    if row_count == 1:
        axes = [axes]

    for row_index in range(row_count):
        row_axes = axes[row_index]
        if columns == 2:
            row_axes = [row_axes[0], row_axes[1]]
        titles = ["Original"]
        images = [originals[row_index]]
        if noisy_inputs is not None:
            titles.append("Noisy input")
            images.append(noisy_inputs[row_index])
        titles.append("Reconstruction")
        images.append(reconstructions[row_index])

        for axis, title, image in zip(row_axes, titles, images):
            axis.imshow(image.squeeze(0), cmap="magma")
            axis.set_title(title)
            axis.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_latent_space_plot(latents: torch.Tensor, labels: torch.Tensor, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(latents[:, 0], latents[:, 1], c=labels, s=9, cmap="tab10", alpha=0.75)
    ax.set_title("2D Latent Space")
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    legend = ax.legend(*scatter.legend_elements(), title="Class", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
