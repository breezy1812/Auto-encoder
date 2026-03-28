from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from tqdm.auto import tqdm


@dataclass(slots=True)
class TrainingHistory:
    train_loss: list[float]
    val_loss: list[float]


def add_gaussian_noise(inputs: torch.Tensor, noise_std: float) -> torch.Tensor:
    noisy_inputs = inputs + torch.randn_like(inputs) * noise_std
    return noisy_inputs.clamp(0.0, 1.0)


def prepare_batch(
    inputs: torch.Tensor,
    *,
    denoising: bool,
    noise_std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    targets = inputs
    noisy_inputs = None
    if denoising:
        noisy_inputs = add_gaussian_noise(inputs, noise_std=noise_std)
        return noisy_inputs, targets, noisy_inputs
    return inputs, targets, noisy_inputs


def run_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    *,
    device: str,
    optimizer: torch.optim.Optimizer | None,
    denoising: bool,
    noise_std: float,
    description: str,
) -> float:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_examples = 0

    progress = tqdm(dataloader, desc=description, leave=False)
    for inputs, _ in progress:
        inputs = inputs.to(device)
        model_inputs, targets, _ = prepare_batch(
            inputs,
            denoising=denoising,
            noise_std=noise_std,
        )

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            reconstructions = model(model_inputs)
            loss = criterion(reconstructions, targets)
            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = inputs.size(0)
        total_examples += batch_size
        total_loss += loss.item() * batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total_examples, 1)


@torch.no_grad()
def collect_reconstruction_examples(
    model: nn.Module,
    dataloader,
    *,
    device: str,
    denoising: bool,
    noise_std: float,
    max_examples: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    model.eval()
    inputs, _ = next(iter(dataloader))
    inputs = inputs[:max_examples].to(device)
    model_inputs, targets, noisy_inputs = prepare_batch(
        inputs,
        denoising=denoising,
        noise_std=noise_std,
    )
    reconstructions = model(model_inputs)
    return targets.cpu(), reconstructions.cpu(), None if noisy_inputs is None else noisy_inputs.cpu()


@torch.no_grad()
def collect_latent_codes(model: nn.Module, dataloader, *, device: str, max_batches: int = 20):
    model.eval()
    codes = []
    labels = []
    for batch_index, (inputs, batch_labels) in enumerate(dataloader):
        if batch_index >= max_batches:
            break
        inputs = inputs.to(device)
        latents = model.encode(inputs)
        codes.append(latents.cpu())
        labels.append(batch_labels)
    return torch.cat(codes, dim=0), torch.cat(labels, dim=0)


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    device: str,
    epochs: int,
    learning_rate: float,
    denoising: bool,
    noise_std: float,
) -> TrainingHistory:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = TrainingHistory(train_loss=[], val_loss=[])
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            device=device,
            optimizer=optimizer,
            denoising=denoising,
            noise_std=noise_std,
            description=f"Train {epoch}/{epochs}",
        )
        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            device=device,
            optimizer=None,
            denoising=denoising,
            noise_std=noise_std,
            description=f"Eval {epoch}/{epochs}",
        )
        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    return history
