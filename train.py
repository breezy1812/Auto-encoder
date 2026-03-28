from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autoencoder_tutorial.config import ExperimentConfig
from autoencoder_tutorial.data import create_dataloaders
from autoencoder_tutorial.engine import collect_latent_codes, collect_reconstruction_examples, fit
from autoencoder_tutorial.models import ConvAutoencoder, DenoisingAutoencoder, LinearAutoencoder
from autoencoder_tutorial.visualization import save_latent_space_plot, save_loss_curve, save_reconstruction_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tutorial autoencoders on Fashion-MNIST.")
    parser.add_argument("--model", choices=["linear", "conv", "denoising"], default="linear")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--noise-std", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(config: ExperimentConfig) -> torch.nn.Module:
    if config.model_type == "linear":
        return LinearAutoencoder(latent_dim=config.latent_dim)
    if config.model_type == "conv":
        return ConvAutoencoder(latent_dim=config.latent_dim)
    if config.model_type == "denoising":
        return DenoisingAutoencoder(latent_dim=config.latent_dim, noise_std=config.noise_std)
    raise ValueError(f"Unsupported model type: {config.model_type}")


def save_config(config: ExperimentConfig) -> None:
    experiment_dir = config.experiment_dir()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    config_path = experiment_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config.to_dict(), file, indent=2)


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        model_type=args.model,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        noise_std=args.noise_std,
        seed=args.seed,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
    )

    set_seed(config.seed)
    save_config(config)

    train_loader, test_loader = create_dataloaders(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        flatten=config.flatten_input,
        num_workers=config.num_workers,
        max_train_samples=config.max_train_samples,
        max_test_samples=config.max_test_samples,
    )

    model = build_model(config).to(config.device)
    print(f"Training {config.model_type} autoencoder on {config.device}")

    history = fit(
        model,
        train_loader,
        test_loader,
        device=config.device,
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        denoising=config.is_denoising,
        noise_std=config.noise_std,
    )

    experiment_dir = config.experiment_dir()
    torch.save(model.state_dict(), experiment_dir / "model.pt")
    save_loss_curve(history.train_loss, history.val_loss, experiment_dir / "loss_curve.png")

    originals, reconstructions, noisy_inputs = collect_reconstruction_examples(
        model,
        test_loader,
        device=config.device,
        denoising=config.is_denoising,
        noise_std=config.noise_std,
    )
    save_reconstruction_grid(
        originals,
        reconstructions,
        experiment_dir / "reconstructions.png",
        noisy_inputs=noisy_inputs,
    )

    if config.latent_dim == 2:
        latents, labels = collect_latent_codes(model, test_loader, device=config.device)
        save_latent_space_plot(latents, labels, experiment_dir / "latent_space.png")

    print(f"Artifacts saved to: {experiment_dir}")


if __name__ == "__main__":
    main()
