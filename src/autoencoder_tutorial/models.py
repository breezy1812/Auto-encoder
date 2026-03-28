from __future__ import annotations

import torch
from torch import nn


class LinearAutoencoder(nn.Module):
    def __init__(self, input_dim: int = 28 * 28, latent_dim: int = 32) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.encoder(inputs)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        latents = self.encode(inputs)
        return self.decode(latents)


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 32) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.to_latent = nn.Linear(32 * 7 * 7, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 32 * 7 * 7)
        self.reconstruction = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded = self.features(inputs)
        return self.to_latent(encoded.view(inputs.size(0), -1))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        expanded = self.from_latent(latents)
        expanded = expanded.view(latents.size(0), 32, 7, 7)
        return self.reconstruction(expanded)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        latents = self.encode(inputs)
        return self.decode(latents)


class DenoisingAutoencoder(ConvAutoencoder):
    def __init__(self, latent_dim: int = 32, noise_std: float = 0.35) -> None:
        super().__init__(latent_dim=latent_dim)
        self.noise_std = noise_std
