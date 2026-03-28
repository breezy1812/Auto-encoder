from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(slots=True)
class ExperimentConfig:
    model_type: str = "linear"
    latent_dim: int = 32
    batch_size: int = 128
    epochs: int = 10
    learning_rate: float = 1e-3
    noise_std: float = 0.35
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "outputs"
    num_workers: int = 2
    max_train_samples: int | None = None
    max_test_samples: int | None = None

    @property
    def device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    @property
    def flatten_input(self) -> bool:
        return self.model_type == "linear"

    @property
    def is_denoising(self) -> bool:
        return self.model_type == "denoising"

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["device"] = self.device
        payload["flatten_input"] = self.flatten_input
        payload["is_denoising"] = self.is_denoising
        return payload

    def experiment_dir(self) -> Path:
        return Path(self.output_dir) / self.model_type
