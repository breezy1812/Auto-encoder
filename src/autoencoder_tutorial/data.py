from __future__ import annotations

from typing import Iterable

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def build_transform(flatten: bool):
    steps: list[object] = [transforms.ToTensor()]
    if flatten:
        steps.append(transforms.Lambda(lambda image: image.view(-1)))
    return transforms.Compose(steps)


def maybe_limit_dataset(dataset, max_samples: int | None):
    if max_samples is None:
        return dataset
    capped_size = min(max_samples, len(dataset))
    return Subset(dataset, range(capped_size))


def create_dataloaders(
    *,
    data_dir: str,
    batch_size: int,
    flatten: bool,
    num_workers: int,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    transform = build_transform(flatten=flatten)

    train_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    train_dataset = maybe_limit_dataset(train_dataset, max_train_samples)
    test_dataset = maybe_limit_dataset(test_dataset, max_test_samples)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, test_loader


def label_names() -> Iterable[str]:
    return (
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    )
