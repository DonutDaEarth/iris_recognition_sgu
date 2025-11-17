"""Utilities for downloading and preprocessing iris datasets."""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import pandas as pd
import requests
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CASIA_BASE_URL = (
    "https://raw.githubusercontent.com/mvjq/IrisRecognition/master/CASIA1/{subject}/{filename}"
)
DEFAULT_SUBJECTS = tuple(range(1, 9))  # keep download footprint manageable


@dataclass
class DatasetSummary:
    """Simple container describing how many samples we prepared."""

    total_images: int
    subjects: int
    images_per_subject: float


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_casia_subset(
    target_root: Path | str,
    subjects: Sequence[int] = DEFAULT_SUBJECTS,
    sessions: Sequence[int] = (1, 2),
    shots_per_session: int = 4,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Download a lightweight CASIA subset hosted in mvjq/IrisRecognition.

    Args:
        target_root: Directory that will contain one subfolder per subject.
        subjects: Numeric subject identifiers (1-108 in CASIA-I).
        sessions: CASIA session ids to attempt to fetch (1 or 2).
        shots_per_session: Number of samples to keep per session (1-10 available).
        overwrite: Re-download files even if they are already present.

    Returns:
        Pandas DataFrame with metadata describing the saved files.
    """

    target_root = Path(target_root)
    _ensure_dir(target_root)
    logging.info("Preparing CASIA subset under %s", target_root)

    records: List[dict] = []
    for subject in subjects:
        person_dir = target_root / f"subject_{subject:03d}"
        _ensure_dir(person_dir)
        padded = f"{subject:03d}"
        for session in sessions:
            for shot in range(1, shots_per_session + 1):
                filename = f"{padded}_{session}_{shot}.jpg"
                url = CASIA_BASE_URL.format(subject=subject, filename=filename)
                destination = person_dir / filename
                if destination.exists() and not overwrite:
                    records.append(
                        {
                            "subject": subject,
                            "session": session,
                            "shot": shot,
                            "path": str(destination),
                            "downloaded": False,
                        }
                    )
                    continue

                response = requests.get(url, timeout=20)
                if response.status_code == 200:
                    destination.write_bytes(response.content)
                    records.append(
                        {
                            "subject": subject,
                            "session": session,
                            "shot": shot,
                            "path": str(destination),
                            "downloaded": True,
                        }
                    )
                    logging.debug("Fetched %s", url)
                else:
                    logging.warning("Missing sample %s (status %s)", url, response.status_code)

    if not records:
        raise RuntimeError("No CASIA samples were downloaded; please check connectivity.")

    df = pd.DataFrame(records)
    df_path = target_root / "metadata.csv"
    df.to_csv(df_path, index=False)
    logging.info("Saved metadata with %d entries to %s", len(df), df_path)
    return df


def _split_indices(
    n_samples: int, val_split: float, test_split: float, seed: int
) -> Tuple[List[int], List[int], List[int]]:
    if not 0 < val_split < 1 or not 0 < test_split < 1:
        raise ValueError("val_split and test_split must be in (0, 1)")
    if val_split + test_split >= 1:
        raise ValueError("val_split + test_split must be < 1")

    indices = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)

    test_count = max(1, int(n_samples * test_split))
    val_count = max(1, int(n_samples * val_split))
    if val_count + test_count >= n_samples:
        val_count = max(1, val_count // 2)
        test_count = max(1, test_count // 2)

    test_idx = indices[:test_count]
    val_idx = indices[test_count : test_count + val_count]
    train_idx = indices[test_count + val_count :]
    if not train_idx:
        raise ValueError("Not enough samples for training set; add more data or lower splits.")
    return train_idx, val_idx, test_idx


def prepare_dataloaders(
    data_root: Path | str,
    batch_size: int = 8,
    image_size: int = 224,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
    augment: bool = True,
    num_workers: int = 0,
) -> Tuple[DatasetSummary, List[str], DataLoader, DataLoader, DataLoader]:
    """Create PyTorch dataloaders with standard train/val/test splits."""

    data_root = Path(data_root)
    if not any(data_root.glob("subject_*")):
        raise FileNotFoundError(
            f"No iris images were found under {data_root}. Did you download the dataset?"
        )

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tfs: List = [
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.RandomRotation(degrees=4),
        transforms.ToTensor(),
        normalize,
    ]
    eval_tfs: List = [
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ]

    base_transform = transforms.Compose(train_tfs if augment else eval_tfs)
    train_dataset_full = datasets.ImageFolder(data_root, transform=base_transform)
    eval_dataset_full = datasets.ImageFolder(data_root, transform=transforms.Compose(eval_tfs))

    train_idx, val_idx, test_idx = _split_indices(
        len(train_dataset_full), val_split=val_split, test_split=test_split, seed=seed
    )

    train_set = Subset(train_dataset_full, train_idx)
    val_set = Subset(eval_dataset_full, val_idx)
    test_set = Subset(eval_dataset_full, test_idx)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    summary = DatasetSummary(
        total_images=len(train_dataset_full),
        subjects=len(train_dataset_full.classes),
        images_per_subject=len(train_dataset_full) / max(len(train_dataset_full.classes), 1),
    )
    return summary, train_dataset_full.classes, train_loader, val_loader, test_loader


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
