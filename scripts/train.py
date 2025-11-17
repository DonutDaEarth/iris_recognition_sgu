"""Command-line entry point for training the iris recognition model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import data_utils, train_utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an iris recognition classifier")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/casia-subset"),
        help="Directory used to store the CASIA subset",
    )
    parser.add_argument(
        "--subjects",
        type=int,
        default=8,
        help="How many CASIA subject folders to download (starting from 1)",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=4,
        help="How many images per session to keep",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_utils.set_global_seed(args.seed)

    subjects = tuple(range(1, args.subjects + 1))
    data_utils.download_casia_subset(
        args.data_dir, subjects=subjects, shots_per_session=args.shots, overwrite=False
    )

    summary, class_names, train_loader, val_loader, test_loader = data_utils.prepare_dataloaders(
        args.data_dir, batch_size=args.batch_size
    )

    model = train_utils.build_model(len(class_names), pretrained=not args.no_pretrained)
    history = train_utils.fit(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
    )

    metrics = train_utils.evaluate_on_test(model, test_loader, class_names)

    print("==== Dataset Summary ====")
    print(summary)
    print("==== Training History (last epoch) ====")
    print(
        json.dumps(
            {
                "epoch": history.epochs[-1],
                "train_loss": history.train_loss[-1],
                "train_acc": history.train_acc[-1],
                "val_loss": history.val_loss[-1],
                "val_acc": history.val_acc[-1],
            },
            indent=2,
        )
    )
    print("==== Test Metrics ====")
    print(json.dumps({"accuracy": metrics["accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
