"""
train_model.py — Retrain risk model from datasets (CSV) or MongoDB contact events.

Usage (from mdr_backend folder):
  python train_model.py
  python train_model.py --dataset data/training_dataset.csv
  python train_model.py --generate-dataset
  python train_model.py --export training_data.csv
  python train_model.py --synthetic   # force in-memory synthetic only
"""

import argparse
import os
import sys

# Ensure backend package imports work when run as script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import create_app
from services.training_data_service import (
    DEFAULT_DATASET_PATH,
    generate_sample_dataset_csv,
)


def main():
    parser = argparse.ArgumentParser(description="Retrain MDR risk model")
    parser.add_argument(
        "--dataset",
        default=None,
        help=f"Train from CSV file (default bundled: {DEFAULT_DATASET_PATH})",
    )
    parser.add_argument(
        "--generate-dataset",
        nargs="?",
        const=DEFAULT_DATASET_PATH,
        default=None,
        metavar="PATH",
        help="Generate a sample CSV dataset then exit (or continue training if used with --dataset)",
    )
    parser.add_argument("--export", help="Export real training CSV from MongoDB to this path")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic training data")
    parser.add_argument("--limit", type=int, default=5000, help="Max contacts to load from MongoDB")
    args = parser.parse_args()

    app = create_app()
    with app.app_context():
        if args.generate_dataset:
            ok, meta = generate_sample_dataset_csv(args.generate_dataset)
            print("Dataset generation:", "OK" if ok else "FAILED")
            for k, v in meta.items():
                print(f"  {k}: {v}")
            if not ok:
                sys.exit(1)

        if args.export:
            from services.training_data_service import export_training_csv

            ok, meta = export_training_csv(args.export, limit=args.limit)
            print("Export:", "OK" if ok else "FAILED")
            print(meta)
            if not ok:
                sys.exit(1)

        from services.risk_service import retrain_model

        dataset_path = None
        use_real_data = not args.synthetic
        if not args.synthetic:
            dataset_path = args.dataset
            project_dataset = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "dataset.csv",
            )
            if dataset_path is None and os.path.isfile(project_dataset):
                dataset_path = project_dataset
                print(f"Using project dataset: {dataset_path}")
            elif dataset_path is None and os.path.isfile(DEFAULT_DATASET_PATH):
                dataset_path = DEFAULT_DATASET_PATH
                print(f"Using bundled dataset: {dataset_path}")

        metrics = retrain_model(
            use_real_data=use_real_data,
            dataset_path=dataset_path if not args.synthetic else None,
        )
        if not metrics:
            print("Training failed.")
            sys.exit(1)

        print("Training complete.")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
