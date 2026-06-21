"""
    Author - Fanueal Gessese
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the src/ layout importable without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fraud_detection.config import (  # noqa: E402
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    REPORTS_DIR,
)
from fraud_detection.evaluate import format_report  # noqa: E402
from fraud_detection.predict import FraudModel, score_file  # noqa: E402
from fraud_detection.train import save_artifacts, train_model  # noqa: E402


def cmd_train(args: argparse.Namespace) -> int:
    """Run the `train` subcommand: train, report, save, and optionally plot."""
    data_path = Path(args.data) if args.data else (
        DEFAULT_DATA_PATH if DEFAULT_DATA_PATH.exists() else None
    )

    print("Training fraud detector...")
    artifacts, result, is_real = train_model(
        data_path=data_path,
        model=args.model,
        test_size=args.test_size,
        target_precision=args.target_precision,
        seed=args.seed,
        n_samples=args.n_samples,
        fraud_rate=args.fraud_rate,
    )

    source = f"real dataset ({data_path})" if is_real else "synthetic data"
    print(f"Data source : {source}")
    print(f"Model       : {artifacts.model_type}")
    print()
    print(format_report(result, title="Held-out test set"))

    out_path = save_artifacts(artifacts, Path(args.out))
    print(f"\nSaved model -> {out_path}")

    if args.plots:
        from fraud_detection.data import load_or_synthesize, split_xy
        from fraud_detection.plots import save_curves
        from sklearn.model_selection import train_test_split

        df, _ = load_or_synthesize(
            data_path, n_samples=args.n_samples, fraud_rate=args.fraud_rate, seed=args.seed
        )
        X, y = split_xy(df)
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=args.test_size, stratify=y, random_state=args.seed
        )
        scores = artifacts.pipeline.predict_proba(X_test)[:, 1]
        paths = save_curves(y_test.to_numpy(), scores, REPORTS_DIR)
        print("Saved plots -> " + ", ".join(str(p) for p in paths))

    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Run the `predict` subcommand: score a CSV and print or write the results."""
    scored = score_file(args.model, args.input, args.output)
    n_flagged = int(scored["is_fraud"].sum())
    print(f"Scored {len(scored):,} transactions; flagged {n_flagged:,} as fraud.")
    if args.output:
        print(f"Wrote results -> {args.output}")
    else:
        cols = ["fraud_probability", "is_fraud"]
        print(scored[cols].head(20).to_string())
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """Run the `info` subcommand: print metadata for a saved model."""
    model = FraudModel.load(args.model)
    print(f"Model type   : {model.model_type}")
    print(f"Trained at   : {model.trained_at}")
    print(f"Real data    : {model.is_real_data}")
    print(f"Threshold    : {model.threshold:.4f}")
    print(f"Features     : {len(model.feature_columns)} columns")
    print("Test metrics :")
    for k, v in model.metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse CLI with the train, predict, and info subcommands."""
    parser = argparse.ArgumentParser(
        prog="fraud-detector",
        description="Train and serve a credit card fraud detection model.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train and evaluate a model.")
    p_train.add_argument("--data", help="Path to a creditcard.csv dataset.")
    p_train.add_argument(
        "--model", choices=["random_forest", "logistic"], default="random_forest"
    )
    p_train.add_argument("--out", default=str(DEFAULT_MODEL_PATH), help="Where to save the model.")
    p_train.add_argument("--test-size", type=float, default=0.25)
    p_train.add_argument(
        "--target-precision",
        type=float,
        default=None,
        help="Tune the threshold to this precision floor (else maximise F1).",
    )
    p_train.add_argument("--plots", action="store_true", help="Save ROC/PR curves.")
    p_train.add_argument("--n-samples", type=int, default=60_000, help="Synthetic dataset size.")
    p_train.add_argument("--fraud-rate", type=float, default=0.004, help="Synthetic fraud rate.")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="Score a CSV of transactions.")
    p_pred.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    p_pred.add_argument("--input", required=True, help="CSV of transactions to score.")
    p_pred.add_argument("--output", default=None, help="Where to write scored CSV.")
    p_pred.set_defaults(func=cmd_predict)

    p_info = sub.add_parser("info", help="Show metadata for a saved model.")
    p_info.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    p_info.set_defaults(func=cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the selected subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
