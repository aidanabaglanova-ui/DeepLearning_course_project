"""Command-line entry point: ``python -m lcc_fas <command>``.

Commands
--------
train     Train (or resume) the models listed in the config and evaluate on test.
evaluate  Re-evaluate saved ``best.pt`` checkpoints without training.
compare   Build the comparison table and plots from finished runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import ARCHITECTURES, Config, load_config
from .data import collect_splits, find_dataset_root, make_loaders, split_counts
from .utils import get_device, save_json, seed_everything

SUMMARY_COLUMNS = [
    "model", "roc_auc", "apcer", "bpcer", "acer", "accuracy", "f1",
    "threshold", "best_epoch", "parameters", "tn", "fp", "fn", "tp",
]  # fmt: skip


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub Markdown table (no extra dependency)."""

    def fmt(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"
        return str(value)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _config_from_args(args: argparse.Namespace) -> Config:
    return load_config(
        args.config,
        data_root=args.data_root,
        results_dir=args.results_dir,
        models=args.models,
        epochs=getattr(args, "epochs", None),
        num_workers=args.num_workers,
    )


def _prepare(cfg: Config):
    seed_everything(cfg.seed, cfg.deterministic)
    root = find_dataset_root(cfg.data_root)
    splits = collect_splits(root)
    counts = split_counts(splits)
    for row in counts:
        print(f"{row['split']:>5}: real={row['real']:>5} spoof={row['spoof']:>5}")
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(counts).to_csv(Path(cfg.results_dir) / "split_counts.csv", index=False)
    loaders = make_loaders(splits, cfg.batch_size, cfg.image_size, cfg.num_workers, cfg.seed)
    return splits, loaders


def cmd_train(args: argparse.Namespace) -> None:
    from .engine import train_one

    cfg = _config_from_args(args)
    splits, loaders = _prepare(cfg)
    device = get_device()
    print("Device:", device, "| config id:", cfg.config_id())
    for name in cfg.models:
        result = train_one(name, cfg, splits, loaders, device, force=args.force)
        print(f"DONE {name}: AUC {result['roc_auc']:.4f} ACER {result['acer']:.4f}")
    cmd_compare(args)


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .engine import evaluate_checkpoint

    cfg = _config_from_args(args)
    splits, loaders = _prepare(cfg)
    device = get_device()
    for name in cfg.models:
        result = evaluate_checkpoint(name, cfg, splits, loaders, device)
        print(f"{name}: AUC {result['roc_auc']:.4f} ACER {result['acer']:.4f}")
    cmd_compare(args)


def cmd_compare(args: argparse.Namespace) -> None:
    from .plots import plot_comparison, plot_model, plot_roc_curves

    cfg = _config_from_args(args)
    results = Path(cfg.results_dir)
    out = Path(args.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    rows, run_dirs = [], []
    for name in cfg.models:
        file = results / name / "test_metrics.json"
        if not file.exists():
            print(f"No results for {name}; skipped")
            continue
        rows.append(pd.read_json(file, typ="series"))
        run_dirs.append(results / name)
        if (results / name / "history.csv").exists():
            plot_model(results / name, out / "plots" / f"{name}_training_and_evaluation.png")
            (out / "logs").mkdir(exist_ok=True)
            pd.read_csv(results / name / "history.csv").to_csv(
                out / "logs" / f"{name}_history.csv", index=False
            )
    if not rows:
        raise SystemExit(f"No finished runs in {results}")
    summary = pd.DataFrame(rows)[SUMMARY_COLUMNS]
    summary.to_csv(out / "metrics.csv", index=False)
    pct = summary.copy()
    for col in ("apcer", "bpcer", "acer", "accuracy"):
        pct[col] = (pct[col] * 100).round(2)
    (out / "metrics.md").write_text(
        markdown_table(
            pct[["model", "roc_auc", "apcer", "bpcer", "acer", "accuracy", "parameters"]]
        )
    )
    plot_comparison(summary, out / "plots")
    plot_roc_curves(run_dirs, out / "plots" / "roc_curves.png")
    save_json(out / "config.json", cfg.to_dict())
    print(pct.to_string(index=False))
    print("Saved results to", out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lcc_fas", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func, text in (
        ("train", cmd_train, "train and evaluate"),
        ("evaluate", cmd_evaluate, "evaluate saved checkpoints"),
        ("compare", cmd_compare, "summarise finished runs"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", default="configs/lcc_fasd.yaml")
        p.add_argument("--data-root", help="override data_root from the config")
        p.add_argument("--results-dir", help="override results_dir (checkpoints and logs)")
        p.add_argument("--models", nargs="+", choices=ARCHITECTURES)
        p.add_argument("--num-workers", type=int)
        p.add_argument("--out", default="results/lcc_fasd", help="folder for tables and plots")
        if name == "train":
            p.add_argument("--epochs", type=int)
            p.add_argument("--force", action="store_true", help="retrain finished runs")
        p.set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
