"""Single entry point: ``python -m experiment <command>``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config file")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a dotted config key, e.g. --set training.device=cpu",
    )


def _overrides(pairs: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects KEY=VALUE, got {pair!r}")
        key, value = pair.split("=", 1)
        overrides[key.strip()] = value.strip()
    return overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="experiment", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="validate the official splits and write the target table")
    _add_common(prepare)
    prepare.add_argument("--data-dir", type=Path, help="directory holding MaSaC_{train,val,test}_erc.json")
    prepare.add_argument("--strict-hashes", action="store_true", help="fail if a file's SHA-256 differs")

    train = sub.add_parser("train", help="fine-tune the encoder and eight-class head")
    _add_common(train)
    train.add_argument("--pilot", action="store_true", help="few dialogues and batches, one seed")
    train.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    train.add_argument("--conditions", nargs="+", help="subset of conditions to run")
    train.add_argument("--seeds", nargs="+", type=int)
    train.add_argument("--resume", action="store_true", help="continue each run from its last epoch")

    adjust = sub.add_parser("adjust", help="inference-time logit adjustment on the saved checkpoints")
    _add_common(adjust)
    adjust.add_argument("--models-dir", type=Path, help="directory with <condition>_s<seed>.pt")
    adjust.add_argument("--out-dir", type=Path)
    adjust.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])

    evaluate = sub.add_parser("evaluate", help="build comparison tables from saved predictions")
    _add_common(evaluate)
    evaluate.add_argument("--pilot", action="store_true", help="evaluate the smoke-test subset")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config, _overrides(args.set))

    if args.command == "prepare":
        from .prepare import run_prepare

        run_prepare(
            config,
            data_dir_override=args.data_dir,
            strict_hashes=args.strict_hashes,
        )
        return 0

    if args.command == "adjust":
        from .logit_adjustment import run_adjustment

        run_adjustment(
            config,
            models_dir=args.models_dir,
            out_dir=args.out_dir,
            device=args.device,
        )
        return 0

    if args.command == "train":
        from .train import run_training

        summaries = run_training(
            config,
            conditions=args.conditions,
            seeds=args.seeds,
            pilot=args.pilot,
            resume=args.resume,
            device=args.device,
        )
        failed = [summary for summary in summaries if summary.get("error")]
        return 1 if failed else 0

    from .evaluate import evaluate
    evaluate(config, pilot=args.pilot)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
