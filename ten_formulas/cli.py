"""Command line interface: ``python -m ten_formulas``."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from ten_formulas.animations import ANIMATIONS
from ten_formulas.config import DEFAULT_ASSETS_DIR, DEFAULT_DPI, RunConfig
from ten_formulas.demos import DEMOS
from ten_formulas.plotting import apply_plot_style


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Define and read the command line options."""
    parser = argparse.ArgumentParser(
        prog="python -m ten_formulas",
        description="Ten machine learning formulas, from scratch in NumPy.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(DEMOS),
        metavar="DEMO",
        help=f"run only these demos: {', '.join(DEMOS)}",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help=f"also create the GIFs ({', '.join(ANIMATIONS)})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ASSETS_DIR,
        help=f"folder for the images (default: {DEFAULT_ASSETS_DIR}/)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"resolution of the figures (default: {DEFAULT_DPI})",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the demos and exit"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Create the output folder and run the selected demos in order."""
    args = parse_args(argv)
    if args.list:
        for name, demo in DEMOS.items():
            print(f"{name:<12}{(demo.__doc__ or '').strip()}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = RunConfig(output_dir=args.output_dir, dpi=args.dpi)
    apply_plot_style()

    selected = [name for name in DEMOS if not args.only or name in args.only]
    for position, name in enumerate(selected, start=1):
        started = time.perf_counter()
        metrics = DEMOS[name](config)
        elapsed = time.perf_counter() - started
        print(f"[{position}/{len(selected)}] {name} ({elapsed:.1f} s)")
        for label, value in metrics.items():
            print(f"      {label}: {value:.4g}")

    if args.animate:
        for name, animate in ANIMATIONS.items():
            if name in selected:
                print(f"[gif] {animate(config).name}")
    print(f"\nImages saved in {args.output_dir}")
