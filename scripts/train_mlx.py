#!/usr/bin/env python3
"""Standalone Apple Silicon `mlx-lm` LoRA trainer invoked by `kshard compile-lora`."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="kshard standalone MLX LoRA trainer")
    parser.add_argument("--config", required=True, type=Path, help="Path to mlx_lora_config.yaml")
    args = parser.parse_args()

    res = subprocess.run(
        [sys.executable, "-m", "mlx_lm.lora", "--config", str(args.config)],
        check=False,
    )
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
