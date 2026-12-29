#!/usr/bin/env python3
"""Offline benchmark gate verifying MVP seed & config contract invariants."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    seeds_dir = REPO_ROOT / "configs" / "seeds"
    seed_files = sorted(seeds_dir.glob("*.yaml"))
    assert len(seed_files) >= 2, "Expected at least 2 MVP seed configuration files"
    total_seeds = 0
    for sf in seed_files:
        data = yaml.safe_load(sf.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        total_seeds += len(data.get("seeds", []))
    assert total_seeds >= 40
    print(f"[Benchmark] Verified {len(seed_files)} MVP seed packs ({total_seeds} canonical seeds).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
