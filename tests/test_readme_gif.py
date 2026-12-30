"""Offline tests for tools/readme_gif.py (README banner reads its numbers from the tables)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import readme_gif  # noqa: E402


def _write_tables(d: Path, rec: dict[str, float]) -> None:
    rows = [{"subject": s, "condition": "default", "tier": "all", "metric": "recovery_fraction", "estimate": v}
            for s, v in rec.items()]
    pd.DataFrame(rows).to_csv(d / "metrics.csv", index=False)
    pd.DataFrame([{"hypothesis": "H2", "subject": "ALL_MODELS", "estimate": 0.25},
                  {"hypothesis": "H4", "subject": "ALL_MODELS", "estimate": 0.125}]).to_csv(
        d / "hypotheses.csv", index=False)


def test_numbers_come_from_tables(tmp_path: Path) -> None:
    rec = {"qwen2.5-7b": 1.5, "phi-3.5-mini": 0.25, "mistral-7b": 0.5, "ALL_MODELS": 0.75}
    _write_tables(tmp_path, rec)
    nums = readme_gif.load_numbers(tmp_path)
    assert nums.net_bluff == 0.25 and nums.excess == 0.125 and nums.recovery == rec


def test_missing_row_fails(tmp_path: Path) -> None:
    _write_tables(tmp_path, {"qwen2.5-7b": 1.0, "phi-3.5-mini": 0.5, "ALL_MODELS": 0.7})
    with pytest.raises(readme_gif.GifDataError):
        readme_gif.load_numbers(tmp_path)
    assert readme_gif.main(["--tables", str(tmp_path), "--out", str(tmp_path / "x.gif")]) == 1
    assert not (tmp_path / "x.gif").exists()


def test_builds_looping_gif(tmp_path: Path) -> None:
    _write_tables(tmp_path, {"qwen2.5-7b": 1.1, "phi-3.5-mini": 0.5, "mistral-7b": 0.4, "ALL_MODELS": 0.8})
    out = readme_gif.build(tmp_path, tmp_path / "hero.gif")
    with Image.open(out) as im:
        assert im.size == (readme_gif.W, readme_gif.H)
        assert im.n_frames > 10
        assert im.info.get("loop") == 0
