"""Tests that the guide's examples run and that it covers every public name."""

import contextlib
import io
import re
import sys
from pathlib import Path
from typing import Any

import pytest

import frontend

GUIDE = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")


def test_examples_run_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["example.py"])
    names: dict[str, Any] = {"__name__": "example"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        for number, block in enumerate(re.findall(r"```python\n(.*?)```", GUIDE, re.DOTALL)):
            exec(compile(block, f"example {number}", "exec"), names)
    assert "(250, 10)" in printed.getvalue()
    assert "signal/rolling_mean\n" in printed.getvalue()
    assert len(names["graph"].nodes()) > 100


@pytest.mark.parametrize("name", [n for n in frontend.__all__ if n != "SCHEMA_VERSION"])
def test_every_public_name_is_documented(name: str) -> None:
    assert re.search(rf"`[^`\n]*\b{name}\b", GUIDE)
