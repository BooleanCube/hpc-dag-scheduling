"""Shared fixtures for the hpcctl test suite.

Two things here are load-bearing. :func:`clean_env` strips every variable the CLI reads, so a
developer's own exported ``AWS_REGION`` cannot make a test pass that would fail in CI -- and it is
what lets the suite assert that dry-run works with *nothing* set. The autouse
chdir keeps generated artifacts inside ``tmp_path`` instead of polluting the repository.

No test in this suite may require network, credentials, ``pcluster``, or ``aws``.
"""

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from hpcctl.config import Settings, load_settings

HPCCTL_VARS: tuple[str, ...] = (
    "HPCCTL_CLUSTER_NAME",
    "HPCCTL_OS",
    "HPCCTL_KEY_NAME",
    "HPCCTL_HEAD_SUBNET_ID",
    "HPCCTL_COMPUTE_SUBNET_ID",
    "HPCCTL_HEAD_INSTANCE_TYPE",
    "HPCCTL_COMPUTE_INSTANCE_TYPE",
    "HPCCTL_QUEUE_NAME",
    "HPCCTL_MIN_NODES",
    "HPCCTL_MAX_NODES",
    "HPCCTL_SHARED_DIR",
    "HPCCTL_SHARED_VOLUME_GB",
    "HPCCTL_BOOTSTRAP_BUCKET",
    "HPCCTL_BOOTSTRAP_PREFIX",
    "HPCCTL_HEAD_NODE_HOST",
    "HPCCTL_SSH_USER",
    "HPCCTL_SSH_KEY_PATH",
    "HPCCTL_ENGINE_BUILD_DIR",
    "HPCCTL_REMOTE_ENGINE_DIR",
    "HPCCTL_REMOTE_DAG_DIR",
    "HPCCTL_ENGINE_BINARY",
    "HPCCTL_NODES",
    "HPCCTL_TIME_LIMIT",
    "HPCCTL_SLURM_BIN",
    "HPCCTL_RUN_DIR",
    "HPCCTL_DRY_RUN",
)
"""Every ``HPCCTL_``-prefixed variable the CLI reads."""

FOREIGN_VARS: tuple[str, ...] = ("AWS_REGION", "AWS_DEFAULT_REGION", "NO_COLOR", "FORCE_COLOR")
"""Non-namespaced variables the CLI also consults.

``FORCE_COLOR`` is rich's, not ours: when a developer's shell exports it, rich emits ANSI
escapes even into captured non-terminal output, and every assertion about rendered text breaks.
"""

ALL_VARS: tuple[str, ...] = (*HPCCTL_VARS, *FOREIGN_VARS)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every variable the CLI reads, for direct calls into the library.

    Args:
        monkeypatch: pytest's environment patcher.
    """
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_aws_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Hide the real ``pcluster``, ``aws`` and ``cmake`` from tool discovery.

    Several ``--execute`` tests expect exit 5, "tool missing". With the tools installed they would
    really call ``pcluster delete-cluster`` or compile the engine, so absence is enforced here
    rather than assumed.

    Only genuine installs are hidden: a resolution under pytest's own temp root is a recording
    stand-in that ``test_live_execution.py`` prepended to PATH, and must keep working.

    Args:
        monkeypatch: pytest's attribute patcher.
        tmp_path_factory: Supplies the session temp root that marks a path as a test fake.
    """
    fake_root = tmp_path_factory.getbasetemp().resolve()
    real_which = shutil.which

    def hidden(cmd: str, *args: Any, **kwargs: Any) -> str | None:
        found = real_which(cmd, *args, **kwargs)
        if (
            found is not None
            and Path(cmd).name in {"pcluster", "aws", "cmake"}
            and not Path(found).resolve().is_relative_to(fake_root)
        ):
            return None
        return found

    monkeypatch.setattr(shutil, "which", hidden)


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each test in a scratch directory so artifacts never touch the repository.

    Args:
        tmp_path: Per-test scratch directory.
        monkeypatch: pytest's chdir helper.
    """
    monkeypatch.chdir(tmp_path)


def blank_env(**overrides: str) -> dict[str, str | None]:
    """Build a CliRunner ``env`` mapping that clears everything, then applies overrides.

    ``CliRunner`` merges ``env`` into the real environment rather than replacing it, and a
    ``None`` value removes a variable. Passing every name explicitly is what makes a CLI test
    independent of the developer's shell.

    Args:
        **overrides: Variables to set for this invocation.

    Returns:
        A mapping suitable for ``CliRunner.invoke(env=...)``.
    """
    env: dict[str, str | None] = dict.fromkeys(ALL_VARS)
    env.update(overrides)
    return env


@pytest.fixture
def runner() -> CliRunner:
    """Return a Typer CLI runner.

    Returns:
        A runner whose ``Result`` keeps stdout and stderr separate.
    """
    return CliRunner()


@pytest.fixture
def settings() -> Settings:
    """Return dry-run settings resolved from an empty environment.

    Returns:
        Settings whose required values are all placeholders.
    """
    return load_settings(live=False)


@pytest.fixture
def workload(tmp_path: Path) -> Path:
    """Write a workload script that honours the contract of ``frontend.emit``.

    What it writes is not a DAG: ``hpcctl`` never looks inside the file, and must not import
    ``frontend``.

    Args:
        tmp_path: Per-test scratch directory.

    Returns:
        Path to the script.
    """
    path = tmp_path / "bench_matmul_001.py"
    path.write_text(
        "import pathlib, sys\npathlib.Path(sys.argv[1]).write_text('a DAG')\n", encoding="utf-8"
    )
    return path


@pytest.fixture
def build_dir(tmp_path: Path) -> Path:
    """Create a non-empty stand-in for a compiled engine build directory.

    Args:
        tmp_path: Per-test scratch directory.

    Returns:
        Path to a directory containing one fake binary.
    """
    target = tmp_path / "build"
    (target / "bin").mkdir(parents=True)
    (target / "bin" / "engine").write_bytes(b"\x7fELF fake binary")
    return target


@pytest.fixture
def wide_console(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pin the terminal width so rendering assertions are reproducible.

    Args:
        monkeypatch: pytest's environment patcher.

    Yields:
        ``None``; the width applies for the duration of the test.
    """
    monkeypatch.setenv("COLUMNS", "80")
    yield
