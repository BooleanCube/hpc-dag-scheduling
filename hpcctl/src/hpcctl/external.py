"""External tool discovery and subprocess execution.

Two rules, both non-negotiable. **Always an argv list, never** ``shell=True`` -- cluster names
and paths come from the environment, and a shell string turns any of them into an injection
vector. **Rendering for display goes through** ``shlex.join`` (via :mod:`hpcctl.console`), so
what dry-run prints is a command the user can actually paste, correctly quoted.

Tools are discovered at call time rather than imported as dependencies: the dry-run path must
work on a machine with neither ``pcluster`` nor ``aws`` installed.
"""

import shutil
import subprocess
from collections.abc import Sequence

from hpcctl import console
from hpcctl.errors import ExternalCommandError, ToolMissingError

INSTALL_HINTS: dict[str, str] = {
    "pcluster": "run 'uv sync' from the repository root (installs aws-parallelcluster)",
    "aws": "See https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html",
    "rsync": "apt-get install -y rsync",
    "ssh": "apt-get install -y openssh-client",
    "scp": "apt-get install -y openssh-client",
}
"""Actionable install hint per tool, surfaced when a live command needs a missing one."""


def require_tools(*names: str) -> dict[str, str]:
    """Resolve several tools at once, reporting all missing ones together.

    Args:
        *names: Executable names to look up.

    Returns:
        A mapping of name to absolute path.

    Raises:
        ToolMissingError: If any tool is missing. Names every missing tool in one message.
    """
    found: dict[str, str] = {}
    absent: list[str] = []
    for name in names:
        path = shutil.which(name)
        if path is None:
            absent.append(name)
        else:
            found[name] = path
    if absent:
        hints = "; ".join(f"{name}: {INSTALL_HINTS.get(name, 'install it')}" for name in absent)
        raise ToolMissingError(
            f"required tool(s) not on PATH: {', '.join(absent)}",
            hint=hints,
        )
    return found


def run(
    argv: Sequence[str],
    *,
    check: bool = True,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute an external command.

    Args:
        argv: Command as an argument vector. Never a shell string.
        check: Raise ExternalCommandError (exit 6) on a non-zero return code.
        capture: Capture stdout/stderr rather than streaming to the terminal.

    Returns:
        The completed process.

    Raises:
        ExternalCommandError: If the command fails and ``check`` is set.
        ToolMissingError: If the executable disappeared between discovery and execution.
    """
    try:
        completed = subprocess.run(  # noqa: S603 - argv list, never shell=True
            list(argv),
            check=False,
            capture_output=capture,
            text=True,
        )
    except FileNotFoundError as exc:
        raise ToolMissingError(
            f"command not found: {argv[0]!r}",
            hint=INSTALL_HINTS.get(str(argv[0]), "Install it and re-run."),
        ) from exc

    if check and completed.returncode != 0:
        # pcluster reports validation failures as JSON on stdout, so fall back to it.
        raise ExternalCommandError(
            f"command failed with exit status {completed.returncode}: "
            f"{console.format_command(argv)}",
            returncode=completed.returncode,
            stderr=(completed.stderr or "").strip() or (completed.stdout or "").strip(),
        )
    return completed
