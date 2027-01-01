"""External tool discovery and subprocess execution.

Two rules, both non-negotiable. **Always an argv list, never** ``shell=True`` -- cluster names
and paths come from the environment, and a shell string turns any of them into an injection
vector. **Rendering for display goes through** ``shlex.join`` (via :mod:`hpcctl.console`), so
what dry-run prints is a command the user can actually paste, correctly quoted.

Tools are discovered at call time rather than imported as dependencies: the dry-run path must
work on a machine with neither ``pcluster`` nor ``aws`` installed.

Every command has a time limit, so that nothing hangs for ever.
"""

import shutil
import subprocess
import time
from collections.abc import Sequence
from typing import Final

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


COMMAND_LIMIT: Final = 5 * 60.0
"""Seconds an ordinary command may take. They normally take a few.

``submit`` runs at most six commands, so it can never take longer than half an hour.
"""

TRANSFER_LIMIT: Final = 30 * 60.0
"""Seconds allowed for cluster creation requests, builds, and transfers of any size."""

TIMED_OUT: Final = 124
"""Exit status reported for a command that was stopped, as the ``timeout`` utility does."""

_POLL: Final = 1.0
_GRACE: Final = 5.0
"""Seconds between looks at the clock, and for a command to exit once it is told to."""


def require_tools(*names: str) -> None:
    """Check that tools are installed, reporting all missing ones together.

    Args:
        *names: Executable names to look up.

    Raises:
        ToolMissingError: If any tool is missing. Names every missing tool in one message.
    """
    absent = [name for name in names if shutil.which(name) is None]
    if absent:
        hints = "; ".join(f"{name}: {INSTALL_HINTS.get(name, 'install it')}" for name in absent)
        raise ToolMissingError(
            f"required tool(s) not on PATH: {', '.join(absent)}",
            hint=hints,
        )


def run(
    argv: Sequence[str],
    *,
    check: bool = True,
    capture: bool = True,
    limit: float = COMMAND_LIMIT,
) -> subprocess.CompletedProcess[str]:
    """Execute an external command.

    Args:
        argv: Command as an argument vector. Never a shell string.
        check: Raise ExternalCommandError (exit 6) on a non-zero return code.
        capture: Capture stdout/stderr rather than streaming to the terminal.
        limit: Seconds after which the command is stopped, which counts as a failure.

    Returns:
        The completed process. Its status is :data:`TIMED_OUT` if it was stopped.

    Raises:
        ExternalCommandError: If the command fails or is stopped, and ``check`` is set.
        ToolMissingError: If the executable disappeared between discovery and execution.
    """
    try:
        completed = _run_with_limit(list(argv), capture=capture, limit=limit)
    except FileNotFoundError as exc:
        raise ToolMissingError(
            f"command not found: {argv[0]!r}",
            hint=INSTALL_HINTS.get(str(argv[0]), "Install it and re-run."),
        ) from exc

    if check and completed.returncode != 0:
        # pcluster reports validation failures as JSON on stdout, so fall back to it.
        what = (
            f"command was stopped because it did not finish within {limit / 60:g} minutes"
            if completed.returncode == TIMED_OUT
            else f"command failed with exit status {completed.returncode}"
        )
        raise ExternalCommandError(
            f"{what}: {console.format_command(argv)}",
            returncode=completed.returncode,
            stderr=(completed.stderr or "").strip() or (completed.stdout or "").strip(),
        )
    return completed


def _run_with_limit(
    argv: list[str], *, capture: bool, limit: float
) -> subprocess.CompletedProcess[str]:
    """Run a command, stopping it once its time is up.

    The limit is measured on the real clock. ``subprocess`` measures its own timeout on a clock that
    stands still while the computer sleeps, so a command caught by sleep could outlive it by hours.

    Args:
        argv: Command as an argument vector.
        capture: Whether to capture the output.
        limit: Seconds the command may take.

    Returns:
        The completed process, with whatever it printed before it ended or was stopped.
    """
    pipe = subprocess.PIPE if capture else None
    deadline = time.time() + limit
    with subprocess.Popen(argv, stdout=pipe, stderr=pipe, text=True) as process:  # noqa: S603
        try:
            while True:
                try:
                    out, err = process.communicate(timeout=min(_POLL, limit))
                    return subprocess.CompletedProcess(argv, process.returncode, out, err)
                except subprocess.TimeoutExpired:
                    if time.time() >= deadline:
                        break
            # Ask first: scp then also stops the ssh process it started.
            process.terminate()
            try:
                out, err = process.communicate(timeout=_GRACE)
            except subprocess.TimeoutExpired as stuck:
                process.kill()
                out, err = _text(stuck.stdout), _text(stuck.stderr)
        except BaseException:
            process.kill()
            raise
    return subprocess.CompletedProcess(argv, TIMED_OUT, out, err)


def _text(output: str | bytes | None) -> str:
    """Return partial output as text. ``subprocess`` reports it as bytes even in text mode.

    Args:
        output: Output collected so far, if any.

    Returns:
        The text.
    """
    return output.decode(errors="replace") if isinstance(output, bytes) else output or ""
