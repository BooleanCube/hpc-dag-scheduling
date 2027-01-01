"""Tests for tool discovery and the subprocess wrapper.

Two invariants matter more than the rest: commands are always an argv list (never a shell
string, because cluster names and paths come from the environment), and anything displayed goes
through ``shlex.join`` so a printed command is one the user can actually paste.
"""

import ast
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

from hpcctl import external
from hpcctl.console import format_command
from hpcctl.errors import ExternalCommandError, ToolMissingError
from hpcctl.external import TIMED_OUT, require_tools, run


@pytest.fixture
def fake_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a directory on PATH for stand-in executables.

    Args:
        tmp_path: Scratch directory.
        monkeypatch: pytest's environment patcher.

    Returns:
        The directory, already prepended to PATH.
    """
    target = tmp_path / "fakebin"
    target.mkdir()
    monkeypatch.setenv("PATH", f"{target}:{os.environ['PATH']}")
    return target


def install(directory: Path, name: str, body: str) -> Path:
    """Write an executable stand-in for a tool.

    Args:
        directory: Directory on PATH.
        name: Executable name.
        body: Shell body, without the shebang.

    Returns:
        The created path.
    """
    path = directory / name
    path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path


class TestDiscovery:
    def test_a_missing_tool_exits_five_with_an_actionable_hint(self) -> None:
        with pytest.raises(ToolMissingError, match="not on PATH") as excinfo:
            require_tools("pcluster")
        assert int(excinfo.value.code) == 5
        assert excinfo.value.hint is not None
        assert "aws-parallelcluster" in excinfo.value.hint

    def test_require_tools_reports_every_missing_tool(self) -> None:
        with pytest.raises(ToolMissingError) as excinfo:
            require_tools("pcluster", "aws")
        assert "pcluster" in excinfo.value.message
        assert "aws" in excinfo.value.message

    def test_require_tools_accepts_tools_that_are_present(self, fake_bin: Path) -> None:
        install(fake_bin, "toola", "exit 0")
        install(fake_bin, "toolb", "exit 0")
        require_tools("toola", "toolb")


class TestRun:
    def test_executes(self, tmp_path: Path) -> None:
        marker = tmp_path / "touched"
        run(["touch", str(marker)])
        assert marker.exists()

    def test_captures_stdout(self) -> None:
        result = run(["echo", "hello"])
        assert result.stdout.strip() == "hello"

    def test_non_zero_raises_by_default(self, fake_bin: Path) -> None:
        install(fake_bin, "failing", "exit 3")
        with pytest.raises(ExternalCommandError) as excinfo:
            run(["failing"])
        assert excinfo.value.returncode == 3

    def test_failure_exit_code_is_six(self, fake_bin: Path) -> None:
        install(fake_bin, "failing", "exit 1")
        with pytest.raises(ExternalCommandError) as excinfo:
            run(["failing"])
        assert int(excinfo.value.code) == 6

    def test_check_false_tolerates_failure(self, fake_bin: Path) -> None:
        install(fake_bin, "failing", "exit 7")
        result = run(["failing"], check=False)
        assert result.returncode == 7

    def test_stderr_is_carried_on_the_error(self, fake_bin: Path) -> None:
        install(fake_bin, "noisy", "echo 'went wrong' >&2; exit 1")
        with pytest.raises(ExternalCommandError) as excinfo:
            run(["noisy"])
        assert "went wrong" in excinfo.value.stderr

    def test_stdout_is_carried_when_stderr_is_empty(self, fake_bin: Path) -> None:
        """Pcluster reports validation failures as JSON on stdout."""
        install(fake_bin, "stdout-failer", "echo 'Invalid cluster configuration.'; exit 1")
        with pytest.raises(ExternalCommandError) as excinfo:
            run(["stdout-failer"])
        assert "Invalid cluster configuration." in excinfo.value.stderr

    def test_missing_executable_becomes_tool_missing(self) -> None:
        """Exit 5, not a raw FileNotFoundError traceback."""
        with pytest.raises(ToolMissingError):
            run(["definitely-not-a-tool"])

    def test_never_uses_a_shell(self) -> None:
        """A shell string would turn any env-derived path into an injection vector.

        Checked against the AST rather than the text: the module docstring names ``shell=True``
        precisely to explain why it is never used, and a substring search cannot tell the two
        apart.
        """
        package = Path(__file__).resolve().parents[1] / "src" / "hpcctl"
        for module in package.rglob("*.py"):
            tree = ast.parse(module.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    names = {kw.arg for kw in node.keywords}
                    assert "shell" not in names, f"{module.name} passes shell= to a call"

    def test_argv_elements_are_not_word_split(self, tmp_path: Path) -> None:
        spaced = tmp_path / "a directory with spaces"
        spaced.mkdir()
        target = spaced / "file"
        run(["touch", str(target)])
        assert target.exists()


class TestQuoting:
    def test_paths_with_spaces_are_quoted(self) -> None:
        """A hand-rolled ' '.join looks right and breaks on the first spaced path."""
        rendered = format_command(["cp", "/tmp/a b/c", "/dest"])
        assert "'/tmp/a b/c'" in rendered

    def test_rendered_command_round_trips_through_the_shell(self, tmp_path: Path) -> None:
        target = tmp_path / "spaced dir"
        target.mkdir()
        rendered = format_command(["ls", "-d", str(target)])
        completed = subprocess.run(
            ["bash", "-c", rendered], capture_output=True, text=True, check=False
        )
        assert completed.returncode == 0
        assert str(target) in completed.stdout

    def test_simple_commands_are_left_unquoted(self) -> None:
        assert format_command(["ls", "-la"]) == "ls -la"


class TestTimeLimit:
    def test_a_command_that_hangs_is_stopped(self) -> None:
        began = time.monotonic()
        with pytest.raises(ExternalCommandError, match="did not finish within") as excinfo:
            run(["sleep", "60"], limit=0.2)
        assert excinfo.value.returncode == TIMED_OUT
        assert time.monotonic() - began < 10

    def test_what_it_printed_before_is_kept(self, fake_bin: Path) -> None:
        """A job ID printed just before the connection hangs must not be lost."""
        install(fake_bin, "hanging", "echo 'Submitted batch job 9'; exec sleep 60")
        completed = run(["hanging"], check=False, limit=0.5)
        assert completed.returncode == TIMED_OUT
        assert "batch job 9" in completed.stdout

    def test_one_that_ignores_the_request_is_killed(
        self, fake_bin: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(external, "_GRACE", 0.2)
        install(fake_bin, "stubborn", "trap '' TERM; echo started; while :; do sleep 0.1; done")
        completed = run(["stubborn"], check=False, limit=0.5)
        assert completed.returncode == TIMED_OUT
        assert completed.stdout == "started\n"

    def test_time_asleep_counts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After an hour of sleep the clock jumps, and only the real clock shows it."""
        clock = iter([0.0])
        monkeypatch.setattr(external, "_POLL", 0.1)
        monkeypatch.setattr(time, "time", lambda: next(clock, 3600.0))
        began = time.monotonic()
        assert run(["sleep", "60"], check=False, limit=300).returncode == TIMED_OUT
        assert time.monotonic() - began < 10
