"""Tests for the command lines that reach the head node: identity, host-key policy and quoting."""

import dataclasses
import shlex
from pathlib import Path

import pytest

from hpcctl.config import Settings
from hpcctl.remote import rsync_argv, scp_from_argv, scp_to_argv, ssh_argv


@pytest.fixture
def remote(settings: Settings) -> Settings:
    """Return settings that name a head node and a key whose path has a space.

    Args:
        settings: Dry-run settings.

    Returns:
        The changed settings.
    """
    return dataclasses.replace(
        settings, ssh_user="u", head_node_host="h", ssh_key_path="/home/my user/id_rsa"
    )


def test_every_command_shares_the_identity_and_host_key_policy(remote: Settings) -> None:
    for argv in (
        ssh_argv(remote, "true"),
        scp_to_argv(remote, Path("/l"), "/r"),
        scp_from_argv(remote, "/r", Path("/l")),
        shlex.split(rsync_argv(remote, Path("/l"), "/r")[5]),
    ):
        assert argv[1:5] == [
            "-i",
            "/home/my user/id_rsa",
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
        assert "StrictHostKeyChecking=no" not in argv
        assert {"ConnectTimeout=15", "ServerAliveInterval=15", "ServerAliveCountMax=4"} <= set(argv)
        assert "UserKnownHostsFile" not in " ".join(argv)


def test_ssh_passes_the_remote_command_as_one_argument(remote: Settings) -> None:
    assert ssh_argv(remote, "squeue --long")[-2:] == ["u@h", "squeue --long"]


def test_scp_in_both_directions(remote: Settings) -> None:
    assert scp_to_argv(remote, Path("/l"), "/r")[-2:] == ["/l", "u@h:/r"]
    assert scp_from_argv(remote, "/r/*.out", Path("/l"))[-2:] == ["u@h:/r/*.out", "/l"]
    assert "-r" not in scp_from_argv(remote, "/r", Path("/l"))
    assert "-r" in scp_from_argv(remote, "/r", Path("/l"), recursive=True)


def test_rsync_replaces_the_contents_of_a_directory(remote: Settings) -> None:
    argv = rsync_argv(remote, Path("/build/bin"), "/shared/engine/bin")
    assert argv[-2:] == ["/build/bin/", "u@h:/shared/engine/bin/"]
    assert {"--delete", "--mkpath"} <= set(argv)


def test_rsync_transport_quotes_only_what_needs_it(remote: Settings) -> None:
    """Rsync splits the transport itself, so an unquoted space would tear the key path in two."""
    assert "'/home/my user/id_rsa'" in rsync_argv(remote, Path("/l"), "/r")[5]
    plain = dataclasses.replace(remote, ssh_key_path="/k")
    assert rsync_argv(plain, Path("/l"), "/r")[5].startswith("ssh -i /k -o StrictHostKey")


def test_the_key_is_never_read(remote: Settings, tmp_path: Path) -> None:
    key = tmp_path / "id_rsa"
    key.write_text("SECRET", encoding="utf-8")
    argv = ssh_argv(dataclasses.replace(remote, ssh_key_path=str(key)), "true")
    assert str(key) in argv
    assert "SECRET" not in " ".join(argv)
