"""Command lines that reach the head node over SSH.

Every connection shares :func:`ssh_options`, so the identity and the host-key policy are stated
once. ``accept-new`` pins the host key after the first contact: it does not prompt on a new cluster,
and still detects a host that is replaced later. Never use ``no``.
"""

import shlex
from pathlib import Path

from hpcctl.config import Settings

TIMEOUTS = ("ConnectTimeout=15", "ServerAliveInterval=15", "ServerAliveCountMax=4")
"""Give up after 15 seconds without a connection, or a minute without a reply on an open one.

By default ``ssh`` can wait for hours on a connection that has silently died.
"""

SSH_FAILED = 255
"""Exit status of ``ssh`` and ``scp`` when the connection fails.

Other values mean that the connection worked and the remote command, or the copy, did not.
"""


def ssh_options(settings: Settings) -> list[str]:
    """Return the options that ``ssh`` and ``scp`` share.

    Args:
        settings: Settings with the path of the private key. Only the path is used or printed.

    Returns:
        Identity and host-key options.
    """
    options = ["StrictHostKeyChecking=accept-new", *TIMEOUTS]
    return ["-i", settings.ssh_key_path, *(part for option in options for part in ("-o", option))]


def _address(settings: Settings, path: str) -> str:
    """Return a path on the head node in the form ``scp`` and ``rsync`` use.

    Args:
        settings: Settings with the login user and host.
        path: Absolute remote path.

    Returns:
        ``user@host:path``.
    """
    return f"{settings.ssh_user}@{settings.head_node_host}:{path}"


def ssh_argv(settings: Settings, command: str) -> list[str]:
    """Build an ``ssh`` command that runs something on the head node.

    Args:
        settings: Settings with the SSH identity and host.
        command: Command for the remote shell.

    Returns:
        The argument vector.
    """
    host = f"{settings.ssh_user}@{settings.head_node_host}"
    return ["ssh", *ssh_options(settings), host, command]


def scp_to_argv(settings: Settings, local: Path, remote: str) -> list[str]:
    """Build an ``scp`` command that copies a file to the head node.

    Args:
        settings: Settings with the SSH identity and host.
        local: Local file.
        remote: Remote destination.

    Returns:
        The argument vector.
    """
    return ["scp", *ssh_options(settings), str(local), _address(settings, remote)]


def scp_from_argv(
    settings: Settings, remote: str, local: Path, *, recursive: bool = False
) -> list[str]:
    """Build an ``scp`` command that copies files from the head node.

    Args:
        settings: Settings with the SSH identity and host.
        remote: Remote path. It may be a glob, which the remote side expands.
        local: Local destination directory.
        recursive: Copy directories too.

    Returns:
        The argument vector.
    """
    flags = ["-r"] if recursive else []
    return ["scp", *ssh_options(settings), *flags, _address(settings, remote), str(local)]


def rsync_argv(settings: Settings, local: Path, remote: str) -> list[str]:
    """Build an ``rsync`` command that makes a remote directory equal to a local one.

    ``rsync`` splits the value of ``-e`` into words itself, so the value is shell-quoted: a key path
    with a space would otherwise become two arguments. ``--mkpath`` creates missing parents, because
    the shared volume of a new cluster is empty. It needs rsync 3.2.3 or later on both ends.

    Args:
        settings: Settings with the SSH identity and host.
        local: Local directory.
        remote: Remote directory. Files in it that are not in ``local`` are deleted.

    Returns:
        The argument vector.
    """
    transport = shlex.join(["ssh", *ssh_options(settings)])
    return [
        "rsync",
        "-avz",
        "--delete",
        "--mkpath",
        "-e",
        transport,
        f"{local.as_posix()}/",
        f"{_address(settings, remote)}/",
    ]
