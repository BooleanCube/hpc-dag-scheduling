"""Environment-variable contract and resolved settings.

This module owns *all* environment access. No other module reads ``os.environ`` -- that is what
makes the resolved configuration of an invocation a single testable value rather than something
scattered across five commands.

Missing required variables behave differently by mode, and the asymmetry is deliberate:

* **Dry-run** substitutes ``<<<UNSET:HPCCTL_KEY_NAME>>>``, records it, warns, and continues.
  Printing a config must work without an AWS account.
* **Live** fails before the first API call, listing every missing variable at once. A live run
  that discovers a missing variable halfway through has already created billable resources.

The placeholder format earns its ugliness: ``<<<UNSET:NAME>>>`` is a legal YAML scalar, so
generated config still parses and the "YAML parses" test stays meaningful, but no AWS API would
ever accept it, so a placeholder can never be mistaken for a real value or silently work.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from hpcctl.errors import InvalidConfigError, MissingConfigError

PLACEHOLDER_FORMAT: Final[str] = "<<<UNSET:{name}>>>"
"""Substituted for a required variable that was unset during a dry-run."""

REMOTE_PATH_PATTERN: Final = re.compile(r"/[A-Za-z0-9_./-]*")
"""Paths on the cluster. They become part of commands for a remote shell."""

SSH_USER_PATTERN: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
"""Login names. One that starts with ``-`` would be read as an option of ``ssh``."""

TIME_LIMIT_PATTERN: Final = re.compile(r"[0-9]+([:-][0-9]+)*")
"""Slurm's forms of a time limit, such as ``30``, ``00:30:00`` and ``1-12``."""

REQUIRED_TO_CREATE: Final[frozenset[str]] = frozenset(
    {
        "AWS_REGION",
        "HPCCTL_KEY_NAME",
        "HPCCTL_HEAD_SUBNET_ID",
        "HPCCTL_BOOTSTRAP_BUCKET",
    }
)
"""Variables needed to create a cluster."""

REQUIRED_TO_USE: Final[frozenset[str]] = frozenset({"AWS_REGION"})
"""Variables needed to work with an existing cluster.

``HPCCTL_HEAD_NODE_HOST`` is not one of them. The address changes with every new cluster, so a stale
value is worse than none, and :func:`hpcctl.discovery.resolve_head_node` can ask for it.
"""


def placeholder(name: str) -> str:
    """Render the placeholder standing in for an unset variable.

    Args:
        name: Environment variable name.

    Returns:
        For example ``"<<<UNSET:AWS_REGION>>>"``.
    """
    return PLACEHOLDER_FORMAT.format(name=name)


def is_placeholder(value: str) -> bool:
    """Report whether a resolved value is a substituted placeholder.

    Args:
        value: A resolved settings value.

    Returns:
        ``True`` if the value was substituted for an unset variable.
    """
    return value.startswith("<<<UNSET:") and value.endswith(">>>")


def dry_run_forced() -> bool:
    """Report whether ``HPCCTL_DRY_RUN`` is set to a non-empty value.

    Returns:
        ``True`` when live execution must be refused regardless of ``--execute``.
    """
    return bool(os.environ.get("HPCCTL_DRY_RUN", ""))


def color_disabled() -> bool:
    """Report whether the conventional ``NO_COLOR`` variable is set.

    Returns:
        ``True`` when colour output should be suppressed.
    """
    return bool(os.environ.get("NO_COLOR", ""))


def _in_repository(path: str) -> Path:
    """Locate a file of this repository by walking up from this module.

    The working directory plays no part, so commands behave the same wherever they are run.

    Args:
        path: Path relative to the repository root.

    Returns:
        The absolute path, or ``path`` itself when there is no such file, so that the error that
        follows names something recognisable.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / path).is_file():
            return parent / path
    return Path(path)


def default_schema_path() -> Path:
    """Return the location of the DAG schema.

    Returns:
        ``shared/dag_schema.json`` in the repository.
    """
    return _in_repository("shared/dag_schema.json")


def engine_source_dir() -> Path:
    """Return the engine's CMake source tree.

    Returns:
        ``engine`` in the repository.
    """
    return _in_repository("engine/CMakeLists.txt").parent


@dataclass(frozen=True)
class Settings:
    """Resolved configuration for one hpcctl invocation.

    Attributes:
        cluster_name: ParallelCluster cluster name.
        region: AWS region.
        os_image: ParallelCluster ``Image.Os`` value.
        key_name: EC2 key pair *name*, not a path.
        head_subnet_id: Subnet for the head node.
        compute_subnet_id: Subnet for compute nodes; defaults to the head subnet.
        head_instance_type: EC2 instance type for the head node.
        compute_instance_type: EC2 instance type for compute nodes.
        queue_name: Slurm queue (partition) name.
        min_nodes: Minimum compute nodes in the queue.
        max_nodes: Maximum compute nodes in the queue.
        shared_dir: Mount point of the shared filesystem.
        shared_volume_gb: Size of the shared EBS volume in GiB.
        bootstrap_bucket: S3 bucket the bootstrap script is published to.
        bootstrap_prefix: S3 key prefix for the bootstrap script.
        head_node_host: Hostname or IP of the head node.
        ssh_user: SSH login user on cluster nodes.
        ssh_key_path: Path to the private key. Its *contents* are never printed.
        engine_build_dir: Local engine build tree. Only its ``bin/`` subdirectory is ever
            deployed. Defaults to ``<repo>/engine/build`` regardless of the working directory.
        remote_engine_dir: Remote directory binaries are synced to.
        remote_dag_dir: Remote directory serialized DAGs are staged in.
        engine_binary: Remote path of the engine executable.
        ntasks: Default Slurm rank count, always ``nodes + 1``: one scheduler rank co-located
            with a worker on the first instance, plus one worker per remaining instance. Not
            environment-configurable — ``submit --ntasks`` overrides it per experiment.
        nodes: Default compute-instance count.
        time_limit: Default Slurm wall-clock limit.
        slurm_bin: Directory holding sbatch/squeue on the head node. Needed because the
            non-interactive shells ``ssh <host> <command>`` spawns never source the profile
            that puts Slurm on PATH.
        schema_path: Path to the DAG serialization contract.
        run_dir: Directory generated artifacts are written to.
        missing: Names of required variables that were unset and replaced with placeholders.
            Non-empty only in dry-run; live resolution raises instead.
    """

    cluster_name: str
    region: str
    os_image: str
    key_name: str
    head_subnet_id: str
    compute_subnet_id: str
    head_instance_type: str
    compute_instance_type: str
    queue_name: str
    min_nodes: int
    max_nodes: int
    shared_dir: str
    shared_volume_gb: int
    bootstrap_bucket: str
    bootstrap_prefix: str
    head_node_host: str
    ssh_user: str
    ssh_key_path: str
    engine_build_dir: Path
    remote_engine_dir: str
    remote_dag_dir: str
    engine_binary: str
    ntasks: int
    nodes: int
    time_limit: str
    slurm_bin: str
    schema_path: Path
    run_dir: Path
    missing: tuple[str, ...]

    @property
    def has_placeholders(self) -> bool:
        """Return whether any required value was substituted with a placeholder."""
        return bool(self.missing)


def _env(name: str, default: str) -> str:
    """Read a variable that has a default, treating empty as unset.

    Args:
        name: Environment variable name.
        default: Value to use when unset or empty.

    Returns:
        The resolved string value.
    """
    return os.environ.get(name, "").strip() or default


def checked(name: str, value: str, pattern: re.Pattern[str]) -> str:
    """Refuse a value that would be misread by the remote shell, ``ssh`` or the batch script.

    Args:
        name: Variable or option the value came from, for the message.
        value: Value to check.
        pattern: What the whole value must look like.

    Returns:
        The value, unchanged.

    Raises:
        InvalidConfigError: If it does not match.
    """
    if not pattern.fullmatch(value):
        raise InvalidConfigError(
            f"{name} has an unusable value: {value!r}", hint=f"It must match {pattern.pattern}"
        )
    return value


def _remote_path(name: str, default: str) -> str:
    """Read a variable that holds an absolute path on the cluster.

    Args:
        name: Environment variable name.
        default: Value to use when unset or empty.

    Returns:
        The path.

    Raises:
        InvalidConfigError: If it is not absolute or contains unusual characters.
    """
    return checked(name, _env(name, default), REMOTE_PATH_PATTERN)


def _env_int(name: str, default: int) -> int:
    """Read an integer-valued variable.

    Args:
        name: Environment variable name.
        default: Value to use when unset or empty.

    Returns:
        The parsed integer.

    Raises:
        InvalidConfigError: If the value is set but not a base-10 integer.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise InvalidConfigError(
            f"{name} must be an integer, got {raw!r}",
            hint=f"Unset {name} to use the default of {default}.",
        ) from exc


def load_settings(
    *,
    live: bool,
    strict: bool = False,
    required: frozenset[str] = REQUIRED_TO_CREATE,
) -> Settings:
    """Resolve configuration from the environment.

    Args:
        live: Whether the caller intends to execute against AWS. When true, any missing
            required variable raises immediately, before a single API call is made.
        strict: Treat missing required variables as fatal even when ``live`` is false.
            Intended for CI that wants to verify a fully-specified config.
        required: Variable names this command cannot run live without. Defaults to the
            cluster-creation set.

    Returns:
        Fully resolved settings. In dry-run, missing required values are the string
        ``"<<<UNSET:VAR_NAME>>>"`` and are listed in ``Settings.missing``.

    Raises:
        MissingConfigError: If a required variable is unset and ``live`` or ``strict`` is set.
        InvalidConfigError: If a numeric variable is set to a non-integer, or a remote path, login
            name or time limit contains characters that are not safe in a command.
    """
    missing: list[str] = []

    def required_or_placeholder(name: str, fallbacks: tuple[str, ...] = ()) -> str:
        """Read a variable that has no default, recording it when unset.

        Args:
            name: Primary environment variable name.
            fallbacks: Alternative names consulted in order before giving up.

        Returns:
            The resolved value, or a placeholder.
        """
        for candidate in (name, *fallbacks):
            value = os.environ.get(candidate, "").strip()
            if value:
                return value
        missing.append(name)
        return placeholder(name)

    region = required_or_placeholder("AWS_REGION", ("AWS_DEFAULT_REGION",))
    key_name = required_or_placeholder("HPCCTL_KEY_NAME")
    head_subnet_id = required_or_placeholder("HPCCTL_HEAD_SUBNET_ID")
    bootstrap_bucket = required_or_placeholder("HPCCTL_BOOTSTRAP_BUCKET")
    head_node_host = required_or_placeholder("HPCCTL_HEAD_NODE_HOST")

    # Inherits the head subnet, including its placeholder, so a single-subnet VPC needs one
    # variable rather than two.
    compute_subnet_id = _env("HPCCTL_COMPUTE_SUBNET_ID", head_subnet_id)

    shared_dir = _remote_path("HPCCTL_SHARED_DIR", "/shared")
    remote_engine_dir = _remote_path("HPCCTL_REMOTE_ENGINE_DIR", f"{shared_dir}/engine")
    remote_dag_dir = _remote_path("HPCCTL_REMOTE_DAG_DIR", f"{shared_dir}/dags")
    engine_binary = _remote_path("HPCCTL_ENGINE_BINARY", f"{remote_engine_dir}/bin/engine")

    nodes = _env_int("HPCCTL_NODES", 1)

    blocking = sorted(name for name in missing if name in required)
    if blocking and (live or strict):
        raise MissingConfigError(
            blocking,
            hint=(
                "Set them in the environment (see hpcctl/.env.example), or pass --dry-run "
                "to preview with placeholders."
            )
            if live
            else "Set them in the environment, or drop --strict.",
        )

    return Settings(
        cluster_name=_env("HPCCTL_CLUSTER_NAME", "hpc-dag-baseline"),
        region=region,
        os_image=_env("HPCCTL_OS", "ubuntu2404"),
        key_name=key_name,
        head_subnet_id=head_subnet_id,
        compute_subnet_id=compute_subnet_id,
        head_instance_type=_env("HPCCTL_HEAD_INSTANCE_TYPE", "t3.medium"),
        compute_instance_type=_env("HPCCTL_COMPUTE_INSTANCE_TYPE", "c5.large"),
        queue_name=_env("HPCCTL_QUEUE_NAME", "compute"),
        min_nodes=_env_int("HPCCTL_MIN_NODES", 0),
        max_nodes=_env_int("HPCCTL_MAX_NODES", 16),
        shared_dir=shared_dir,
        shared_volume_gb=_env_int("HPCCTL_SHARED_VOLUME_GB", 50),
        bootstrap_bucket=bootstrap_bucket,
        bootstrap_prefix=_env("HPCCTL_BOOTSTRAP_PREFIX", "hpcctl/bootstrap"),
        head_node_host=head_node_host,
        ssh_user=checked("HPCCTL_SSH_USER", _env("HPCCTL_SSH_USER", "ubuntu"), SSH_USER_PATTERN),
        ssh_key_path=str(Path(_env("HPCCTL_SSH_KEY_PATH", "~/.ssh/id_rsa")).expanduser()),
        engine_build_dir=Path(_env("HPCCTL_ENGINE_BUILD_DIR", str(engine_source_dir() / "build"))),
        remote_engine_dir=remote_engine_dir,
        remote_dag_dir=remote_dag_dir,
        engine_binary=engine_binary,
        ntasks=nodes + 1,
        nodes=nodes,
        time_limit=checked(
            "HPCCTL_TIME_LIMIT", _env("HPCCTL_TIME_LIMIT", "00:30:00"), TIME_LIMIT_PATTERN
        ),
        slurm_bin=_remote_path("HPCCTL_SLURM_BIN", "/opt/slurm/bin"),
        schema_path=Path(_env("HPCCTL_SCHEMA_PATH", str(default_schema_path()))),
        run_dir=Path(_env("HPCCTL_RUN_DIR", "./.hpcctl-run")),
        missing=tuple(missing),
    )
