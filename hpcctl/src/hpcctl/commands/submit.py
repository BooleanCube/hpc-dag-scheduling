"""The ``submit`` command: compile a workload script and hand its DAG to Slurm.

Whether the DAG is valid is entirely the business of ``frontend``, which refuses to write one that
is not. This command never looks inside the file, and only accepts scripts, so that no DAG can reach
the cluster without passing those checks.
"""

import dataclasses
import re
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from hpcctl import console
from hpcctl.commands.options import DryRunOption, RawOption, StrictOption, resolve_dry_run
from hpcctl.config import REQUIRED_TO_USE, TIME_LIMIT_PATTERN, Settings, checked, load_settings
from hpcctl.discovery import resolve_head_node
from hpcctl.errors import ExternalCommandError, InvalidConfigError, WorkloadError
from hpcctl.external import TIMED_OUT, require_tools, run
from hpcctl.generators.sbatch import remote_dag_path, remote_sbatch_path, render_sbatch
from hpcctl.remote import SSH_FAILED, scp_to_argv, ssh_argv

JOB_ID_PATTERN = re.compile(r"Submitted batch job (\d+)")
"""Slurm's confirmation line, from which the job ID is extracted."""

JOB_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
"""Characters a job name may contain.

The restriction is load-bearing in three places at once: the name
becomes a filename under the run directory, a path inside a remote command string that ``ssh``
hands to a shell, and literal text in the ``#SBATCH`` directive block.
"""

WorkloadArgument = Annotated[
    Path,
    typer.Argument(
        exists=True,
        dir_okay=False,
        readable=True,
        help="A Python workload script that builds a DAG with frontend.",
        show_default=False,
    ),
]


def submit(
    workload: WorkloadArgument,
    dry_run: DryRunOption = False,
    validate_only: Annotated[
        bool,
        typer.Option(
            "--validate-only", help="Compile the workload, which checks it, and stop. Fully local."
        ),
    ] = False,
    job_name: Annotated[
        str | None, typer.Option(help="Slurm job name. Default: the script's name.")
    ] = None,
    nodes: Annotated[
        int | None,
        typer.Option(
            "--nodes",
            "-n",
            help="Compute instances to run on, within the queue's node bounds (default 1). "
            "MPI ranks default to this plus one: the scheduler rank shares an instance with "
            "one worker so no machine sits idle.",
        ),
    ] = None,
    ntasks: Annotated[
        int | None, typer.Option(help="Override the derived rank count (nodes + 1).")
    ] = None,
    time_limit: Annotated[str | None, typer.Option(help="Override HPCCTL_TIME_LIMIT.")] = None,
    strict: StrictOption = False,
    raw: RawOption = False,
) -> None:
    """Compile a workload script, then submit its DAG to Slurm as a batch job.

    The script runs first, in every mode. ``frontend`` checks the DAG as the script builds it, so a
    mistake stops here, before anything is sent. ``--validate-only`` goes no further, and needs no
    AWS account.

    Geometry: ``-n N`` requests N compute instances and N+1 MPI ranks. Slurm's cyclic placement
    gives every instance one worker and wraps the highest rank (the scheduler, by engine
    convention) onto the first instance, so the scheduler shares a machine with exactly one
    worker rather than wasting a whole instance.
    """
    dry_run = resolve_dry_run(dry_run)
    # --validate-only is a purely local operation, so it must not demand live-only
    # configuration (or discovery) even though the command now defaults to --execute.
    settings = load_settings(
        live=not dry_run and not validate_only, strict=strict, required=REQUIRED_TO_USE
    )

    if workload.suffix != ".py":
        raise typer.BadParameter(f"{workload} is not a Python workload script")
    resolved_name = _checked_job_name(job_name or workload.stem.replace("_", "-"))
    dag = _compile_workload(workload, settings, raw=raw)
    if validate_only:
        return

    settings = resolve_head_node(settings, dry_run=dry_run)
    effective = _with_overrides(settings, nodes=nodes, ntasks=ntasks, time_limit=time_limit)
    _checked_nodes(effective)
    # Named after the job, not the local file, whose name could break the script or a shell.
    dag_remote = remote_dag_path(effective, f"{resolved_name}.json")
    script = render_sbatch(effective, dag_remote_path=dag_remote, job_name=resolved_name)

    effective.run_dir.mkdir(parents=True, exist_ok=True)
    script_path = effective.run_dir / f"{resolved_name}.sbatch.generated"
    script_path.write_text(script, encoding="utf-8")

    script_remote = remote_sbatch_path(effective, resolved_name)
    staging = [
        # scp does not create directories, and the shared volume of a new cluster is empty.
        ssh_argv(effective, f"mkdir -p {effective.remote_dag_dir}"),
        scp_to_argv(effective, dag, dag_remote),
        scp_to_argv(effective, script_path, script_remote),
    ]
    sbatch = ssh_argv(effective, f"{effective.slurm_bin}/sbatch {script_remote}")

    if dry_run:
        if raw:
            console.write_raw("sbatch", script)
            return
        console.render_artifact("batch script (bash)", script, "bash")
        console.render_notice(f"artifact written to {script_path}")
        console.render_artifact(
            "staging and submission (bash)",
            "\n".join(console.format_command(argv) for argv in (*staging, sbatch)),
            "bash",
        )
        console.render_placeholder_warning(effective)
        return

    require_tools("scp", "ssh")
    for argv in staging:
        run(argv)
    job_id = _submitted_job_id(run(sbatch, check=False))
    console.out().print(job_id)
    console.render_notice(f"submitted job {job_id} as {resolved_name!r}")


def _submitted_job_id(completed: subprocess.CompletedProcess[str]) -> str:
    """Read the job ID that ``sbatch`` printed.

    The ID counts even if the command failed afterwards: when the connection drops at the wrong
    moment the job is queued all the same, and submitting it again would pay for it twice.

    Args:
        completed: The finished ``ssh ... sbatch`` command.

    Returns:
        The job ID.

    Raises:
        ExternalCommandError: If there is no job ID in the output.
    """
    match = JOB_ID_PATTERN.search(completed.stdout)
    if match is not None:
        if completed.returncode != 0:
            console.render_warning(
                f"the connection failed after job {match.group(1)} was submitted: "
                f"{completed.stderr.strip()}"
            )
        return match.group(1)
    if completed.returncode in (SSH_FAILED, TIMED_OUT):
        message = "the connection was lost while submitting, so the job may or may not be queued"
        hint = "Check 'hpcctl status' before submitting again, or you may pay for it twice."
    else:
        message = f"sbatch did not report a job ID (exit status {completed.returncode})"
        hint = "Check the batch script and the queue name on the head node."
    raise ExternalCommandError(
        message,
        returncode=completed.returncode,
        stderr=(completed.stdout + completed.stderr).strip(),
        hint=hint,
    )


def _compile_workload(script: Path, settings: Settings, *, raw: bool) -> Path:
    """Run a workload script and return the DAG document it wrote.

    The contract (implemented by ``frontend.emit``): the script is executed with the destination
    path as its first argument and must serialize exactly one graph there. Running the script
    in a subprocess rather than importing it keeps hpcctl independent of the builder.

    Compilation happens in every mode, dry-run included: it is local and free, and it is how a
    workload gets checked. It is the one
    deliberate exception to "dry-run executes nothing" -- the interpreter running this very
    process, never a remote or AWS-touching tool.

    Args:
        script: The workload script.
        settings: Resolved settings supplying the run directory.
        raw: Suppress the compilation notice, keeping ``--raw`` output byte-exact.

    Returns:
        Path of the compiled document, ``<run_dir>/<script stem>.json``.

    Raises:
        WorkloadError: If the script fails, which shows its traceback, takes too long, or writes
            nothing.
    """
    settings.run_dir.mkdir(parents=True, exist_ok=True)
    target = settings.run_dir / f"{script.stem}.json"
    target.unlink(missing_ok=True)  # or a script that writes nothing would submit the last DAG
    completed = run([sys.executable, str(script), str(target)], check=False)
    if completed.returncode != 0:
        stopped = completed.returncode == TIMED_OUT
        raise WorkloadError(
            f"workload script {'took too long' if stopped else 'failed'}: {script}",
            returncode=completed.returncode,
            stderr=completed.stderr.strip(),
        )
    if not target.is_file():
        raise WorkloadError(
            f"workload script wrote no DAG document: {script}",
            returncode=completed.returncode,
            hint=(
                "A workload script must end with frontend.emit(graph), which writes to the path "
                "hpcctl passes as the script's first argument."
            ),
        )
    if not raw:
        console.render_notice(f"compiled {script} -> {target}")
    return target


def _with_overrides(
    settings: Settings,
    *,
    nodes: int | None,
    ntasks: int | None,
    time_limit: str | None,
) -> Settings:
    """Apply CLI overrides on top of environment-derived job geometry.

    Job geometry is what a user tunes per experiment, so the flags win over the environment.
    The rank count is a *function of the instance count* — one scheduler plus one worker per
    instance, ``N + 1`` ranks on ``N`` nodes — so overriding ``-n`` re-derives it. An explicit
    ``--ntasks`` wins over the derivation for irregular experiments.

    Args:
        settings: Environment-derived settings.
        nodes: Instance-count override, or ``None`` to keep the configured value.
        ntasks: Rank-count override, or ``None`` to derive ``nodes + 1``.
        time_limit: Wall-clock override, or ``None``.

    Returns:
        A new settings value; the original is frozen and untouched.

    Raises:
        InvalidConfigError: If ``time_limit`` is not in a form Slurm accepts.
    """
    effective_nodes = nodes if nodes is not None else settings.nodes
    return dataclasses.replace(
        settings,
        nodes=effective_nodes,
        ntasks=ntasks if ntasks is not None else effective_nodes + 1,
        time_limit=(
            settings.time_limit
            if time_limit is None
            else checked("--time-limit", time_limit, TIME_LIMIT_PATTERN)
        ),
    )


def _checked_nodes(settings: Settings) -> None:
    """Reject an instance count the cluster's queue cannot satisfy.

    Slurm would accept a request beyond ``MaxCount`` and leave the job pending forever waiting
    for instances that will never scale out, so the mismatch is cheapest to catch here. The
    floor is at least 1 regardless of ``HPCCTL_MIN_NODES``: a MinCount of 0 is a scale-to-zero
    idle policy, not a valid job size.

    Args:
        settings: Effective settings, after CLI overrides.

    Raises:
        InvalidConfigError: If the count falls outside the queue's node bounds.
    """
    floor = max(settings.min_nodes, 1)
    if not floor <= settings.nodes <= settings.max_nodes:
        raise InvalidConfigError(
            f"requested {settings.nodes} node(s), but the queue allows "
            f"{floor} to {settings.max_nodes}",
            hint=(
                "Pass -n within the queue's bounds, or change HPCCTL_MIN_NODES / "
                "HPCCTL_MAX_NODES and re-boot the cluster."
            ),
        )


def _checked_job_name(name: str) -> str:
    """Reject a job name that cannot be used safely as a path, argument, or script text.

    The name reaches three places that each treat it differently, so one unvalidated value has
    three separate failure modes: ``../x`` escapes the run directory and writes the generated
    script somewhere else entirely; a name carrying shell metacharacters lands inside the
    ``sbatch <path>`` string that ``ssh`` executes through the remote shell; and an embedded
    newline injects extra lines into the ``#SBATCH`` block, silently changing the job's
    resources. Validating once, here, closes all three.

    Args:
        name: Job name from ``--job-name`` or the script's file name.

    Returns:
        The name, unchanged, when it is safe.

    Raises:
        InvalidConfigError: If the name is empty or contains anything outside
            ``[A-Za-z0-9_.-]``, or does not start with an alphanumeric.
    """
    if not JOB_NAME_PATTERN.fullmatch(name):
        raise InvalidConfigError(
            f"unusable job name {name!r}",
            hint=(
                "A job name must start with a letter or digit and contain only letters, "
                "digits, '_', '.', or '-'. Pass a different --job-name."
            ),
        )
    return name
