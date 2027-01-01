"""Root Typer application and the single error-handling path.

Individual commands never call ``sys.exit``; they raise
:class:`~hpcctl.errors.HpcctlError`. One decorator, applied at registration, turns every such
error into a message on stderr plus the exception's own exit code. One exit path is testable,
five are not.

The handler is applied to the command functions rather than wrapped around ``main()`` on purpose:
``typer.testing.CliRunner`` invokes the app directly, so a handler living in ``main()`` would be
invisible to the entire test suite.
"""

import functools
from collections.abc import Callable
from importlib import metadata
from typing import Annotated, Any

import typer
from rich.markup import escape

from hpcctl import console
from hpcctl.commands.boot import boot
from hpcctl.commands.deploy import deploy
from hpcctl.commands.destroy import destroy
from hpcctl.commands.result import result
from hpcctl.commands.status import status
from hpcctl.commands.submit import submit
from hpcctl.errors import DagValidationError, ExternalCommandError, HpcctlError

app = typer.Typer(
    name="hpcctl",
    help="Manage AWS ParallelCluster lifecycles for the HPC DAG scheduling baseline.",
    no_args_is_help=True,
)


def handled[F: Callable[..., None]](command: F) -> F:
    """Wrap a command so expected failures become clean exits.

    Args:
        command: The command function to wrap.

    Returns:
        The wrapped function, with ``functools.wraps`` preserving the signature Typer
        introspects to build its options.
    """

    @functools.wraps(command)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            command(*args, **kwargs)
        except BrokenPipeError:
            # A downstream reader closed the pipe, as `hpcctl boot --raw | head` does. The user
            # got what they asked for, so this is a clean exit rather than a failure.
            #
            # Deliberately no os.dup2 onto stdout's descriptor here. That is the common recipe
            # for silencing the interpreter's shutdown flush, but it mutates a global file
            # descriptor -- under pytest's capture it clobbers the capture file and takes the
            # whole session down with EBADF. Not worth it to suppress one shutdown message.
            raise typer.Exit(0) from None
        except HpcctlError as err:
            console.render_error(err.message, hint=err.hint)
            if isinstance(err, ExternalCommandError) and err.stderr:
                # The command's own diagnostic is usually the actionable part -- pcluster's
                # validation errors, sbatch's rejection reason. Hiding it sends the operator
                # off to re-run the command by hand just to see why it failed.
                console.err().print(err.stderr, markup=False)
            if isinstance(err, DagValidationError) and err.problems:
                table = console.new_table("schema violations", "path", "problem")
                for pointer, message in err.problems:
                    table.add_row(escape(pointer or "/"), escape(message))
                console.err().print(table)
            raise typer.Exit(int(err.code)) from err

    return wrapper  # type: ignore[return-value]


@app.callback()
def root(
    no_color: Annotated[
        bool, typer.Option("--no-color", help="Disable colour and styling in all output.")
    ] = False,
) -> None:
    """Manage AWS ParallelCluster lifecycles for the HPC DAG scheduling baseline.

    Commands execute by default; pass ``--dry-run`` to preview the exact artifacts and shell
    commands for free. Setting ``HPCCTL_DRY_RUN`` refuses execution globally.
    """
    console.configure(no_color=no_color)


@app.command()
def version() -> None:
    """Print the installed hpcctl version."""
    typer.echo(metadata.version("hpcctl"))


app.command()(handled(boot))
app.command()(handled(deploy))
app.command()(handled(submit))
app.command()(handled(result))
app.command()(handled(status))
app.command()(handled(destroy))


def main() -> None:
    """Run the hpcctl command-line application."""
    app()
