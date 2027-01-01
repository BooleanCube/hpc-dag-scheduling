"""DAG file validation against the ``/shared`` serialization contract.

``hpcctl`` deliberately does **not** depend on the ``frontend`` package. It validates a serialized
DAG against ``/shared/dag_schema.json`` with ``jsonschema``. Importing ``frontend`` would couple the
two projects that the ``/shared`` contract exists to decouple. If ``frontend`` happens to be
importable, it is still not used: one validation path means one set of error messages.

The schema cannot compare one node with another, so :func:`reference_problems` checks that every
reference leads to an earlier node. Whether the shapes of a node and its inputs fit together is
checked only by ``frontend``, when the DAG is built.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError

from hpcctl.errors import DagValidationError, HpcctlError
from hpcctl.exit_codes import ExitCode


class SchemaLoadError(HpcctlError):
    """The serialization contract itself is missing or malformed.

    A corrupted contract is a contract bug, not a DAG bug, so it gets its own error rather than
    being reported as a validation failure.
    """

    code = ExitCode.CONFIG


def load_schema(path: Path) -> dict[str, Any]:
    """Load the DAG JSON Schema.

    ``check_schema`` is called once here so a corrupted contract is reported as a contract bug
    rather than surfacing later as a confusing DAG error.

    Args:
        path: Schema location.

    Returns:
        The parsed schema document.

    Raises:
        SchemaLoadError: If the schema is absent, is not JSON, or is not a valid draft 2020-12
            schema.
    """
    if not path.is_file():
        raise SchemaLoadError(
            f"DAG schema not found at {path}",
            hint="Set HPCCTL_SCHEMA_PATH to the location of shared/dag_schema.json.",
        )
    try:
        with path.open(encoding="utf-8") as handle:
            schema: dict[str, Any] = json.load(handle)
    except json.JSONDecodeError as exc:
        raise SchemaLoadError(f"DAG schema at {path} is not valid JSON: {exc}") from exc
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise SchemaLoadError(
            f"DAG schema at {path} is not a valid draft 2020-12 schema: {exc.message}"
        ) from exc
    return schema


def schema_version(schema: dict[str, Any]) -> str | None:
    """Extract the contract's own documented version, when it advertises one.

    Args:
        schema: A parsed schema document.

    Returns:
        The first documented example version, or ``None`` when absent.
    """
    examples = (
        schema.get("$defs", {})
        .get("metadata", {})
        .get("properties", {})
        .get("schema_version", {})
        .get("examples", [])
    )
    if isinstance(examples, list) and examples:
        first = examples[0]
        if isinstance(first, str):
            return first
    return None


def major_of(version: str) -> str:
    """Return the major component of a semantic version string.

    Args:
        version: A version such as ``"1.3.0"``.

    Returns:
        The text before the first dot.
    """
    return version.split(".", 1)[0]


_formats = FormatChecker(formats=())


@_formats.checks("date-time", raises=ValueError)
def _is_date_time(value: object) -> bool:
    """Check a timestamp. Without this, ``jsonschema`` ignores the schema's ``format``.

    Args:
        value: Value to check. Anything but a string is left to the schema's ``type``.

    Returns:
        Whether it is a date and time with a time zone.

    Raises:
        ValueError: If it is not a date at all.
    """
    return not isinstance(value, str) or datetime.fromisoformat(value).tzinfo is not None


def _refuse_constant(token: str) -> None:
    """Refuse ``NaN`` and ``Infinity``, which Python accepts but JSON does not have.

    Args:
        token: The token found.

    Raises:
        ValueError: Always.
    """
    raise ValueError(f"{token} is not a JSON number")


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build an object, refusing a repeated key, of which parsers keep different ones.

    Args:
        pairs: Keys and values in the order they appear.

    Returns:
        The object.

    Raises:
        ValueError: If a key appears twice.
    """
    built = dict(pairs)
    if len(built) < len(pairs):
        keys = [key for key, _ in pairs]
        raise ValueError(f"repeated key {next(key for key in keys if keys.count(key) > 1)!r}")
    return built


def reference_problems(document: dict[str, Any]) -> list[tuple[str, str]]:
    """Check that IDs are unique, and that every reference leads to a node that comes earlier.

    Args:
        document: A document that conforms to the schema.

    Returns:
        ``(json_pointer, message)`` pairs, empty when everything fits.
    """
    problems: list[tuple[str, str]] = []
    seen: set[str] = set()
    for index, node in enumerate(document["nodes"]):
        for position, operand in enumerate(node.get("inputs", [])):
            if operand not in seen:
                problems.append(
                    (f"/nodes/{index}/inputs/{position}", f"no earlier node is called {operand!r}")
                )
        if node["id"] in seen:
            problems.append((f"/nodes/{index}/id", f"{node['id']!r} is already taken"))
        seen.add(node["id"])
    for index, output in enumerate(document["outputs"]):
        if output not in seen:
            problems.append((f"/outputs/{index}", f"no node is called {output!r}"))
    return problems


def validate_dag_file(path: Path, *, schema_path: Path) -> dict[str, Any]:
    """Parse and validate a serialized DAG document.

    Errors are collected with ``sorted(iter_errors(doc), key=str)`` so every problem is reported
    at once and in a stable order, rather than one per invocation.

    Args:
        path: Path to the serialized DAG JSON file.
        schema_path: Location of the contract.

    Returns:
        The parsed document, when valid.

    Raises:
        DagValidationError: If the file is not valid JSON, does not conform to the schema, or has
            references that lead nowhere. Carries every problem of a kind, not just the first.
        SchemaLoadError: If the contract itself could not be loaded.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DagValidationError(f"cannot read DAG file {path}: {exc}") from exc

    try:
        document: Any = json.loads(
            raw, parse_constant=_refuse_constant, object_pairs_hook=_object_without_duplicates
        )
    except json.JSONDecodeError as exc:
        raise DagValidationError(
            f"{path} is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}",
            hint="Regenerate it with frontend.Graph.to_json().",
        ) from exc
    except ValueError as exc:
        raise DagValidationError(
            f"{path} is not valid JSON: {exc}",
            hint="Regenerate it with frontend.Graph.to_json().",
        ) from exc

    schema = load_schema(schema_path)
    validator = Draft202012Validator(schema, format_checker=_formats)
    problems = [
        ("/" + "/".join(str(part) for part in error.absolute_path), error.message)
        for error in sorted(validator.iter_errors(document), key=str)
    ] or reference_problems(document)
    if problems:
        raise DagValidationError(
            f"{path} does not conform to the DAG contract ({len(problems)} problem(s))",
            problems=problems,
            hint="The Python builder should have caught this before serializing.",
        )
    conforming: dict[str, Any] = document
    return conforming


def check_version_compatibility(document: dict[str, Any], schema: dict[str, Any]) -> str | None:
    """Compare a document's declared contract version against the loaded contract.

    Different major versions are incompatible, and catching that locally is much cheaper than
    catching it after a job launches. This returns a warning
    rather than raising, because the schema is the authority: if the document validates
    structurally, it is loadable.

    Args:
        document: A validated DAG document.
        schema: The contract it was validated against.

    Returns:
        A warning message when the major versions differ, otherwise ``None``.
    """
    declared = document.get("metadata", {}).get("schema_version")
    contract = schema_version(schema)
    if not isinstance(declared, str) or contract is None:
        return None
    if major_of(declared) != major_of(contract):
        return (
            f"DAG declares schema_version {declared} but the contract documents {contract}; "
            "major versions differ and the engine will reject the document"
        )
    return None
