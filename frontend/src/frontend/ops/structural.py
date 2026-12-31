"""The ``slice`` and ``concat`` nodes, which move data between layouts without arithmetic."""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from typing import ClassVar

from frontend.dtypes import DType, JsonDict, OpName, Shape, promote
from frontend.node import Node
from frontend.shapes import describe, flops_elementwise, infer_concat, infer_slice


def require_index(what: str, value: int) -> int:
    """Check that an axis or slice bound is a genuine integer.

    Args:
        what: Parameter name, for the error message.
        value: Value to check.

    Returns:
        ``value``, unchanged. Whether it is *in range* depends on the operand shape and is checked
        by the shape rules.

    Raises:
        TypeError: If ``value`` is not an ``int``, or is a ``bool``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be an int, got {type(value).__name__}")
    return value


class SliceNode(Node):
    """A contiguous half-open range ``[start, stop)`` of a tensor along one axis."""

    OP: ClassVar[OpName] = "slice"

    def __init__(
        self,
        operand: Node,
        start: int,
        stop: int,
        axis: int = 0,
        *,
        name: str | None = None,
        label: str | None = None,
    ) -> None:
        """Take a contiguous range along one axis.

        Args:
            operand: Tensor to slice.
            start: First index kept.
            stop: One past the last index kept.
            axis: Axis to slice. Negative axes and bounds are rejected, not wrapped.
            name: Optional explicit node ID.
            label: Optional free-form annotation emitted as the schema's ``label``.

        Raises:
            TypeError: If ``start``, ``stop``, or ``axis`` is not an ``int``.
            DimensionalityError: If ``axis`` is out of range for the operand.
            ShapeMismatchError: If the bounds are not ``0 <= start < stop <= extent``.
            ValueError: If ``name`` is not a legal node ID.
        """
        self._start = require_index("start", start)
        self._stop = require_index("stop", stop)
        self._axis = require_index("axis", axis)
        operands = (operand,)
        output_shape, dtype = self._infer(operands)
        super().__init__(operands, output_shape, dtype, name=name, label=label)

    @property
    def start(self) -> int:
        """First index kept."""
        return self._start

    @property
    def stop(self) -> int:
        """One past the last index kept."""
        return self._stop

    @property
    def axis(self) -> int:
        """Axis this node works along."""
        return self._axis

    def _infer(self, inputs: tuple[Node, ...]) -> tuple[Shape, DType]:
        """Resolve the shrunken shape.

        Args:
            inputs: The single operand node.

        Returns:
            The sliced shape and the operand's dtype.

        Raises:
            DimensionalityError: If ``axis`` is out of range for the operand.
            ShapeMismatchError: If the bounds do not fit the operand.
        """
        (operand,) = inputs
        where = describe(operand.display_id)
        shape = infer_slice(operand.output_shape, self._start, self._stop, self._axis, where=where)
        return shape, operand.dtype

    def _payload(self) -> JsonDict:
        """Return the slice-specific schema fields.

        Returns:
            The required ``axis``, ``start``, and ``stop`` fields.
        """
        return {"axis": self._axis, "start": self._start, "stop": self._stop}

    def est_flops(self) -> float:
        """Return one move per output element.

        Returns:
            The output element count.
        """
        return flops_elementwise(self._output_shape)


class ConcatNode(Node):
    """Two or more tensors joined along one axis, in operand order."""

    OP: ClassVar[OpName] = "concat"

    def __init__(
        self,
        operands: Sequence[Node],
        axis: int = 0,
        *,
        name: str | None = None,
        label: str | None = None,
    ) -> None:
        """Join tensors along one axis.

        Args:
            operands: Two or more tensors, equal in shape except along ``axis``.
            axis: Axis to join along. Negative axes are rejected, not wrapped.
            name: Optional explicit node ID.
            label: Optional free-form annotation emitted as the schema's ``label``.

        Raises:
            TypeError: If ``axis`` is not an ``int``, or an operand is not a :class:`Node`.
            DimensionalityError: If ``axis`` is out of range, or the operand ranks differ.
            ShapeMismatchError: If the operands differ anywhere except along ``axis``.
            ValueError: If there are fewer than 2 operands, or ``name`` is not a legal node ID.
        """
        self._axis = require_index("axis", axis)
        resolved = tuple(operands)
        for candidate in resolved:
            if not isinstance(candidate, Node):
                raise TypeError(
                    f"concat operands must be Node instances, got {type(candidate).__name__}"
                )
        if len(resolved) < 2:
            raise ValueError(f"concat needs at least 2 operands, got {len(resolved)}")
        output_shape, dtype = self._infer(resolved)
        super().__init__(resolved, output_shape, dtype, name=name, label=label)

    @property
    def axis(self) -> int:
        """Axis this node works along."""
        return self._axis

    def _infer(self, inputs: tuple[Node, ...]) -> tuple[Shape, DType]:
        """Resolve the joined shape and the promoted dtype.

        Args:
            inputs: The operand nodes, in order.

        Returns:
            The joined shape and the dtype promoted across every operand.

        Raises:
            DimensionalityError: If ``axis`` is out of range, or the operand ranks differ.
            ShapeMismatchError: If the operands differ anywhere except along ``axis``.
        """
        where = describe(*(node.display_id for node in inputs))
        shape = infer_concat([node.output_shape for node in inputs], self._axis, where=where)
        return shape, reduce(promote, (node.dtype for node in inputs))

    def _payload(self) -> JsonDict:
        """Return the concat-specific schema field.

        Returns:
            The required ``axis`` field.
        """
        return {"axis": self._axis}

    def est_flops(self) -> float:
        """Return one move per output element.

        Returns:
            The output element count.
        """
        return flops_elementwise(self._output_shape)
