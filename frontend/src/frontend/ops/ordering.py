"""The ``sort`` and ``pct_rank`` nodes."""

from __future__ import annotations

from typing import ClassVar

from frontend.dtypes import DType, JsonDict, OpName, Shape
from frontend.node import Node
from frontend.ops.structural import require_index
from frontend.shapes import describe, flops_sort, infer_pct_rank, infer_sort


class SortNode(Node):
    """A tensor sorted in ascending order along one axis."""

    OP: ClassVar[OpName] = "sort"

    def __init__(
        self,
        operand: Node,
        axis: int = 0,
        *,
        name: str | None = None,
        label: str | None = None,
    ) -> None:
        """Sort a tensor along one axis.

        Args:
            operand: Tensor of rank 1 or higher.
            axis: Axis to work along. Negative axes are rejected, not wrapped.
            name: Optional explicit node ID.
            label: Optional free-form annotation emitted as the schema's ``label``.

        Raises:
            TypeError: If ``axis`` is not an ``int``.
            DimensionalityError: If ``axis`` is out of range for the operand.
            ValueError: If ``name`` is not a legal node ID.
        """
        self._axis = require_index("axis", axis)
        operands = (operand,)
        output_shape, dtype = self._infer(operands)
        super().__init__(operands, output_shape, dtype, name=name, label=label)

    @property
    def axis(self) -> int:
        """Axis this node works along."""
        return self._axis

    def _infer(self, inputs: tuple[Node, ...]) -> tuple[Shape, DType]:
        """Resolve the shape and dtype, both inherited from the operand.

        Args:
            inputs: The single operand node.

        Returns:
            The operand's shape and dtype, unchanged.

        Raises:
            DimensionalityError: If ``axis`` is out of range for the operand.
        """
        (operand,) = inputs
        where = describe(operand.display_id)
        shape = infer_sort(operand.output_shape, self._axis, where=where)
        return shape, operand.dtype

    def _payload(self) -> JsonDict:
        """Return the sort-specific schema field.

        Returns:
            The required ``axis`` field.
        """
        return {"axis": self._axis}

    def est_flops(self) -> float:
        """Return the cost of a comparison sort.

        Returns:
            The element count times ``ceil(log2(axis length))``.
        """
        return flops_sort(self._output_shape, self._axis)


class PctRankNode(Node):
    """Percentile rank of every element along one axis, in ``[0, 1]``.

    Each element maps to its 0-based position in a *stable* ascending sort, divided by
    ``length - 1``, so ties keep index order. The name avoids plain "rank", which already means
    both tensor rank and MPI rank in this project.
    """

    OP: ClassVar[OpName] = "pct_rank"

    def __init__(
        self,
        operand: Node,
        axis: int = 1,
        *,
        name: str | None = None,
        label: str | None = None,
    ) -> None:
        """Rank a tensor along one axis.

        Args:
            operand: Tensor of rank 1 or higher.
            axis: Axis to work along. Negative axes are rejected, not wrapped.
            name: Optional explicit node ID.
            label: Optional free-form annotation emitted as the schema's ``label``.

        Raises:
            TypeError: If ``axis`` is not an ``int``.
            DimensionalityError: If ``axis`` is out of range for the operand.
            ShapeMismatchError: If the ranked axis has length 1.
            ValueError: If ``name`` is not a legal node ID.
        """
        self._axis = require_index("axis", axis)
        operands = (operand,)
        output_shape, dtype = self._infer(operands)
        super().__init__(operands, output_shape, dtype, name=name, label=label)

    @property
    def axis(self) -> int:
        """Axis this node works along."""
        return self._axis

    def _infer(self, inputs: tuple[Node, ...]) -> tuple[Shape, DType]:
        """Resolve the shape and dtype, both inherited from the operand.

        Args:
            inputs: The single operand node.

        Returns:
            The operand's shape and dtype, unchanged.

        Raises:
            DimensionalityError: If ``axis`` is out of range for the operand.
            ShapeMismatchError: If the ranked axis has length 1.
        """
        (operand,) = inputs
        where = describe(operand.display_id)
        shape = infer_pct_rank(operand.output_shape, self._axis, where=where)
        return shape, operand.dtype

    def _payload(self) -> JsonDict:
        """Return the pct_rank-specific schema field.

        Returns:
            The required ``axis`` field.
        """
        return {"axis": self._axis}

    def est_flops(self) -> float:
        """Return the cost of a comparison sort.

        Returns:
            The element count times ``ceil(log2(axis length))``.
        """
        return flops_sort(self._output_shape, self._axis)
