"""The ``transpose``, ``cholesky``, and ``solve_triangular`` nodes."""

from __future__ import annotations

from typing import ClassVar

from frontend.dtypes import DType, JsonDict, OpName, Shape, promote
from frontend.node import Node
from frontend.ops.init_op import InitNode
from frontend.shapes import (
    describe,
    flops_cholesky,
    flops_elementwise,
    flops_solve_triangular,
    infer_cholesky,
    infer_solve_triangular,
    infer_transpose,
)


class TransposeNode(Node):
    """A matrix with its two axes exchanged."""

    OP: ClassVar[OpName] = "transpose"

    def __init__(
        self,
        operand: Node,
        *,
        name: str | None = None,
        label: str | None = None,
    ) -> None:
        """Transpose a matrix.

        Args:
            operand: Rank-2 tensor.
            name: Optional explicit node ID.
            label: Optional free-form annotation emitted as the schema's ``label``.

        Raises:
            DimensionalityError: If the operand is not rank 2.
            ValueError: If ``name`` is not a legal node ID.
        """
        operands = (operand,)
        output_shape, dtype = self._infer(operands)
        super().__init__(operands, output_shape, dtype, name=name, label=label)

    def _infer(self, inputs: tuple[Node, ...]) -> tuple[Shape, DType]:
        """Resolve the exchanged shape.

        Args:
            inputs: The single operand node.

        Returns:
            The reversed shape and the operand's dtype.

        Raises:
            DimensionalityError: If the operand is not rank 2.
        """
        (operand,) = inputs
        where = describe(operand.display_id)
        shape = infer_transpose(operand.output_shape, where=where)
        return shape, operand.dtype

    def _payload(self) -> JsonDict:
        """Return no op-specific fields.

        Returns:
            An empty mapping; ``transpose`` carries only the common node fields.
        """
        return {}

    def est_flops(self) -> float:
        """Return one move per output element.

        Returns:
            The output element count.
        """
        return flops_elementwise(self._output_shape)


class CholeskyNode(Node):
    """Lower-triangular Cholesky factor ``L`` of a symmetric positive-definite matrix.

    ``A = L @ L.T``. Only the lower triangle of ``A`` is read, and the strict upper triangle of
    ``L`` is zero. Positive-definiteness depends on the data, so its failure is a runtime anomaly,
    with one exception: factoring a raw input that cannot be positive-definite, or has no reason
    to be, is rejected here.
    """

    OP: ClassVar[OpName] = "cholesky"

    def __init__(
        self,
        operand: Node,
        *,
        name: str | None = None,
        label: str | None = None,
    ) -> None:
        """Factor a symmetric positive-definite matrix.

        Args:
            operand: Square rank-2 tensor.
            name: Optional explicit node ID.
            label: Optional free-form annotation emitted as the schema's ``label``.

        Raises:
            DimensionalityError: If the operand is not rank 2.
            ShapeMismatchError: If the operand is not square.
            ValueError: If the operand is a ``uniform``, ``normal``, ``zeros``, or ``ones`` input
                node of size 2 or more, or ``name`` is not a legal node ID.
        """
        operands = (operand,)
        output_shape, dtype = self._infer(operands)
        super().__init__(operands, output_shape, dtype, name=name, label=label)

    def _infer(self, inputs: tuple[Node, ...]) -> tuple[Shape, DType]:
        """Resolve the factor's shape and dtype, both inherited from the operand.

        Args:
            inputs: The single operand node.

        Returns:
            The operand's shape and dtype, unchanged.

        Raises:
            DimensionalityError: If the operand is not rank 2.
            ShapeMismatchError: If the operand is not square.
            ValueError: If the operand is an input node that is not positive-definite.
        """
        (operand,) = inputs
        where = describe(operand.display_id)
        shape = infer_cholesky(operand.output_shape, where=where)
        if isinstance(operand, InitNode) and operand.distribution != "eye" and shape[0] >= 2:
            raise ValueError(
                f"cholesky: a {operand.distribution!r} input is not positive-definite; "
                f"factor X.T @ X plus a multiple of an 'eye' input instead ({where})"
            )
        return shape, operand.dtype

    def _payload(self) -> JsonDict:
        """Return no op-specific fields.

        Returns:
            An empty mapping; ``cholesky`` carries only the common node fields.
        """
        return {}

    def est_flops(self) -> float:
        """Return the cost of a dense factorization.

        Returns:
            ``n**3 / 3``.
        """
        return flops_cholesky(self._output_shape)


class SolveTriangularNode(Node):
    """Solution ``x`` of ``L x = b``, or of ``L.T x = b`` when ``transpose`` is set.

    ``L`` is always lower-triangular. ``transpose`` exists so a Cholesky solve needs neither an
    explicit transpose node nor an upper-triangular kernel.
    """

    OP: ClassVar[OpName] = "solve_triangular"

    def __init__(
        self,
        matrix: Node,
        rhs: Node,
        transpose: bool = False,
        *,
        name: str | None = None,
        label: str | None = None,
    ) -> None:
        """Solve a lower-triangular system.

        Args:
            matrix: Square lower-triangular matrix ``L``.
            rhs: Right-hand side ``b``, a vector or a matrix of columns.
            transpose: Solve against ``L.T`` instead of ``L``.
            name: Optional explicit node ID.
            label: Optional free-form annotation emitted as the schema's ``label``.

        Raises:
            TypeError: If ``transpose`` is not a ``bool``.
            DimensionalityError: If ``matrix`` is not rank 2, or ``rhs`` is not rank 1 or 2.
            ShapeMismatchError: If ``matrix`` is not square, or the leading extents disagree.
            ValueError: If ``name`` is not a legal node ID.
        """
        if not isinstance(transpose, bool):
            raise TypeError(f"transpose must be a bool, got {type(transpose).__name__}")
        self._transpose = transpose
        operands = (matrix, rhs)
        output_shape, dtype = self._infer(operands)
        super().__init__(operands, output_shape, dtype, name=name, label=label)

    @property
    def transpose(self) -> bool:
        """Whether the system solved is ``L.T x = b`` rather than ``L x = b``."""
        return self._transpose

    def _infer(self, inputs: tuple[Node, ...]) -> tuple[Shape, DType]:
        """Resolve the solution's shape and the promoted dtype.

        Args:
            inputs: The matrix and right-hand-side nodes.

        Returns:
            The right-hand side's shape and the promoted dtype.

        Raises:
            DimensionalityError: If an operand has an unsupported rank.
            ShapeMismatchError: If the matrix is not square, or the leading extents disagree.
        """
        matrix, rhs = inputs
        where = describe(matrix.display_id, rhs.display_id)
        shape = infer_solve_triangular(matrix.output_shape, rhs.output_shape, where=where)
        return shape, promote(matrix.dtype, rhs.dtype)

    def _payload(self) -> JsonDict:
        """Return the solve-specific schema field.

        Returns:
            The required ``transpose`` flag, emitted even when false.
        """
        return {"transpose": self._transpose}

    def est_flops(self) -> float:
        """Return the cost of a dense triangular solve.

        Returns:
            ``n * prod(rhs.output_shape)``.
        """
        matrix, rhs = self._inputs
        return flops_solve_triangular(matrix.output_shape, rhs.output_shape)
