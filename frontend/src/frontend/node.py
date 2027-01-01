"""The :class:`Node`: one operation in a DAG, and the operators that combine nodes.

A node records an operation, its operands, and the shape and dtype of its result. It holds no data
and never computes anything. Combining nodes creates new nodes that point at their operands, and
those pointers are the edges of the DAG::

    a = init((64, 32), seed=1)
    b = init((32, 16), seed=2)
    c = a @ b  # a dot_product node whose inputs are a and b

A node knows nothing about the graph it will end up in. :class:`~frontend.graph.Graph` starts from
the outputs and follows the pointers back.
"""

import functools
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from typing import Final, TypeGuard

from frontend.dtypes import DType, JsonDict, OpName, Shape

NODE_ID_PATTERN: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
"""What the schema allows as a node ID."""

MAX_LABEL_LENGTH: Final = 128
"""Longest label the schema allows."""

_sequence = count()
_label_path: ContextVar[tuple[str, ...]] = ContextVar("label_path", default=())


@contextmanager
def label(text: str) -> Iterator[None]:
    """Label every node created inside a ``with`` block, for traces and visualizations.

    Labels nest, so a node created by ``rolling_mean`` inside ``with label("signal_3")`` is
    labelled ``signal_3/rolling_mean``. They never affect results and need not be unique.

    Do not ``yield`` from inside the block in a generator: the label would stay active in the
    caller's code.

    Args:
        text: Label to add.

    Yields:
        Nothing.

    Raises:
        ValueError: If ``text`` is empty.
    """
    if not text:
        raise ValueError("a label must not be empty")
    token = _label_path.set((*_label_path.get(), text))
    try:
        yield
    finally:
        _label_path.reset(token)


def composite[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Mark a function that builds its result from several nodes.

    Every node it creates is labelled with the function's name.

    Args:
        function: Function to wrap.

    Returns:
        The wrapped function.
    """

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with label(function.__name__):
            return function(*args, **kwargs)

    return wrapper


def is_number(value: object) -> TypeGuard[float]:
    """Return whether a value is a real Python number.

    Args:
        value: Value to check.

    Returns:
        ``True`` for an ``int`` or ``float``. ``bool`` does not count, although Python makes it a
        kind of ``int``: ``a * True`` is always a mistake.
    """
    return isinstance(value, int | float) and not isinstance(value, bool)


def is_integer(value: object) -> TypeGuard[int]:
    """Return whether a value is a Python integer and not a ``bool``.

    Args:
        value: Value to check.

    Returns:
        ``True`` for an ``int`` other than ``True`` and ``False``.
    """
    return isinstance(value, int) and not isinstance(value, bool)


class Node:
    """One operation in a DAG.

    Create inputs with :func:`~frontend.primitives.init` and everything else with operators and
    functions, never by calling ``Node`` directly.

    Nodes are compared by identity: two nodes that compute the same thing are still two nodes, and
    the engine runs both.

    Attributes:
        op: Name of the operation.
        inputs: Operand nodes, in order.
        shape: Shape of the result.
        dtype: Element type of the result.
        fields: Settings of the operation, such as the factor of a ``scale``.
        est_flops: Estimated number of arithmetic operations. A count, not a time.
        label: Where the node came from, or ``None``. See :func:`label`.
    """

    __array_ufunc__ = None
    """Makes ``node + numpy_array`` a ``TypeError``. NumPy would otherwise build an object array."""

    def __init__(
        self,
        op: OpName,
        inputs: Sequence["Node"],
        shape: Shape,
        dtype: DType,
        *,
        fields: JsonDict | None = None,
        est_flops: float,
    ) -> None:
        """Record one operation. The caller has already checked the operands.

        Args:
            op: Name of the operation.
            inputs: Operand nodes, in order.
            shape: Shape of the result.
            dtype: Element type of the result.
            fields: Settings of the operation, exactly as the schema names them.
            est_flops: Estimated number of arithmetic operations.
        """
        self.op = op
        self.inputs = tuple(inputs)
        self.shape = shape
        self.dtype = dtype
        self.fields = fields or {}
        self.est_flops = est_flops
        self.label = "/".join(_label_path.get())[:MAX_LABEL_LENGTH] or None
        self.sequence = next(_sequence)
        self._name: str | None = None

    @property
    def name(self) -> str | None:
        """The ID chosen with :meth:`named`, or ``None``."""
        return self._name

    def named(self, name: str) -> "Node":
        """Give this node an ID of your choice, so it is easy to find in logs and results.

        Args:
            name: Letters, digits, ``_``, ``.`` and ``-``, starting with a letter or ``_``; at most
                64 characters. Must be unique within a graph.

        Returns:
            This same node, so the call can end an expression.

        Raises:
            ValueError: If the name is not legal, or the node already has a different one.
        """
        if not NODE_ID_PATTERN.fullmatch(name):
            raise ValueError(f"name must match {NODE_ID_PATTERN.pattern!r}, got {name!r}")
        if self._name not in (None, name):
            raise ValueError(f"node is already named {self._name!r}, cannot rename it {name!r}")
        self._name = name
        return self

    def __repr__(self) -> str:
        """Return the node's name or a temporary one, with its shape and dtype."""
        return f"<{self._name or f'{self.op}_{self.sequence}'} {self.shape} {self.dtype}>"

    # Elementwise arithmetic. Shapes must match exactly: there is no broadcasting between nodes.
    # A Python number is allowed anywhere and applies to every element.

    def __add__(self, other: "Node | float") -> "Node":
        """Add elementwise. 1 node, or 3 when ``other`` is a number."""
        if is_number(other):
            other = _filled_like(self, other)
        return primitives.add(self, other) if isinstance(other, Node) else NotImplemented

    __radd__ = __add__

    def __sub__(self, other: "Node | float") -> "Node":
        """Subtract elementwise. 2 nodes, or 3 when ``other`` is a number."""
        if is_number(other):
            return self + -other
        return self + -other if isinstance(other, Node) else NotImplemented

    def __rsub__(self, other: float) -> "Node":
        """Subtract from a number, as in ``1 - x``. 4 nodes."""
        return -self + other if is_number(other) else NotImplemented

    def __neg__(self) -> "Node":
        """Negate. 1 node."""
        return primitives.scale(self, -1.0)

    def __mul__(self, other: "Node | float") -> "Node":
        """Multiply elementwise, never as matrices. 1 node."""
        if is_number(other):
            return primitives.scale(self, other)
        return primitives.multiply(self, other) if isinstance(other, Node) else NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other: "Node | float") -> "Node":
        """Divide elementwise. 1 node. Guard divisors that could be zero in the data."""
        if is_number(other):
            return primitives.scale(self, _reciprocal(other))
        return primitives.divide(self, other) if isinstance(other, Node) else NotImplemented

    def __rtruediv__(self, other: float) -> "Node":
        """Divide a number by this node, as in ``1 / x``. 3 nodes."""
        return _filled_like(self, other) / self if is_number(other) else NotImplemented

    def __mod__(self, modulus: float) -> "Node":
        """Take the remainder by a positive number, in ``[0, modulus)``. 1 node."""
        return primitives.mod(self, modulus) if is_number(modulus) else NotImplemented

    def __pow__(self, exponent: int) -> "Node":
        """Raise elementwise to an integer power of 0 or more, by repeated squaring.

        ``x ** 1`` is ``x`` itself and ``x ** 0`` is a tensor of ones that does not depend on
        ``x``. See :func:`repeated_squaring` for the number of nodes.
        """
        if not is_integer(exponent):
            return NotImplemented
        if exponent == 0:
            return primitives.init(self.shape, seed=0, dtype=self.dtype, distribution="ones")
        return repeated_squaring(self, exponent, primitives.multiply)

    # Matrices.

    def __matmul__(self, other: "Node") -> "Node":
        """Multiply as matrices or vectors. 1 node."""
        return primitives.dot_product(self, other) if isinstance(other, Node) else NotImplemented

    @property
    def T(self) -> "Node":  # noqa: N802 - the NumPy spelling
        """The transpose of this matrix. 1 node each time, so keep a reference to reuse it."""
        return primitives.transpose(self)

    # Indexing.

    def __getitem__(self, index: "slice | tuple[slice, ...]") -> "Node":
        """Select ranges, as in ``x[10:20]`` or ``x[:, :5]``. 1 node per axis with a bound.

        The number of dimensions never changes, so row 3 is ``x[3:4]``. Negative bounds count from
        the end.

        Raises:
            TypeError: If the index is not made of ranges with step 1.
            DimensionalityError: If there are more ranges than dimensions.
            ShapeMismatchError: If a range is empty or reaches outside the tensor.
        """
        result = self
        for axis, item in enumerate(index if isinstance(index, tuple) else (index,)):
            if not isinstance(item, slice) or item.step not in (None, 1):
                raise TypeError(f"index with ranges such as x[2:5] or x[3:4], got {item!r}")
            if item.start is None and item.stop is None and axis < len(self.shape):
                continue
            extent = self.shape[axis] if axis < len(self.shape) else 0
            start = 0 if item.start is None else item.start
            stop = extent if item.stop is None else item.stop
            result = primitives.slice_axis(
                result,
                start + extent if start < 0 else start,
                stop + extent if stop < 0 else stop,
                axis,
            )
        return result


def _reciprocal(number: float) -> float:
    """Invert a number, always with Python's rules.

    Args:
        number: The number. NumPy's floats would only warn about a division by 0.

    Returns:
        ``1 / number``.

    Raises:
        ZeroDivisionError: If ``number`` is 0.
        ValueError: If ``number`` is an integer too large for a float.
    """
    try:
        return 1.0 / float(number)
    except OverflowError:
        raise ValueError(f"divisor is too large for a float, got {number!r}") from None


def _filled_like(node: Node, value: float) -> Node:
    """Build a tensor holding one value everywhere. 2 nodes.

    Args:
        node: Node whose shape and dtype to copy.
        value: The value.

    Returns:
        The filled tensor.
    """
    ones = primitives.init(node.shape, seed=0, dtype=node.dtype, distribution="ones")
    return primitives.scale(ones, value)


def repeated_squaring(base: Node, exponent: int, combine: Callable[[Node, Node], Node]) -> Node:
    """Combine ``exponent`` copies of a node using few steps, one after another.

    Takes ``floor(log2(exponent)) + popcount(exponent) - 1`` steps: 10 for an exponent of 1024.

    Args:
        base: Node to raise to a power.
        exponent: Integer of at least 1. Callers handle 0 themselves.
        combine: Associative step, such as ``multiply``.

    Returns:
        The power. ``base`` itself when ``exponent`` is 1.

    Raises:
        ValueError: If ``exponent`` is not an integer of at least 1.
    """
    if not is_integer(exponent) or exponent < 1:
        raise ValueError(f"exponent must be a non-negative integer, got {exponent!r}")
    result = base
    for bit in f"{exponent:b}"[1:]:
        result = combine(result, result)
        if bit == "1":
            result = combine(result, base)
    return result


# Node's operators call the primitives and the primitives return nodes, so the two modules need each
# other. Importing here, after Node exists, is what makes that work.
from frontend import primitives  # noqa: E402
