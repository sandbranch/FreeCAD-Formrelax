"""Goal base class and the helpers every goal shares.

A goal contributes, for the current positions ``x`` (shape (N, 3)):

* a force on each particle it touches (added into ``force``), and
* a stiffness estimate per particle (added into ``stiffness``), an upper
  bound on how strongly that force changes as the particle moves. The
  solver uses it only to choose fictitious masses that keep the explicit
  time stepping stable; it never changes the equilibrium shape.

Goals work on whole index arrays at once, so there are no per-element
Python loops in the solver's hot path.
"""

from __future__ import annotations

import numpy as np

_REGISTRY: dict[str, type] = {}


def register(cls):
    """Class decorator: make a goal type known to :func:`goal_from_dict`."""
    _REGISTRY[cls.__name__] = cls
    return cls


def goal_from_dict(data: dict) -> "Goal":
    kind = data.get("type")
    if kind not in _REGISTRY:
        raise ValueError(f"unknown goal type {kind!r}")
    return _REGISTRY[kind].from_dict(data)


def scatter_add(out: np.ndarray, idx: np.ndarray, values: np.ndarray) -> None:
    """``out[idx] += values`` with repeated indices summed (vectorised).

    ``np.bincount`` is used instead of ``np.add.at`` because it is several
    times faster for this pattern.
    """
    n = out.shape[0]
    if np.iscomplexobj(values):  # complex step derivatives in the tests
        scatter_add(out.real, idx, values.real)
        scatter_add(out.imag, idx, values.imag)
    elif out.ndim == 1:
        out += np.bincount(idx, weights=values, minlength=n)
    else:
        for c in range(out.shape[1]):
            out[:, c] += np.bincount(idx, weights=values[:, c], minlength=n)


def _scatter_block(out: np.ndarray, idx: np.ndarray, blocks: np.ndarray) -> None:
    """``out[idx] += blocks`` for (N, 3, 3) ``out`` and (k, 3, 3) ``blocks``."""
    n = out.shape[0]
    flat = blocks.reshape(len(blocks), 9)
    acc = out.reshape(n, 9)
    for c in range(9):
        acc[:, c] += np.bincount(idx, weights=flat[:, c], minlength=n)


def _norm(v: np.ndarray) -> np.ndarray:
    """Row norms of (k, 3) ``v``; analytic in ``v``, so complex step derivatives work through it."""
    return np.sqrt(np.einsum("ij,ij->i", v, v))


def _broadcast(value, n: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    return arr.reshape(n).copy()


class Goal:
    """Base class. Subclasses implement :meth:`accumulate` and serialisation."""

    #: True for goals that tie particles to fixed space (anchors), so the
    #: solver knows the system is held and keeps its rigid body modes.
    supports = False

    #: False for goals whose forces keep their direction when the body
    #: rotates (loads, gravity): Newton steps then do not treat rotations
    #: that the supports allow as free (see formrelax.newton).
    turns_with_body = True

    #: True when the forces are exactly minus the gradient of :meth:`energy`.
    #: When every goal of a system is, Newton steps may also be accepted on a
    #: lower total energy (see :func:`formrelax.relax`).
    variational = False

    #: True for goals that implement :meth:`accumulate_block`.
    block_stiffness = False

    def bind(self, system) -> None:
        """Called once by the solver before iterating. Default: nothing."""

    def hard_fixed(self):
        """Return ``(indices, targets)`` the solver must hold exactly, or None."""
        return None

    def hard_projection(self):
        """Return ``(indices, origins, P)`` for particles confined to affine subspaces, or None.

        ``P`` has shape (k, 3, 3): for each listed particle, the orthogonal
        projector onto the directions it may move in. The solver keeps
        ``x = origin + P (x - origin)`` and removes the forbidden part of
        the residual force and velocity (the support reaction).
        """
        return None

    def constraint(self, x: np.ndarray):
        """Exact scalar equality constraints ``c(x) = 0``, or None.

        Return ``(c, G)`` with ``c`` shape (k,) and ``G = dc/dx`` shape
        (k, N, 3). The solver keeps the free particles on ``c = 0`` (Newton
        steps along ``G`` after every move) and removes the part of every
        residual and velocity along ``G``; the removed force is
        ``sum lambda_k G_k``, reported back through
        :meth:`constraint_reaction`. Scale ``c`` to order one (the solver
        stops correcting at ``|c| < 1e-13``).
        """
        return None

    def constraint_reaction(self, x: np.ndarray, multipliers: np.ndarray, stiffness: np.ndarray) -> None:
        """Receive the multipliers of :meth:`constraint` and add the reaction's stiffness bound."""

    def accumulate(self, x: np.ndarray, force: np.ndarray, stiffness: np.ndarray) -> None:
        raise NotImplementedError

    def jacobian(self, x: np.ndarray):
        """Analytic force Jacobian ``dF/dx`` for Newton steps, or None.

        Return ``(rows, cols, values)`` COO triplets in flat coordinates
        (particle ``i``, axis ``d`` is ``3 i + d``), optionally with a fourth
        item: a list of ``(u, w)`` flat vectors adding the low rank terms
        ``u w^T`` (for a global coupling such as a gas pressure).
        Goals that do not override this get finite differences over their
        :meth:`stencil`.
        """
        return None

    def stencil(self):
        """Particle groups whose forces depend on each other, shape (m, k), or None.

        The force on any particle of a group may depend on the positions of
        every particle of that group, and on nothing else. Used to colour
        the finite difference Jacobian; None means unknown (no Newton step).
        """
        return None

    def constraint_hessian(self, x: np.ndarray, multipliers: np.ndarray):
        """``sum_k multipliers_k d^2 c_k / dx^2`` as COO triplets, or None (for :meth:`constraint`)."""
        return None

    def accumulate_block(self, x, force, stiffness, block) -> None:
        """Like :meth:`accumulate`, but may add 3x3 stiffness blocks, shape (N, 3, 3), into ``block``.

        Each particle's block must bound (in the Loewner order, like the
        scalar stiffness bounds the eigenvalues) the diagonal block of the
        goal's element stiffnesses it touches, so that the solver's block
        masses stay stable. Scalar contributions may still go into
        ``stiffness`` (they count as ``s * I``).
        """
        self.accumulate(x, force, stiffness)

    def energy(self, x: np.ndarray) -> float:
        """Potential energy of this goal at ``x`` (used for diagnostics and tests)."""
        return 0.0

    def to_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, data: dict) -> "Goal":
        raise NotImplementedError
