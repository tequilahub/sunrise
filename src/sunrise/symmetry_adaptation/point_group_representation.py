"""Representations of point groups: how each symmetry operation acts on a kind of state (3D vectors, orbitals, wavefunctions)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Generic, TypeVar

import numpy
from numpy.typing import NDArray

from .point_group import PointGroup

T = TypeVar(
    "T"
)  # The type of the symmetry operation representation, e.g. a 3x3 matrix.
S = TypeVar(
    "S"
)  # The corresponding state that the symmetry operation acts on, e.g. a 3D vector.


@dataclass(frozen=True)
class PointGroupRepresentation(Generic[T, S]):
    """A representation of a point group: how each symmetry operation acts on a kind of state.

    Parameters
    ----------
    operations : dict of str to T
        Representation of each operation (e.g. a 3x3 matrix), keyed by its label.
    application_function : callable
        ``f(op, state)`` applying an operation to a state. Default is ``op @ state``.
    is_close_function : callable
        ``f(state1, state2)`` telling whether two states are equal. Default is ``numpy.isclose(...).all()``.

    See Also
    --------
    QuantumChemistryBase.mo_representation : The operations acting on the molecular orbitals.
    """

    operations: dict[str, T]
    application_function: Callable[[T, S], S] = lambda op, state: op @ state
    is_close_function: Callable[[S, S], bool] = lambda state1, state2: numpy.isclose(
        state1, state2
    ).all()

    def apply(self, operation: T, state: S) -> S:
        """Apply a symmetry operation to a state and return the new state.

        Parameters
        ----------
        operation : T
            Symmetry operation, e.g. a value of ``operations``.
        state : S
            State the operation acts on.

        Returns
        -------
        S

        Examples
        --------
        >>> rep = mol.mo_representation()
        >>> rep.apply(rep.operations["i"], wfn)
        """

        return self.application_function(operation, state)

    def character_vector(self, state: S) -> NDArray[numpy.complex128]:
        r"""Return the expectation values :math:`\langle state|O|state \rangle` of the operations, one per operation.

        For a state of a one-dimensional irrep these are its characters, either 1 or -1.

        Parameters
        ----------
        state : S
            State with an ``inner`` product, e.g. a ``tq.QubitWaveFunction``.

        Returns
        -------
        numpy.ndarray
        """

        return numpy.array(
            [state.inner(self.apply(op, state)).real for op in self.operations.values()]
        )

    @classmethod
    def get_geometric_representation(
        cls, pg: PointGroup, geometry: list | None = None
    ) -> PointGroupRepresentation[NDArray[numpy.complex128], NDArray[numpy.complex128]]:
        """Return the geometric representation of a point group: 3x3 matrices acting on 3D vectors.

        The matrices are written for the standard orientation of the point group, with the principal
        axis along z (for ``Td`` the C3 axes lie along the cube body diagonals, e.g. (1, 1, 1), and the S4
        axes along x, y and z). If the geometry of a molecule is given, they are rotated onto the
        symmetry axes of the molecule. The given orientation is kept if it is the standard one,
        otherwise the symmetry axes are searched among the directions of the atoms, of the sums and of
        the cross products of their positions, and the principal axes of the geometry. The directions of
        the atoms are tried first, so the x-axis passes through an atom when the point group allows it
        (e.g. the C2' axes of D6h through the atoms of benzene), which fixes labels like B1/B2.

        Parameters
        ----------
        pg : PointGroup
        geometry : list, optional
            Molecular geometry, e.g. ``[("H", (0.0, 0.0, 0.35)), ("H", (0.0, 0.0, -0.35))]``.

        Returns
        -------
        PointGroupRepresentation

        Raises
        ------
        ValueError
            If an operation of ``pg`` is not supported.
        """

        operation_dict: dict[str, NDArray[numpy.float64]] = {
            "E": numpy.eye(3),
            "i": -1 * numpy.eye(3),
            "C2z": numpy.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),
            "C2x": numpy.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]),
            "C2y": numpy.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
            "sz": numpy.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]]),
            "sy": numpy.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
            "sx": numpy.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            # --- operations beyond the Abelian groups, needed for D4h ---
            # Fourfold rotations about z, and the S4 improper rotations.
            "C4": numpy.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            "C4^3": numpy.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
            "S4": numpy.array([[0, -1, 0], [1, 0, 0], [0, 0, -1]]),
            "S4^3": numpy.array([[0, 1, 0], [-1, 0, 0], [0, 0, -1]]),
            # Twofold axes along the diagonals y = x and y = -x.
            "C2a": numpy.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]),
            "C2b": numpy.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]),
            # Mirror planes containing z and the diagonals.
            "sda": numpy.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]),
            "sdb": numpy.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]]),
            # --- D6h and D8h: rotation by theta about z, followed by the signs of (x, y, z):
            # C_n [1, 1, 1], S_n [1, 1, -1], C2 about the in-plane axis at angle theta / 2
            # [1, -1, -1], mirror plane containing z and the direction at theta / 2 [1, -1, 1] ---
            **{
                label: numpy.array(
                    [
                        [numpy.cos(theta), -numpy.sin(theta), 0.0],
                        [numpy.sin(theta), numpy.cos(theta), 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                )
                * signs
                for label, theta, signs in [
                    # D6h: for a hexagon whose atoms sit at 0, 60, ... 300 degrees, C2' passes
                    # through opposite vertices (0, 60, 120 degrees) and C2'' through opposite
                    # edge midpoints (30, 90, 150 degrees); sigma_v contains the atoms, sigma_d
                    # bisects them
                    ("C6", numpy.pi / 3, [1, 1, 1]),
                    ("C6^5", -numpy.pi / 3, [1, 1, 1]),
                    ("C3", 2 * numpy.pi / 3, [1, 1, 1]),
                    ("C3^2", -2 * numpy.pi / 3, [1, 1, 1]),
                    ("S6", numpy.pi / 3, [1, 1, -1]),
                    ("S6^5", -numpy.pi / 3, [1, 1, -1]),
                    ("S3", 2 * numpy.pi / 3, [1, 1, -1]),
                    ("S3^5", -2 * numpy.pi / 3, [1, 1, -1]),
                    ("C2'1", 0.0, [1, -1, -1]),
                    ("C2'2", 2 * numpy.pi / 3, [1, -1, -1]),
                    ("C2'3", 4 * numpy.pi / 3, [1, -1, -1]),
                    ("C2''1", numpy.pi / 3, [1, -1, -1]),
                    ("C2''2", numpy.pi, [1, -1, -1]),
                    ("C2''3", 5 * numpy.pi / 3, [1, -1, -1]),
                    ("sv1", 0.0, [1, -1, 1]),
                    ("sv2", 2 * numpy.pi / 3, [1, -1, 1]),
                    ("sv3", 4 * numpy.pi / 3, [1, -1, 1]),
                    ("sd1", numpy.pi / 3, [1, -1, 1]),
                    ("sd2", numpy.pi, [1, -1, 1]),
                    ("sd3", 5 * numpy.pi / 3, [1, -1, 1]),
                    # D8h: for an octagon whose atoms sit at 0, 45, ... 315 degrees, C2' and
                    # sigma_v are C2x, C2a, C2y, C2b and sy, sda, sx, sdb from D4h; C2'' and
                    # sigma_d lie between the atoms (22.5, 67.5, 112.5, 157.5 degrees)
                    ("C8", numpy.pi / 4, [1, 1, 1]),
                    ("C8^7", -numpy.pi / 4, [1, 1, 1]),
                    ("C8^3", 3 * numpy.pi / 4, [1, 1, 1]),
                    ("C8^5", -3 * numpy.pi / 4, [1, 1, 1]),
                    ("S8", numpy.pi / 4, [1, 1, -1]),
                    ("S8^7", -numpy.pi / 4, [1, 1, -1]),
                    ("S8^3", 3 * numpy.pi / 4, [1, 1, -1]),
                    ("S8^5", -3 * numpy.pi / 4, [1, 1, -1]),
                    ("C2c", numpy.pi / 4, [1, -1, -1]),
                    ("C2d", 3 * numpy.pi / 4, [1, -1, -1]),
                    ("C2e", 5 * numpy.pi / 4, [1, -1, -1]),
                    ("C2f", 7 * numpy.pi / 4, [1, -1, -1]),
                    ("sdc", numpy.pi / 4, [1, -1, 1]),
                    ("sdd", 3 * numpy.pi / 4, [1, -1, 1]),
                    ("sde", 5 * numpy.pi / 4, [1, -1, 1]),
                    ("sdf", 7 * numpy.pi / 4, [1, -1, 1]),
                ]
            },
            # --- Td: threefold axes along the body diagonals (1, 1, 1), (-1, -1, 1),
            # (-1, 1, -1) and (1, -1, -1), S4 about x and y ---
            # Mirror planes containing y (x = z, x = -z) and x (y = z, y = -z).
            "C3a": numpy.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
            "C3a^2": numpy.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
            "C3b": numpy.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]),
            "C3b^2": numpy.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]),
            "C3c": numpy.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]),
            "C3c^2": numpy.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]),
            "C3d": numpy.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]),
            "C3d^2": numpy.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]),
            "S4x": numpy.array([[-1, 0, 0], [0, 0, -1], [0, 1, 0]]),
            "S4x^3": numpy.array([[-1, 0, 0], [0, 0, 1], [0, -1, 0]]),
            "S4y": numpy.array([[0, 0, 1], [0, -1, 0], [-1, 0, 0]]),
            "S4y^3": numpy.array([[0, 0, -1], [0, -1, 0], [1, 0, 0]]),
            "sdy1": numpy.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]),
            "sdy2": numpy.array([[0, 0, -1], [0, 1, 0], [-1, 0, 0]]),
            "sdx1": numpy.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]),
            "sdx2": numpy.array([[1, 0, 0], [0, 0, -1], [0, -1, 0]]),
            # --- Oh: fourfold axes along x and y, twofold face diagonals in the
            # xz- and yz-planes (perpendicular to sdy1, sdy2, sdx1, sdx2) and the S6
            # about the body diagonals (the C3 of Td times the inversion) ---
            "C4x": numpy.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
            "C4x^3": numpy.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
            "C4y": numpy.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
            "C4y^3": numpy.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
            "C2dy1": numpy.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]]),
            "C2dy2": numpy.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]]),
            "C2dx1": numpy.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]]),
            "C2dx2": numpy.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]),
            "S6a": numpy.array([[0, -1, 0], [0, 0, -1], [-1, 0, 0]]),
            "S6a^5": numpy.array([[0, 0, -1], [-1, 0, 0], [0, -1, 0]]),
            "S6b": numpy.array([[0, -1, 0], [0, 0, 1], [1, 0, 0]]),
            "S6b^5": numpy.array([[0, 0, 1], [-1, 0, 0], [0, 1, 0]]),
            "S6c": numpy.array([[0, 1, 0], [0, 0, 1], [-1, 0, 0]]),
            "S6c^5": numpy.array([[0, 0, -1], [1, 0, 0], [0, 1, 0]]),
            "S6d": numpy.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]]),
            "S6d^5": numpy.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]]),
        }

        operations: dict[str, NDArray[numpy.complex128]] = {}
        for op in pg.character_table.operation_symbols:
            if op not in operation_dict:
                raise ValueError(
                    f"Operation {op} not found. The supported operations are {list(operation_dict.keys())}."
                )

            operations[op] = operation_dict[op]

        if geometry is None:
            return PointGroupRepresentation(operations)

        coordinates = numpy.array([atom[1] for atom in geometry], dtype=float)
        coordinates -= numpy.mean(coordinates, axis=0)
        names = numpy.array([atom[0] for atom in geometry])
        same_atom = names[:, None] == names[None, :]
        standard = numpy.array(list(operations.values()), dtype=float)

        # candidate axes, normalized and without duplicates up to the sign, in this order
        i, j = numpy.triu_indices(len(coordinates), k=1)
        directions = numpy.vstack(
            [
                coordinates,
                coordinates[i] + coordinates[j],
                numpy.cross(coordinates[i], coordinates[j]),
                numpy.eye(3),
                # the C3 axis if no atom lies on it, e.g. in a prism
                numpy.linalg.eigh(coordinates.T @ coordinates)[1].T,
            ]
        )
        norms = numpy.linalg.norm(directions, axis=1)
        directions = directions[norms > 1e-4] / norms[norms > 1e-4, None]
        first = numpy.argmax(numpy.abs(directions) > 1e-6, axis=1)
        signs = numpy.sign(directions[numpy.arange(len(directions)), first])
        directions = directions * signs[:, None]
        # the rounding only finds the duplicates, the axes themselves are kept exact
        _, index = numpy.unique(numpy.round(directions, 6), axis=0, return_index=True)
        directions = directions[numpy.sort(index)]

        # the frame has the x, y and z axes of the standard orientation as rows, the first one is the given orientation
        for z in numpy.vstack([[0.0, 0.0, 1.0], directions]):
            z = z / numpy.linalg.norm(z)
            x_axes = numpy.vstack([[1.0, 0.0, 0.0], directions])
            x_axes = x_axes - numpy.outer(x_axes @ z, z)
            norms = numpy.linalg.norm(x_axes, axis=1)
            for x in x_axes[norms > 1e-4] / norms[norms > 1e-4, None]:
                frame = numpy.array([x, numpy.cross(z, x), z])
                rotated = frame.T @ standard @ frame
                # every atom has to be moved onto an atom of the same element by every operation
                moved = coordinates @ rotated.transpose(0, 2, 1)
                distances = numpy.linalg.norm(
                    moved[:, :, None, :] - coordinates[None, None, :, :], axis=3
                )
                if numpy.all(numpy.any((distances < 1e-4) & same_atom, axis=2)):
                    return PointGroupRepresentation(dict(zip(operations, rotated)))

        raise ValueError(
            f"The molecule has no orientation in which the operations of {pg.schoenflies_label} are symmetries."
        )


def detect_point_group(
    names: list[str], coordinates: NDArray[numpy.float64], tolerance: float
) -> PointGroup | None:
    """Return the non-Abelian point group of a molecule that is not linear, None if sunrise does not define it.

    The operations that map the nuclei onto each other are compared with the ones of each group. PySCF misses
    axes and mirrors that do not pass through an atom, e.g. in rings with alternating distances.

    Parameters
    ----------
    names : list of str
        Name of each atom, only atoms with the same name are mapped onto each other.
    coordinates : numpy.ndarray
        Positions of the atoms, one row per atom.
    tolerance : float
        Largest distance between a moved atom and the atom it is mapped onto.
    """
    x = coordinates - numpy.mean(coordinates, axis=0)
    same_atom = numpy.equal.outer(names, names)

    # an operation is fixed by the images i, j of two atoms a, b not in line with the center, up to a reflection
    a = numpy.argmax(numpy.linalg.norm(x, axis=1))
    b = numpy.argmax(numpy.linalg.norm(numpy.cross(x[a], x), axis=1))
    inverse = numpy.linalg.inv([x[a], x[b], numpy.cross(x[a], x[b])])
    operations = []
    for i, j, sign in product(range(len(x)), range(len(x)), (1, -1)):
        op = inverse @ numpy.array([x[i], x[j], sign * numpy.cross(x[i], x[j])])
        if numpy.allclose(op @ op.T, numpy.eye(3), atol=1e-3):
            distances = numpy.linalg.norm((x @ op)[:, None] - x, axis=2)
            if ((distances < tolerance) & same_atom).any(axis=1).all():
                operations.append(op)

    def kinds(operations):
        # determinant and trace tell the kind of an operation, e.g. a mirror or a rotation by 120 degrees
        return sorted(
            (round(numpy.linalg.det(R)), round(numpy.trace(R), 1)) for R in operations
        )

    for pg in vars(PointGroup).values():
        if isinstance(pg, PointGroup):
            standard = PointGroupRepresentation.get_geometric_representation(pg)
            if kinds(operations) == kinds(standard.operations.values()):
                return pg
    return None
