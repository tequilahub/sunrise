"""Implementation classes of the fermionic gates stored in an ``FCircuit``, including their drawing routines."""

from __future__ import annotations

import numbers
import typing
from copy import deepcopy
from math import pi

from tequila import TequilaException, assign_variable
from tequila.objective.objective import FixedVariable, Variable

from sunrise.graphical.core.shape import Polygon

# Spin orientation convention: up = ▲ (tip up), down = ▼ (tip down)
SPIN_SHAPES = {0: Polygon(3), 1: Polygon(-3)}


class FGateImpl:
    """Base class of fermionic gates.

    A gate is a list of excitations; each excitation is a list of ``(from, to)``
    spin orbital pairs sharing one angle.

    Parameters
    ----------
    indices : list or tuple
        Either one pair ``(0, 2)``, a list of pairs ``[(0, 2), (1, 3)]`` (one excitation)
        or a list of such lists (several excitations).
    variables : str or float or tq.Variable, optional
        One angle per excitation.
    reordered : bool, optional
        True if indices use up-then-down ordering, False (default) for interleaved ordering.
    """

    def __init__(
        self,
        indices: list | tuple | None,
        variables: typing.Hashable
        | numbers.Real
        | Variable
        | FixedVariable
        | None = None,
        reordered: bool = False,
    ):
        self.reordered = reordered
        self._indices = indices
        self.variables = variables
        self._name = "GenericFermionic"
        self.verify()

    @property
    def name(self):
        """str : name of the gate type."""
        return self._name

    def is_controlled(self):
        """Return False; controlled fermionic gates are not supported yet."""
        return False  # TODO: at some point we should

    def to_upthendown(self, norb: int):
        """Convert the indices in place to up-then-down ordering for ``norb`` spatial orbitals and return the gate."""
        if not self.reordered:
            self._indices = [
                [
                    (
                        idx[0] // 2 + (idx[0] % 2) * norb,
                        idx[1] // 2 + (idx[1] % 2) * norb,
                    )
                    for idx in gate
                ]
                for gate in self._indices
            ]
            self.reordered = True
        return self

    def to_udud(self, norb: int):
        """Convert the indices in place to interleaved up/down ordering for ``norb`` spatial orbitals and return the gate."""
        if self.reordered:
            self._indices = [
                [
                    (
                        2 * (idx[0] % norb) + (idx[0] >= norb),
                        2 * (idx[1] % norb) + (idx[1] >= norb),
                    )
                    for idx in gate
                ]
                for gate in self._indices
            ]
            self.reordered = False
        return self

    def __str__(self):
        return f"{self.name}(indices = {self.indices} ,variables = {self.variables!r})"

    def __repr__(self) -> str:
        return self.__str__()

    def __eq__(self, other) -> bool:
        if self.name != other.name:
            return False
        if self.reordered != other.reordered:
            return False
        if self.variables != other.variables:
            return False
        return self.indices == other.indices

    def is_parameterized(self) -> bool:
        """Return True if the angle is not a fixed number."""
        return not isinstance(self.variables, (FixedVariable, numbers.Number))

    @property
    def indices(self):
        """list of list of tuple of int : excitation indices, one list of ``(from, to)`` pairs per excitation."""
        return self._indices

    @indices.setter
    def indices(self, indices):
        self._indices = indices

    def extract_variables(self) -> list[Variable]:
        """Return the variables of the gate as a list (empty if the angle is fixed)."""
        if self.is_parameterized() and hasattr(self.variables, "extract_variables"):
            return self.variables.extract_variables()
        else:
            return []

    @property
    def variables(self) -> Variable:
        """Variable or Objective or float : angle(s) of the gate."""
        return self._variables

    @variables.setter
    def variables(
        self,
        variables: typing.Hashable | numbers.Real | Variable | FixedVariable | None,
    ):
        self._variables: Variable = assign_variable(variable=variables)

    def verify(self):
        """Normalize the format of ``indices`` and check it matches the number of variables."""
        assert isinstance(
            self._variables, (typing.Hashable, numbers.Real, Variable, FixedVariable)
        )
        if isinstance(self._indices[0], numbers.Number):  # [1,3]
            self._indices = [
                [
                    tuple(self._indices),
                ],
            ]  # ->[[(1,3)]]
        elif isinstance(self._indices[0][0], numbers.Number):  # [(0,2),(1,2)]
            self._indices = [
                self._indices,
            ]  # ->[[(0,2),(1,3)],]
        elif not isinstance(self._indices[0][0][0], numbers.Number):  # [[(0,2),(1,2)]]
            raise TequilaException(
                f"Indices formating not recognized, received {self._indices}"
            )
        if isinstance(self._variables, FixedVariable):
            assert 1 == len(self._indices)
        else:
            assert len(self._variables) == len(self._indices)

    @property
    def qubits(self):
        """list of int : sorted qubits (spin orbitals) the gate acts on."""
        if self._indices is not None:
            q = []
            for gate in self._indices:
                for exct in gate:
                    q.extend(exct)
            return sorted(set(q))
        else:
            return 0

    @property
    def n_qubits(self) -> int:
        """int : number of qubits the gate acts on."""
        return len(self.qubits)

    def map_qubits(self, qubit_map: dict | None = None):
        """Relabel the qubits in place with ``qubit_map`` (old to new) and return the gate."""
        if qubit_map is None:
            qubit_map = {}
        self._indices = [
            [(qubit_map[idx[0]], qubit_map[idx[1]]) for idx in gate]
            for gate in self._indices
        ]
        return self

    def map_variables(self, var_map: dict | None = None):
        """Replace variables in place using ``var_map`` and return the gate."""
        if var_map is None:
            var_map = {}
        if self.is_parameterized() and hasattr(self.variables, "extract_variables"):
            self.variables = self.variables.map_variables(var_map)
        return self

    def dagger(self):
        """Return the adjoint gate (indices reversed in each pair)."""
        indinces = []
        cir = deepcopy(self)
        for gate in reversed(cir._indices):
            indinces.extend([[tuple([*idx][::-1]) for idx in gate]])
        cir.indices = indinces
        return cir

    @property
    def max_qubit(self):
        """int : highest qubit index used by the gate."""
        if self.qubits:
            return self.qubits[-1]
        else:
            return 0

    def _render(self, state, style, show_spatial_orbitals=True):
        """Fallback rendering for generic/unhandled gates."""
        norb = state.n_orbitals

        def spatial_of(q):
            if not show_spatial_orbitals:
                return q
            return (q if q < norb else q - norb) if self.reordered else (q // 2)

        result = "".join(f" a{spatial_of(q)} " for q in self.qubits)
        return result + " G G "

    def render_angle(self, style, gcol, tcol):
        """Return the ``(gate_color, text_color)`` for drawing, depending on the angle and the style."""
        # Inlined numeric extraction
        try:
            value = float(self.variables)
        except (TypeError, ValueError):
            try:
                value = float(self.variables())
            except Exception:  # noqa: BLE001
                value = None

        if value is None and style.parametrized_marking is not None:
            return (
                style.parametrized_marking.gate_color,
                style.parametrized_marking.text_color,
            )
        if value is not None and style.color_range is not None:
            angle = int(abs((value / (2 * pi)) * 100)) % 100
            return style.color_range.interpolate(angle), tcol
        return gcol, tcol


class FermionicExcitationImpl(FGateImpl):
    """Generic n-excitation gate. See ``FGateImpl`` for the parameters."""

    def __init__(
        self,
        indices: list | tuple | None,
        variables: typing.Hashable
        | numbers.Real
        | Variable
        | FixedVariable
        | None = None,
        reordered: bool = False,
    ):
        super().__init__(indices, variables, reordered)
        self._name = "FermionicExcitation"

    def _render(self, state, style, show_spatial_orbitals=True):
        norb = state.n_orbitals
        spin = SPIN_SHAPES
        hexagon = Polygon(6)

        def spatial_of(q):
            if not show_spatial_orbitals:
                return q
            return (q if q < norb else q - norb) if self.reordered else (q // 2)

        def spin_of(q):
            return (0 if q < norb else 1) if self.reordered else (q % 2)

        def group_kind(group):
            if len(group) == 1:
                return "single"
            elif len(group) == 2:
                return "double"
            else:
                return "generic"

        def base_colors(kind):
            if kind == "double":
                tcol = style.secondary.text_color
                gcol = style.secondary.gate_color
            else:
                tcol = style.primary.text_color
                gcol = style.primary.gate_color
            gcol, tcol = self.render_angle(style, gcol, tcol)
            if kind in style.personalized:
                gcol = style.personalized[kind].gate_color
                tcol = style.personalized[kind].text_color
            return gcol, tcol

        # Brighter (Start) and Darker (End) using TikZ color mixing
        def place_start(q, shape, gcol, tcol):
            return (
                f" a{q} P:fill={gcol}!80!white:shape={shape} \\textcolor{{black}}{{}} "
            )

        def place_end(q, shape, gcol, tcol):
            return f" a{q} P:fill={gcol}!90!black:shape={shape} \\textcolor{{{tcol.name}}}{{}} "

        result = ""
        for group in self._indices:
            kind = group_kind(group)
            gcol, tcol = base_colors(kind)

            if len(group) == 2 and show_spatial_orbitals:
                (i, j), (k, l) = group
                si, sj, sk, sl = (
                    spatial_of(i),
                    spatial_of(j),
                    spatial_of(k),
                    spatial_of(l),
                )
                spi_i, spi_j, spi_k, spi_l = (
                    spin_of(i),
                    spin_of(j),
                    spin_of(k),
                    spin_of(l),
                )

                if si == sk and sj == sl:
                    result += place_start(si, hexagon, gcol, tcol) + place_end(
                        sj, hexagon, gcol, tcol
                    )
                elif si == sk:
                    result += (
                        place_start(si, hexagon, gcol, tcol)
                        + place_end(sj, spin[spi_j], gcol, tcol)
                        + place_end(sl, spin[spi_l], gcol, tcol)
                    )
                elif sj == sl:
                    result += (
                        place_start(si, spin[spi_i], gcol, tcol)
                        + place_start(sk, spin[spi_k], gcol, tcol)
                        + place_end(sj, hexagon, gcol, tcol)
                    )
                else:
                    result += place_start(si, spin[spi_i], gcol, tcol) + place_end(
                        sj, spin[spi_j], gcol, tcol
                    )
                    result += place_start(sk, spin[spi_k], gcol, tcol) + place_end(
                        sl, spin[spi_l], gcol, tcol
                    )
            else:
                for i, j in group:
                    result += place_start(spatial_of(i), spin[spin_of(i)], gcol, tcol)
                    result += place_end(spatial_of(j), spin[spin_of(j)], gcol, tcol)
        return result


class URImpl(FGateImpl):
    """Orbital rotation: paired single excitations ``(2i, 2j)`` and ``(2i+1, 2j+1)``.

    Parameters
    ----------
    i, j : int
        Spatial orbital indices.
    variables : str or float or tq.Variable, optional
        Angle of the rotation.
    """

    def __init__(
        self,
        i: int,
        j: int,
        variables: typing.Hashable
        | numbers.Real
        | Variable
        | FixedVariable
        | None = None,
    ):
        super().__init__([[(2 * i, 2 * j)], [(2 * i + 1, 2 * j + 1)]], variables, False)
        self._name = "UR"

    def verify(self):
        """Normalize ``indices`` and check that there are two excitations per variable."""
        assert isinstance(
            self._variables, (typing.Hashable, numbers.Real, Variable, FixedVariable)
        )
        if isinstance(self._indices[0], numbers.Number):  # [1,3]
            self._indices = [
                [
                    tuple(self._indices),
                ],
            ]  # ->[[(1,3)]]
        elif isinstance(self._indices[0][0], numbers.Number):  # [(0,2),(1,2)]
            self._indices = [
                self._indices,
            ]  # ->[[(0,2),(1,3)],]
        elif not isinstance(self._indices[0][0][0], numbers.Number):  # [[(0,2),(1,2)]]
            raise TequilaException(
                f"Indices formating not recognized, received {self._indices}"
            )
        if isinstance(self._variables, FixedVariable):
            assert 2 == len(self._indices)
        else:
            assert 2 * len(self._variables) == len(self._indices)

    def _render(self, state, style, show_spatial_orbitals=True):
        norb = state.n_orbitals

        def spatial_of(q):
            if not show_spatial_orbitals:
                return q
            return (q if q < norb else q - norb) if self.reordered else (q // 2)

        def spin_of(q):
            return (0 if q < norb else 1) if self.reordered else (q % 2)

        tcol = style.primary.text_color
        gcol = style.primary.gate_color
        gcol, tcol = self.render_angle(style, gcol, tcol)
        if "UR" in style.personalized:
            gcol = style.personalized["UR"].gate_color
            tcol = style.personalized["UR"].text_color

        if show_spatial_orbitals:
            i, j = self._indices[0][0]
            return (
                f" a{spatial_of(i)} P:fill={gcol}!80!white:shape=2 \\textcolor{{black}}{{}} "
                f" a{spatial_of(j)} P:fill={gcol}!90!black:shape=2 \\textcolor{{{tcol.name}}}{{}} "
            )

        spin = SPIN_SHAPES
        lines = []
        for group in self._indices:
            line = ""
            for i, j in group:
                line += f" a{i} P:fill={gcol}!80!white:shape={spin[spin_of(i)]} \\textcolor{{black}}{{}} "
                line += f" a{j} P:fill={gcol}!90!black:shape={spin[spin_of(j)]} \\textcolor{{{tcol.name}}}{{}} "
            lines.append(line)
        return "\n".join(lines)


class UCImpl(FGateImpl):
    """Orbital correlator: paired double excitation ``[(2i, 2j), (2i+1, 2j+1)]``.

    Parameters
    ----------
    i, j : int
        Spatial orbital indices.
    variables : str or float or tq.Variable, optional
        Angle of the excitation.
    """

    def __init__(
        self,
        i,
        j,
        variables: typing.Hashable
        | numbers.Real
        | Variable
        | FixedVariable
        | None = None,
    ):
        super().__init__([[(2 * i, 2 * j), (2 * i + 1, 2 * j + 1)]], variables, False)
        self._name = "UC"

    def _render(self, state, style, show_spatial_orbitals=True):
        norb = state.n_orbitals

        def spatial_of(q):
            if not show_spatial_orbitals:
                return q
            return (q if q < norb else q - norb) if self.reordered else (q // 2)

        def spin_of(q):
            return (0 if q < norb else 1) if self.reordered else (q % 2)

        tcol = style.secondary.text_color
        gcol = style.secondary.gate_color
        gcol, tcol = self.render_angle(style, gcol, tcol)
        if "UC" in style.personalized:
            gcol = style.personalized["UC"].gate_color
            tcol = style.personalized["UC"].text_color

        result = ""
        if show_spatial_orbitals:
            shape = Polygon(6)
            i, j = self._indices[0][0]
            result += f" a{spatial_of(i)} P:fill={gcol}!80!white:shape={shape} \\textcolor{{black}}{{}} "
            result += f" a{spatial_of(j)} P:fill={gcol}!90!black:shape={shape} \\textcolor{{{tcol.name}}}{{}} "
        else:
            spin = SPIN_SHAPES
            for group in self._indices:
                for pair in group:
                    i, j = pair
                    result += f" a{spatial_of(i)} P:fill={gcol}!80!white:shape={spin[spin_of(i)]} \\textcolor{{black}}{{}} "
                    result += f" a{spatial_of(j)} P:fill={gcol}!90!black:shape={spin[spin_of(j)]} \\textcolor{{{tcol.name}}}{{}} "
        return result


class PhaseImpl(FGateImpl):
    """Phase gate ``exp(-i * theta / 2 * n_i)`` on a single spin orbital.

    Parameters
    ----------
    i : int
        Spin-orbital index.
    variables : str or float or tq.Variable, optional
        Phase angle.
    reordered : bool, optional
        True if ``i`` uses up-then-down ordering. Default is False.
    """

    def __init__(
        self,
        i,
        variables: typing.Hashable
        | numbers.Real
        | Variable
        | FixedVariable
        | None = None,
        reordered: bool = False,
    ):
        super().__init__([[(i, i)]], variables, reordered)
        self._name = "Ph"

    def __str__(self):
        return f"{self.name}(target = {(self.indices[0][0][0],)}, variable = {self.variables!r})"

    def _render(self, state, style, show_spatial_orbitals=True):
        norb = state.n_orbitals  # Moved to top

        def spatial_of(q):
            if not show_spatial_orbitals:
                return q
            return (q if q < norb else q - norb) if self.reordered else (q // 2)

        shape = Polygon(4)
        tcol = style.primary.text_color
        gcol = style.primary.gate_color
        gcol, tcol = self.render_angle(style, gcol, tcol)
        if "Phase" in style.personalized:
            gcol = style.personalized["Phase"].gate_color
            tcol = style.personalized["Phase"].text_color

        i, _j = self._indices[0][0]
        result = f" a{spatial_of(i)} P:fill={gcol}:shape={shape} \\textcolor{{{tcol.name}}}{{}} "
        return result


class FSwapImpl(FGateImpl):
    def __init__(
        self,
        i,
        j,
        variables: typing.Hashable
        | numbers.Real
        | Variable
        | FixedVariable
        | None = None,
    ):
        # indices = []
        # for k in range(i, j):
        #     l = k + 1
        #     indices.extend(
        #         [
        #             (2 * k + 1, 2 * l),
        #             (2 * l, 2 * l + 1),
        #             (2 * k, 2 * k + 1),
        #             (2 * k + 1, 2 * l),
        #         ]
        #     )
        # for k in range(i, j - 1)[::-1]:
        #     l = k + 1
        #     indices.extend(
        #         [
        #             (2 * k + 1, 2 * l),
        #             (2 * l, 2 * l + 1),
        #             (2 * k, 2 * k + 1),
        #             (2 * k + 1, 2 * l),
        #         ]
        #     )
        # super().__init__(indices, pi, True)
        self._name = "FSwap"

    def __str__(self):
        return super().__str__()

    def _render(self, state, style, show_spatial_orbitals=True):
        raise NotImplementedError


class PairFSwapImpl(FGateImpl):
    def __init__(
        self,
        i,
        j,
        variables: typing.Hashable
        | numbers.Real
        | Variable
        | FixedVariable
        | None = None,
    ):
        # indices = []
        # for k in range(i, j):
        #     l = k + 1
        #     indices.extend(
        #         [
        #             (2 * k + 1, 2 * l),
        #             (2 * l, 2 * l + 1),
        #             (2 * k, 2 * k + 1),
        #             (2 * k + 1, 2 * l),
        #         ]
        #     )
        # for k in range(i, j - 1)[::-1]:
        #     l = k + 1
        #     indices.extend(
        #         [
        #             (2 * k + 1, 2 * l),
        #             (2 * l, 2 * l + 1),
        #             (2 * k, 2 * k + 1),
        #             (2 * k + 1, 2 * l),
        #         ]
        #     )
        # super().__init__(indices, pi, False)
        self._name = "Pair-FSwap"

    def __str__(self):
        return super().__str__()

    def _render(self, state, style, show_spatial_orbitals=True):
        raise NotImplementedError


class FromGeneratorImpl(FGateImpl):
    def __init__(self, generator, variables=None, reordered=False):
        super().__init__(generator, variables, reordered)

    def __str__(self):
        return super().__str__()

    def _render(self, state, style, show_spatial_orbitals=True):
        raise NotImplementedError
