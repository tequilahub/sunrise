"""Implementation classes of the fermionic gates stored in an ``FCircuit``, including their drawing routines."""

from __future__ import annotations

import numbers
import re
import typing
from copy import deepcopy
from math import pi

from openfermion import (
    FermionOperator,
    hermitian_conjugated,
    is_hermitian,
    normal_ordered,
)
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
        """Return True if the gate has controls, see ``FCircuit.add_controls``."""
        return bool(getattr(self, "control", ()))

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

    @property
    def generators(self) -> list[FermionOperator]:
        r"""list of openfermion.FermionOperator : generator :math:`G_k` of each excitation, the gate is :math:`\prod_k e^{-i \frac{\theta}{2} G_k}`."""
        from sunrise.utils.fermionic_utils import make_excitation_generator_op

        # make_excitation_generator_op gives -G of an excitation, and n_p (= G) for a number operator
        return [
            make_excitation_generator_op(pairs)
            * (1 if pairs[0][0] == pairs[0][1] else -1)
            for pairs in self._indices
        ]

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
            if not show_spatial_orbitals:  # spin view: interleaved wires for every gate
                return 2 * (q % norb) + (q >= norb) if self.reordered else q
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
            if not show_spatial_orbitals:  # spin view: interleaved wires for every gate
                return 2 * (q % norb) + (q >= norb) if self.reordered else q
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
            if not show_spatial_orbitals:  # spin view: interleaved wires for every gate
                return 2 * (q % norb) + (q >= norb) if self.reordered else q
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
            if not show_spatial_orbitals:  # spin view: interleaved wires for every gate
                return 2 * (q % norb) + (q >= norb) if self.reordered else q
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
            if not show_spatial_orbitals:  # spin view: interleaved wires for every gate
                return 2 * (q % norb) + (q >= norb) if self.reordered else q
            return (q if q < norb else q - norb) if self.reordered else (q // 2)

        shape = Polygon(4)
        tcol = style.primary.text_color
        gcol = style.primary.gate_color
        gcol, tcol = self.render_angle(style, gcol, tcol)
        if "Phase" in style.personalized:
            gcol = style.personalized["Phase"].gate_color
            tcol = style.personalized["Phase"].text_color

        i, _j = self._indices[0][0]
        result = f" a{spatial_of(i)} P:fill={gcol}:shape={shape} \\textcolor{{{tcol.name}}}{{$\\phi$}} "
        return result


class FSwapImpl(FGateImpl):
    r"""Fermionic SWAP of the spin orbitals ``i`` and ``j``, see ``FSwap``.

    It is the excitation ``(i, j)`` at angle :math:`\pi` followed by :math:`e^{-i \pi n_i}`,
    stored as two :math:`e^{-i \frac{\pi}{2} n_i}` so that all three terms share the angle :math:`\pi`.

    Parameters
    ----------
    i, j : int
        Spin-orbital indices.
    reordered : bool, optional
        True if ``i`` and ``j`` use up-then-down ordering. Default is False.
    """

    def __init__(self, i: int, j: int, reordered: bool = False):
        super().__init__([[(i, j)], [(i, i)], [(i, i)]], pi, reordered)
        self._name = "FSwap"

    def verify(self):
        """Nothing to check, the indices are built by ``__init__``."""

    def __str__(self):
        return f"{self.name}(targets = {self.indices[0][0]})"

    def _render(self, state, style, show_spatial_orbitals=True):
        norb = state.n_orbitals

        def spatial_of(q):
            if not show_spatial_orbitals:  # spin view: interleaved wires for every gate
                return 2 * (q % norb) + (q >= norb) if self.reordered else q
            return (q if q < norb else q - norb) if self.reordered else (q // 2)

        def spin_of(q):
            return (0 if q < norb else 1) if self.reordered else (q % 2)

        # a cross in the spin triangle of each end, as the excitations mark their spins; qpic
        # centres the label on the bounding box of the triangle, so it is lowered to the centroid
        return "".join(
            f" a{spatial_of(q)} P:fill=white:shape={SPIN_SHAPES[spin_of(q)]} "
            f"\\raisebox{{{1.7 if spin_of(q) else -1.7}pt}}{{\\scriptsize$\\times$}} "
            for q in self._indices[0][0]
        )


class PairFSwapImpl(FSwapImpl):
    """Fermionic SWAP of the spatial orbitals ``i`` and ``j``: the ``FSwap`` of both spins, see ``PairFSwap``.

    Parameters
    ----------
    i, j : int
        Spatial orbital indices.
    """

    def __init__(self, i: int, j: int):
        FGateImpl.__init__(
            self,
            [
                [(2 * i + s, 2 * j + s)] if k == 0 else [(2 * i + s, 2 * i + s)]
                for s in (0, 1)
                for k in range(3)
            ],
            pi,
            False,
        )
        self._name = "PairFSwap"

    def _render(self, state, style, show_spatial_orbitals=True):
        if show_spatial_orbitals:
            # a cross on each orbital, as the qubit SWAP
            norb = state.n_orbitals
            cross = "\\draw[thick](-4pt,-4pt)--(4pt,4pt);\\draw[thick](-4pt,4pt)--(4pt,-4pt);"
            return "".join(
                f' a{(q if q < norb else q - norb) if self.reordered else q // 2} P:fill=white:shape=0:operator="{cross}"'
                for q in self._indices[0][0]
            )
        # spin view: the FSwap of each spin
        up, down = deepcopy(self), deepcopy(self)
        up._indices, down._indices = self._indices[:3], self._indices[3:]
        return "\n".join(
            FSwapImpl._render(g, state, style, show_spatial_orbitals)
            for g in (up, down)
        )


class GenericFermionicOperationImpl(FGateImpl):
    r"""Gate :math:`e^{-i \frac{\theta}{2} G}` with a custom fermionic generator :math:`G`.

    Parameters
    ----------
    generator : openfermion.FermionOperator or list
        Generator :math:`G` on spin orbitals, interleaved (even up, odd down) unless ``reordered``.
        A list ``[[c, [p_1, .., p_k, q_1, .., q_k]], ...]`` stands for the sum of the terms
        :math:`c\, a^\dagger_{p_1} \cdots a^\dagger_{p_k} a_{q_1} \cdots a_{q_k}`; a term can
        also be an openfermion string such as ``"2^ 0"``.
    variables : str or float or tq.Variable, optional
        Angle :math:`\theta`.
    reordered : bool, optional
        True if ``generator`` uses up-then-down ordering, False (default) for interleaved ordering.
    control : tuple of tuple, optional
        Controls ``(mode, filled)`` already contained in ``generator``, only used to draw them:
        ``filled`` is False for an empty spin orbital. Set by ``FCircuit.add_controls``. Default is
        no control.
    drawn : FGateImpl or bool, optional
        The uncontrolled gate whose shapes the drawing shows, False to draw nothing (the other
        factors of that gate), None (default) to draw the generator.
    trotter_steps : int, optional
        Trotter steps of the qubit circuit if the terms do not commute. Default is 1. The
        fermionic simulators ignore it.

    Raises
    ------
    TequilaException
        If ``generator`` breaks one of the restrictions below.

    Notes
    -----
    :math:`G` must be Hermitian and conserve the number of up and of down electrons. If its terms,
    each paired with its Hermitian conjugate, commute with each other (``commuting`` is True),
    the gate is the product of the exponentials of the terms, which is how spex and FQE apply
    it, and gradients take the shift rule of the excitations for each term with its conjugate,
    :math:`c T + c^* T^\dagger`, whose eigenvalues are :math:`0, \pm |c|`.

    Otherwise (for example a full Hamiltonian) the gate is :math:`e^{-i \frac{\theta}{2} G}` exactly
    on the fermionic simulators: ffsim exponentiates :math:`G`, spex exponentiates it on the
    determinants it connects to the state, FQE in the fixed :math:`N, S_z` sector. There is no
    shift rule for such a gate: ``sun.grad`` differentiates the qubit circuit with tequila
    instead, and ``FCircuit.to_qcircuit`` compiles it to a Trotter product with
    ``trotter_steps`` steps, which is only approximate. tcc does not run the gate.
    """

    def __init__(
        self,
        generator,
        variables: typing.Hashable
        | numbers.Real
        | Variable
        | FixedVariable
        | None = None,
        reordered: bool = False,
        control: tuple = (),
        drawn=None,
        trotter_steps: int = 1,
    ):
        self.control = tuple(control)
        self.drawn = drawn
        self.trotter_steps = trotter_steps
        if not isinstance(generator, FermionOperator):
            # the first half of the modes are created, the second half annihilated
            generator = sum(
                (
                    FermionOperator(
                        m
                        if isinstance(m, str)
                        else tuple((p, int(n < len(m) // 2)) for n, p in enumerate(m)),
                        c,
                    )
                    for c, m in generator
                ),
                FermionOperator(),
            )
        self._generator = normal_ordered(generator)
        self._generator.compress()
        super().__init__(None, variables, reordered)
        self._name = "GenericFermionicOperation"

    @property
    def generators(self) -> list[FermionOperator]:
        """list of openfermion.FermionOperator : the generator, as one-element list."""
        return [self._generator]

    def _render(self, state, style, show_spatial_orbitals=True):
        if self.drawn is False:
            return ""
        norb = state.n_orbitals

        def spatial_of(q):
            if not show_spatial_orbitals:  # spin view: interleaved wires for every gate
                return 2 * (q % norb) + (q >= norb) if self.reordered else q
            return (q if q < norb else q - norb) if self.reordered else (q // 2)

        def spin_of(q):
            return (0 if q < norb else 1) if self.reordered else (q % 2)

        gcol, tcol = self.render_angle(
            style, style.primary.gate_color, style.primary.text_color
        )
        controls = {m for m, _ in self.control}
        targets = {spatial_of(q) for q in self.qubits if q not in controls}
        if self.drawn is not None:
            drawn = deepcopy(self.drawn)
            drawn.variables = (
                self.variables
            )  # its colour follows the angle of this gate
            lines = drawn._render(state, style, show_spatial_orbitals).split("\n")
        elif self.control:
            # one square per wire: a box over several wires would hide the controls between them
            lines = [
                "".join(
                    f" a{w} P:fill={gcol}:shape=4 \\textcolor{{{tcol.name}}}{{$\\mathcal{{F}}$}} "
                    for w in sorted(targets)
                )
            ]
        else:
            wires = "".join(f" a{w} " for w in sorted(targets))
            return (
                wires
                + f" G:fill={gcol} \\textcolor{{{tcol.name}}}{{$\\mathcal{{F}}$}} "
            )

        def half(spin, filled, dy=0):
            """tikz upper (spin up) or lower (spin down) half of a dot, black occupied, white
            empty, its flat side ``dy`` pt off the wire."""
            fill = "black" if filled else "white"
            return f"\\draw[fill={fill}](-3pt,{dy:g}pt)arc(180:{360 if spin else 0}:3pt)--cycle;"

        spins = {}  # wire: {spin: filled} of its controls
        for m, filled in self.control:
            spins.setdefault(spatial_of(m), {})[spin_of(m)] = filled
        marks = []
        for w, c in sorted(spins.items()):
            if not show_spatial_orbitals or (len(c) == 2 and len(set(c.values())) == 1):
                # a spin orbital, or an orbital doubly occupied (or empty): a dot
                fill = "black" if next(iter(c.values())) else "white"
                marks.append(f" a{w} P:fill={fill}:shape=2:size=6 {{}}")
                continue
            if w in targets:
                # the other spin of a target's orbital: its half dot hangs on the target's shape,
                # below it for spin down, above it for spin up
                ((sp, f),) = c.items()
                # qpic shapes are 12 pt wide: a square reaches 6 pt off the wire, a triangle 5.2 pt
                tri = re.search(rf" a{w} P:\S*?shape=-?3\b", "".join(lines))
                edge = 3 * 3**0.5 if tri else 6
                tikz = half(sp, f, -edge if sp else edge)
            else:
                # the half dot of each spin with a condition: top spin up, bottom spin down
                tikz = "".join(half(sp, f) for sp, f in sorted(c.items()))
            marks.append(f' a{w} P:fill=white:shape=0:operator="{tikz}"')
        # qpic joins the shapes of one line with a vertical line; a mark with operator takes no label, so last
        marks.sort(key=lambda t: "operator" in t)
        lines = [line + "".join(marks) for line in lines if line.strip()]
        return "\n".join(lines)

    def verify(self):
        """Check that the generator is Hermitian and conserves the spin, and set ``commuting``."""
        G = self._generator
        if not is_hermitian(G):
            raise TequilaException(f"Generator must be Hermitian, received {G}")
        norb = getattr(self, "_norb", None)
        if not self.reordered:
            spin_of = lambda p: p % 2
        elif norb is not None:
            spin_of = lambda p: int(p >= norb)
        else:  # up-then-down without the number of orbitals: only the electron number, the spin is checked by to_upthendown/to_udud
            spin_of = lambda p: 0
        for term in G.terms:
            for spin in (0, 1):
                if sum((1 if a else -1) for p, a in term if spin_of(p) == spin):
                    raise TequilaException(
                        f"Generator term {term} changes the number of electrons of spin {spin}"
                    )
        pairs = [FermionOperator(t, w) for t, w in G.terms.items()]
        pairs = [P + hermitian_conjugated(P) for P in pairs]
        self.commuting = not any(
            normal_ordered(P * Q - Q * P).terms
            for k, P in enumerate(pairs)
            for Q in pairs[k + 1 :]
        )

    def _map_modes(self, f):
        """Relabel the modes of the generator and of the controls with ``f`` and return the gate."""
        self.control = tuple((f(m), filled) for m, filled in self.control)
        # relabeling breaks the normal order the backends rely on, so order again
        self._generator = normal_ordered(
            sum(
                (
                    FermionOperator(tuple((f(p), a) for p, a in t), w)
                    for t, w in self._generator.terms.items()
                ),
                FermionOperator(),
            )
        )
        return self

    def to_upthendown(self, norb: int):
        """Convert the generator to up-then-down ordering for ``norb`` spatial orbitals and return the gate."""
        if not self.reordered:
            self._map_modes(lambda p: p // 2 + (p % 2) * norb)
            self.reordered = True
        if self.drawn:
            self.drawn.to_upthendown(norb)
        self._norb = norb
        self.verify()
        return self

    def to_udud(self, norb: int):
        """Convert the generator to interleaved up/down ordering for ``norb`` spatial orbitals and return the gate."""
        if self.reordered:
            self._norb = norb
            self.verify()
            self._map_modes(lambda p: 2 * (p % norb) + (p >= norb))
            self.reordered = False
        if self.drawn:
            self.drawn.to_udud(norb)
        return self

    def map_qubits(self, qubit_map: dict | None = None):
        """Relabel the modes with ``qubit_map`` (old to new) and return the gate."""
        qubit_map = qubit_map or {}
        if self.drawn:
            self.drawn.map_qubits({q: qubit_map.get(q, q) for q in self.drawn.qubits})
        return self._map_modes(lambda p: qubit_map.get(p, p))

    def dagger(self):
        """Return the adjoint gate (generator with opposite sign)."""
        cir = deepcopy(self)
        cir._generator = -cir._generator
        if cir.drawn:
            cir.drawn = cir.drawn.dagger()
        return cir

    @property
    def qubits(self):
        """list of int : sorted modes the generator acts on."""
        return sorted({p for t in self._generator.terms for p, _ in t})

    def __eq__(self, other) -> bool:
        return super().__eq__(other) and self._generator == getattr(
            other, "_generator", None
        )

    def __str__(self):
        return f"{self.name}(generator = {self._generator}, variables = {self.variables!r})"
