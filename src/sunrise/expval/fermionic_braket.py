"""Symbolic braket of fermionic circuits, the backend-independent argument of sunrise Objectives."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy, deepcopy
from math import pi, sqrt
from typing import Any

from numpy import real
from openfermion import hermitian_conjugated, is_hermitian, normal_ordered
from openfermion.ops.operators.fermion_operator import FermionOperator
from tequila import Objective, TequilaException, assign_variable
from tequila import grad as tqgrad
from tequila.objective.objective import FixedVariable, Variable, identity
from tequila.objective.quantum_arg import QuantumArg

from sunrise.fermionic_operations.circuit import FCircuit
from sunrise.fermionic_operations.fgateimpl import FGateImpl
from sunrise.fermionic_operations.gates import FermionicExcitation
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase


class FermBraketImpl(QuantumArg):
    r"""Symbolic braket :math:`\langle bra|O|ket \rangle` between two FCircuits.

    It is stored inside a tequila Objective and compiled by a fermionic backend
    (spex, tcc, fqe, ffsim or tequila) when the Objective is simulated. It cannot be
    evaluated directly. Users normally create it through ``sunrise.Braket``.

    Parameters
    ----------
    ket : FCircuit
        Circuit preparing the ket state.
    bra : FCircuit, optional
        Circuit preparing the bra state. If None, the ket is used.
    operator : str or FermionOperator, optional
        Operator between bra and ket. None means a plain overlap.
    molecule : QuantumChemistryBase, optional
        Molecule providing integrals and number of orbitals. If given, circuits
        are converted to up-then-down orbital ordering.
    contraction : callable, optional
        Kept for compatibility with tequila's BraKet, unused by the backends.
    shape : tuple, optional
        Kept for compatibility with tequila's BraKet.
    samples : int, optional
        Number of samples, stored for tequila compatibility.
    *args, **kwargs
        Additional options stored and passed on to the backends.

    Raises
    ------
    TequilaException
        If ``ket`` is None.
    """

    def __init__(
        self,
        ket: FCircuit,
        bra: FCircuit | None = None,
        operator: str | FermionOperator | None = None,
        molecule: QuantumChemistryBase | None = None,
        contraction: Callable | None = None,
        shape: tuple | None = None,
        samples: int | None = None,
        *args,
        **kwargs,
    ):

        if ket is None:
            raise TequilaException("BraKet requires a ket circuit")

        self._contraction = contraction
        self._shape = shape
        self.samples = samples
        self.molecule = molecule
        self.ket = ket
        self.bra = bra
        self.operator = operator
        self._args = args
        self._kwargs = kwargs

    def __call__(self, *args: Any, **kwds: Any) -> Any:
        """Raise an error: the braket is symbolic and must be simulated through an Objective."""
        raise TequilaException(
            "FermBraketImpl is symbolic and should not be evaluated directly. "
            "Use sm.simulate(FermBraketImpl(...)) for backend execution."
        )

    def compile(self) -> tuple:
        """Return an Objective wrapping this braket."""
        return Objective(args=[self], transformation=identity)

    def grad(self, variable: Variable = None, *args, **kwargs) -> Objective:
        """Return the gradient of the braket.

        Parameters
        ----------
        variable : Variable, optional
            Variable to differentiate with respect to. If None, a dict with the
            gradients for all variables is returned.

        Returns
        -------
        tq.Objective or dict
            Gradient Objective, or dict {variable: gradient Objective}.
        """
        return _grad_FermBraket(*args, objective=self, variable=variable, **kwargs)

    def extract_variables(self) -> list:
        """Return the unique variables of ket and bra, in order of appearance."""
        var = list(self.ket.extract_variables())
        if self.bra is not None:
            var.extend(self.bra.extract_variables())

        seen, unique = set(), []
        for v in var:
            if v not in seen:
                seen.add(v)
                unique.append(v)
        return unique

    def count_measurements(self) -> int:
        """Return the number of measurements needed, ``n_orbitals**4`` with a molecule, otherwise 1."""
        if self.molecule is not None:
            return self.molecule.n_orbitals**4
        else:
            return 1

    def map_variables(self, variables: dict, *args, **kwargs) -> FermBraketImpl:
        """Return a new braket with variables replaced according to the dict ``variables``."""
        return FermBraketImpl(
            ket=self.ket.map_variables(variables, *args, **kwargs),
            bra=self.bra.map_variables(variables, *args, **kwargs)
            if self.bra is not None
            else None,
            operator=self.operator,
            contraction=self._contraction,
            shape=self._shape,
            samples=self.samples,
            args=self._args,
            **self._kwargs,
        )

    def map_qubits(self, qubit_map: dict) -> FermBraketImpl:
        """Return a new braket with qubits (orbital indices) relabelled according to ``qubit_map``."""
        op = None
        if hasattr(self.operator, "map_qubits"):
            op = self.operator.map_qubits(qubit_map)
        elif isinstance(self.operator, str):
            op = self.operator

        return FermBraketImpl(
            ket=self.ket.map_qubits(qubit_map),
            bra=self.bra.map_qubits(qubit_map) if self.bra is not None else None,
            operator=op,
            contraction=self._contraction,
            shape=self._shape,
            samples=self.samples,
            args=self._args,
            **self._kwargs,
        )

    @property
    def U(self):
        """FCircuit : alias of the ket circuit."""
        return self.ket

    @property
    def H(self) -> tuple:
        """tuple : the operator as a tuple, empty for a plain overlap."""
        if self.operator is None:
            return ()
        return (self.operator,)

    @property
    def is_overlap(self) -> bool:
        """bool : True if there is no operator."""
        return self.operator is None

    @property
    def is_self_overlap(self) -> bool:
        """bool : True for the overlap of a state with itself."""
        return self.is_overlap and self.is_diagonal

    @property
    def is_diagonal(self) -> bool:
        """bool : True if bra and ket are the same state (an expectation value)."""
        return self.bra is None or self.bra == self.ket

    @property
    def qubits(self) -> list[int]:
        """list of int : sorted qubits acted on by ket, bra and operator."""
        q = set(self.ket.qubits)
        if self.bra is not None:
            q = set(self.bra.qubits) | q
        if self.operator is not None and hasattr(self.operator, "paulistrings"):
            for ps in self.operator.paulistrings:
                q |= set(ps.qubits)
        return sorted(q)

    @property
    def is_compiled(self) -> bool:
        """bool : always False, the braket is symbolic."""
        return False

    @property
    def bra(self) -> FCircuit:
        """FCircuit : circuit preparing the bra state, the ket circuit if no bra was given."""
        if self._bra is None:
            return self.ket
        return self._bra

    @bra.setter
    def bra(self, bra: FCircuit):
        assert bra is None or isinstance(bra, FCircuit), (
            f"FCircuit expected, received {type(bra).__name__}"
        )
        if self.molecule is not None and bra is not None:
            bra = bra.to_upthendown(self.molecule.n_orbitals)
        self._bra = bra

    @property
    def ket(self) -> FCircuit:
        """FCircuit : circuit preparing the ket state."""
        return self._ket

    @ket.setter
    def ket(self, ket: FCircuit):

        assert isinstance(ket, FCircuit), (
            f"FCircuit expected, received {type(ket).__name__}"
        )
        if self.molecule is not None:
            ket = ket.to_upthendown(self.molecule.n_orbitals)
        self._ket = ket

    @property
    def operator(self):
        """str or FermionOperator or None : operator between bra and ket."""
        return self._operator

    @operator.setter
    def operator(self, operator):
        self._operator = operator

    def __repr__(self) -> str:
        if self.operator:
            return f"FermBraKetImpl(<bra|H|ket>, qubits={self.qubits})"
        return f"BraKetImpl(<bra|ket>, qubits={self.qubits})"

    def __str__(self) -> str:
        return self.__repr__()


_C1 = 0.25 * (sqrt(2) + 1) / sqrt(2)
_C2 = 0.25 * (sqrt(2) - 1) / sqrt(2)
_SHIFTS = [(pi / 2, _C1), (-pi / 2, -_C1), (3 * pi / 2, -_C2), (-3 * pi / 2, _C2)]


def _grad_FermBraket(objective: FermBraketImpl, variable: Variable = None) -> Objective:
    """Return the gradient of a braket with respect to ``variable`` as an Objective.

    Uses a four-term parameter-shift rule for each gate depending on the variable.
    If ``variable`` is None, return a dict {variable: gradient} for all variables.
    Return 0.0 if the braket does not depend on ``variable``.
    """
    if variable is None:
        # None means that all components are created
        variables = objective.extract_variables()
        result = {}

        if len(variables) == 0:
            raise TequilaException("Error in gradient: Objective has no variables")

        for k in variables:
            assert k is not None
            result[k] = _grad_FermBraket(objective, k)
        return result
    else:
        variable = assign_variable(variable)

    if variable not in objective.extract_variables():
        return 0.0

    if any(
        gate.indices is None and not gate.commuting
        for U in (objective.bra, objective.ket)
        for gate in U.gates
        if variable in gate.extract_variables()
    ):
        # no shift rule at the fermionic level: differentiate the qubit circuit (a Trotter product) with tequila
        from .tequila_expval import TequilaBraket

        return tqgrad(TequilaBraket(objective), variable)

    dO = Objective()
    for is_bra, U in [(True, objective.bra), (False, objective.ket)]:
        for i, gate in enumerate(U.gates):
            if variable not in gate.extract_variables():
                continue
            inner = _grad_phase(gate.variables, variable)
            for shifted, scale in _shifted_gates(gate):
                for shift, w in _SHIFTS:
                    # the setters of bra and ket copy the gates
                    Us = FCircuit(
                        gates=U.gates[:i] + shifted(shift) + U.gates[i + 1 :],
                        initial_state=U.initial_state,
                    )
                    e = copy(objective)
                    if is_bra:
                        e.bra = Us
                    else:
                        e.bra = (
                            objective.bra
                        )  # pin the bra, otherwise a diagonal braket shifts both
                        e.ket = Us
                    dO += (
                        scale * w * inner * Objective(args=[e], transformation=identity)
                    )
    # for <U|A|U> with A Hermitian the bra and ket terms are complex conjugates: keep the real part, sampling
    # leaves an imaginary one that tequila's optimizers reject
    op = objective.operator
    if objective.is_diagonal and (
        op is None
        or isinstance(op, str)
        or (isinstance(op, FermionOperator) and is_hermitian(op))
    ):
        dO = dO.apply(real)
    return dO


def _shifted_gates(gate: FGateImpl) -> list[tuple[Callable, float]]:
    """Split ``gate`` into the parts the shift rule differentiates one at a time.

    Return pairs ``(shifted, scale)``: ``shifted(s)`` gives the gates that replace ``gate``,
    with the angle of one part moved by ``s / scale``. The gradient is the sum over the parts
    of ``scale`` times the shift rule. An excitation is one part of scale 1. A generic
    generator has one part per term with its Hermitian conjugate, ``c T + c* T^dagger``: the
    parts commute and each has the eigenvalues ``0, +-|c|``, so the rule of the excitations
    holds for its angle times ``|c|``.
    """
    if gate.indices is not None:

        def shift_excitation(s):
            g = deepcopy(gate)
            g.variables = g.variables + s
            return [g]

        return [(shift_excitation, 1.0)]
    G = gate.generators[0]
    parts = []
    terms = dict(G.terms)
    while terms:
        t, c = terms.popitem()
        P, scale = FermionOperator(t, c), abs(c)
        h = normal_ordered(hermitian_conjugated(P))
        if h != P:
            P += h
            terms.pop(next(iter(h.terms)), None)

        def shift_part(s, P=P, scale=scale):
            rest, part = deepcopy(gate), deepcopy(gate)
            rest._generator = G - P
            rest._generator.compress()
            part._generator = P
            part.variables = part.variables + s / scale
            return [rest, part] if rest._generator.terms else [part]

        parts.append((shift_part, scale))
    return parts


def _grad_shift_rule(
    g: FGateImpl, i: int, variable: Variable, expval: FermBraketImpl, bra: bool
) -> Objective:
    """Return the gradient contribution of gate ``g`` (position ``i``, in bra if ``bra`` is True) via a shift rule."""
    gradient = 0.0
    expval = deepcopy(expval)
    if type(g).__name__ == "URImpl":
        gprima = FCircuit()
        for gate in g.indices:
            gprima += FermionicExcitation(
                indices=[gate], variables=g.variables, reordered=g.reordered
            )
        if bra:
            expval.bra = expval.bra.replace_gates([i], [gprima])
            gradient += _grad_shift_rule(
                g=expval.bra.gates[i], i=i, variable=variable, expval=expval, bra=bra
            )
            gradient += _grad_shift_rule(
                g=expval.bra.gates[i + 1],
                i=i + 1,
                variable=variable,
                expval=expval,
                bra=bra,
            )
        else:
            expval.ket = expval.ket.replace_gates([i], [gprima])
            gradient += _grad_shift_rule(
                g=expval.ket.gates[i], i=i, variable=variable, expval=expval, bra=bra
            )
            gradient += _grad_shift_rule(
                g=expval.ket.gates[i + 1],
                i=i + 1,
                variable=variable,
                expval=expval,
                bra=bra,
            )
        return gradient
    s = {False: +1, True: -1}
    inner_grad = _grad_phase(g.variables, variable)
    U0 = FCircuit()
    p0 = []
    for gate in g.indices:
        p0sing = s[len(gate) % 2]
        for idx, jdx in gate:
            p0.extend([(idx, idx), (jdx, jdx)])
        U0 += FermionicExcitation(
            indices=p0, variables=p0sing * pi / 2, reordered=g.reordered
        )
    if bra:
        fbra = deepcopy(expval.bra)
        fbra.gates[i].variables = fbra.gates[i].variables + s[bra] * pi
        fbra = fbra.insert_gates(positions=[i], gates=[U0])
        expval.bra = fbra
        gradient += (
            s[not bra]
            * inner_grad
            * Objective(
                args=[
                    expval,
                ],
                transformation=identity,
            )
        )
    else:
        fket = deepcopy(expval.ket)
        fket.gates[i].variables = fket.gates[i].variables + s[bra] * pi
        fket = fket.insert_gates(positions=[i], gates=[U0])
        if expval.is_diagonal:
            expval.bra = fket
        else:
            expval.ket = fket
        gradient += (
            s[not bra]
            * inner_grad
            * Objective(
                args=[
                    expval,
                ],
                transformation=identity,
            )
        )
    return -0.5 * gradient


def _grad_phase(arg, variable):
    """Return the derivative of ``arg`` with respect to ``variable`` (1 or 0 for plain variables)."""

    assert isinstance(variable, Variable)
    if isinstance(arg, Variable):
        if arg == variable:
            return 1.0
        else:
            return 0.0
    elif isinstance(arg, FixedVariable):
        return 0.0
    elif isinstance(arg, FermBraketImpl):
        return _grad_FermBraket(arg, variable=variable)
    elif hasattr(arg, "grad"):
        return arg.grad(variable)
    else:
        return tqgrad(objective=arg, variable=variable)
