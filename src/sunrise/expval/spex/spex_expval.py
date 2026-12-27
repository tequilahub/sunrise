"""Fermionic backend ``"spex"``: sunrise's own sparse wavefunction simulator.

States are vectors of amplitudes on the basis states that the circuits can reach,
in up-then-down spin orbital ordering. The wavefunctions it takes and returns are
sparse ``FermionicWaveFunction`` objects: only the electron number is fixed, so
gates that flip a spin are fine.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from hashlib import sha1
from numbers import Number
from weakref import WeakKeyDictionary, WeakValueDictionary

import spex_tequila as spex
from numpy import (
    array,
    asarray,
    bitwise_or,
    ceil,
    concatenate,
    cos,
    exp,
    flatnonzero,
    int64,
    iscomplexobj,
    minimum,
    nonzero,
    ones,
    real,
    searchsorted,
    sin,
    sort,
    union1d,
    vdot,
    zeros,
)
from openfermion import FermionOperator, normal_ordered
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply
from tequila import QubitHamiltonian, QubitWaveFunction, TequilaException, Variable
from tequila.hamiltonian import paulis
from tequila.objective.objective import Objective, Variables, identity
from tequila.utils.bitstrings import BitNumbering, reverse_int_bits

from sunrise.fermionic_operations.circuit import FCircuit
from sunrise.fermionic_operations.wavefunction import FermionicWaveFunction
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase

from ..fermionic_braket import FermBraketImpl

_ZERO_TOL = 1e-12

# (operator name, norb, core energy, integrals hash) or ("FermionOperator", norb, terms) -> terms, least recently used
# entries dropped first, see SpexExpval._cached_terms
_OPERATOR_CACHE: OrderedDict = OrderedDict()
_OPERATOR_CACHE_SIZE = 8
# integral manager -> (orbitals and active space, hash of the transformed integrals), so that the
# brakets of a gradient do not transform the integrals of their molecule again
_DIGESTS: WeakKeyDictionary = WeakKeyDictionary()

# (initial states, excitations of the circuits, number of qubits) -> _Basis, shared by the brakets
# that differ only in the angles (the shifted brakets of a gradient) and freed with the last of them
_BASES: WeakValueDictionary = WeakValueDictionary()
# shortcut: above this number of basis states the operator is not stored as a matrix (about 1 GB for
# the 63504 basis states of 10 electrons in 10 orbitals), spex applies it term by term instead
_MAX_MATRIX_DIM = 20000


class SpexExpval:
    """Braket (overlap, expectation value or transition element) evaluated with the ``"spex"`` backend.

    The molecular Hamiltonian is built from the molecule's integrals and cached, so brakets of a
    molecule with the same integrals share it. Circuits are compiled once into sequences of
    fermionic excitations and applied to the initial state (Hartree-Fock unless a circuit defines
    one). Brakets that differ only in the angles share the compiled excitations and operator, and
    a braket that is evaluated twice at the same angles is computed once.

    Parameters
    ----------
    braket : FermBraketImpl
        Braket to evaluate. Its molecule is required.
    name : str, optional
        Label used when printing. Passed as keyword argument.
    *args, **kwargs
        Ignored apart from ``name``.
    """

    def __init__(
        self,
        braket: FermBraketImpl,
        *args,
        **kwargs,
    ):
        self.operator = None
        self._init_state_bra: dict = None
        self._init_state_ket: dict = None
        self._ket = None
        self._bra = None
        self._compiled_ket: _CompiledCircuit = None
        self._compiled_bra: _CompiledCircuit = None
        self._basis_key, self._current_basis = None, None
        # computed once per pair of circuits, reset by the setters of bra and ket
        self._is_diagonal = self._variables = None
        self._name = None
        self._molecule = None
        # Molecule Data
        self.norb: int = None
        bra = braket.bra
        ket = braket.ket
        self.molecule = braket.molecule
        operator = braket.operator
        # a side without initial state starts from Hartree-Fock
        occupied = [i for i in range(self.n_alpha)] + [
            self.norb + i for i in range(self.n_beta)
        ]
        hf_state = {sum(1 << o for o in occupied): 1.0}
        self._init_state_bra = hf_state
        self._init_state_ket = hf_state

        if ket is not None:
            self.ket = ket
        if bra is not None:
            self.bra = bra
        if "name" in kwargs:
            self._name = kwargs.pop("name")
        else:
            self._name = "Expectation Value" if self.is_diagonal else "Transition Value"
        if operator is None:
            operator = "H"
        if isinstance(operator, str) and operator == "I":
            self._name = "Transition Element"
        self.operator = self.build_operator(operator)

    def _cached_terms(self, name: str, build: Callable) -> list[spex.FermionTerm]:
        """Return the terms of operator ``name`` built by ``build(c, h, g)``, cached by integral content.

        The key is the content of the integrals, not the molecule object, so deep copies share
        the terms and a molecule with rotated orbitals gets new ones. The last 8 operators are kept.
        """
        # Every braket of a molecule needs the same term list, so it is built once and
        # reused. The key is the content of the integrals, not the molecule object: copies
        # of a molecule share the terms, and a molecule whose orbitals were rotated must not
        # reuse the old ones.
        manager, integrals = self.molecule.integral_manager, None
        active = manager.active_space
        orbitals = (
            manager.orbital_coefficients.tobytes(),
            active
            and (*active.frozen_reference_orbitals, None, *active.active_orbitals),
        )
        known, digest = _DIGESTS.get(manager, (None, None))
        if known != orbitals:
            integrals = self._chem_integrals()
            c, h, g = integrals
            digest = sha1(h.tobytes())
            digest.update(g.tobytes())
            digest = (complex(c), digest.hexdigest())
            _DIGESTS[manager] = orbitals, digest
        key = (name, self.norb, *digest)
        if key in _OPERATOR_CACHE:
            _OPERATOR_CACHE.move_to_end(key)
            return _OPERATOR_CACHE[key]
        terms = build(*(integrals or self._chem_integrals()))
        return self._store_terms(key, terms)

    @staticmethod
    def _store_terms(key: tuple, terms: list) -> list[spex.FermionTerm]:
        """Keep ``terms`` for the next brakets with the same operator, and drop the least recent operator."""
        _OPERATOR_CACHE[key] = terms
        if len(_OPERATOR_CACHE) > _OPERATOR_CACHE_SIZE:
            _OPERATOR_CACHE.popitem(last=False)
        return terms

    def _chem_integrals(self) -> tuple:
        """Return the constant, one-body and two-body integrals (arrays) in chemists' ordering."""
        c, h, g = self.molecule.get_integrals()
        return c, h, g.reorder("chem").elems

    def _build_hamiltonian(self, c, h, g) -> list[spex.FermionTerm]:
        # Integrals in chemists notation g[p,q,r,s]=(pq|rs); spatial orbital p maps to
        # spin orbitals p (alpha) and p+norb (beta) in up-then-down ordering.
        """Return the molecular Hamiltonian as spex FermionTerms in up-then-down ordering.

        ``c`` is the constant, ``h`` the one-body and ``g`` the two-body integrals in chemists'
        (Mulliken) ordering.
        """
        norb = self.norb
        terms: list[spex.FermionTerm] = []
        if c is not None and abs(c) > _ZERO_TOL:
            terms.append(spex.FermionTerm([], [], complex(c)))
        for p in range(norb):
            for q in range(norb):
                if abs(h[p, q]) < _ZERO_TOL:
                    continue
                terms.append(spex.FermionTerm([p], [q], h[p, q]))
                terms.append(spex.FermionTerm([p + norb], [q + norb], h[p, q]))
        for p in range(norb):
            for q in range(norb):
                for r in range(norb):
                    for s in range(norb):
                        w = 0.5 * g[p, r, q, s]
                        if abs(w) < _ZERO_TOL:
                            continue
                        terms.append(spex.FermionTerm([q, p], [r, s], w))
                        terms.append(
                            spex.FermionTerm(
                                [q + norb, p + norb], [r + norb, s + norb], w
                            )
                        )
                        terms.append(spex.FermionTerm([q + norb, p], [r, s + norb], w))
                        terms.append(spex.FermionTerm([q, p + norb], [r + norb, s], w))
        return terms

    def _build_hcb_hamiltonian(self, c, h, g) -> list[spex.FermionTerm]:
        """Return the hard-core boson Hamiltonian as spex FermionTerms in up-then-down ordering.

        Each electron pair lives on the two spin orbitals of a spatial orbital, as in
        ``HybridBase.make_hamiltonian`` with ``two_qubit=True``. Arguments as in
        ``_build_hamiltonian``.
        """
        # Hardcore-boson Hamiltonian with each pair on two spin orbitals, as in
        # HybridBase.make_hamiltonian (make_bosonic_hamiltonian with two_qubit=True).
        # Integrals in chemists notation g[p,q,r,s]=(pq|rs); spatial orbital p maps to
        # spin orbitals p (alpha) and p+norb (beta) in up-then-down ordering.
        norb = self.norb
        terms: list[spex.FermionTerm] = []
        if c is not None and abs(c) > _ZERO_TOL:
            terms.append(spex.FermionTerm([], [], complex(c)))
        for i in range(norb):
            for j in range(norb):
                # pair hopping a^_{j,a} a^_{j,b} a_{i,b} a_{i,a}
                e1 = g[j, i, j, i]
                if i == j:
                    e1 += 2 * h[i, i]
                if abs(e1) > _ZERO_TOL:
                    terms.append(spex.FermionTerm([j, j + norb], [i + norb, i], e1))
                # pair-pair interaction n_{i,a} n_{i,b} n_{j,a} n_{j,b}
                if i != j:
                    e2 = 2 * g[j, j, i, i] - g[j, i, i, j]
                    if abs(e2) > _ZERO_TOL:
                        terms.append(
                            spex.FermionTerm(
                                [i, i + norb, j, j + norb],
                                [j + norb, j, i + norb, i],
                                e2,
                            )
                        )
        return terms

    @property
    def bra(self) -> FCircuit:
        """FCircuit or None : circuit preparing the bra state, in up-then-down ordering."""
        return self._bra

    @bra.setter
    def bra(self, bra):
        if not isinstance(bra, FCircuit):
            raise TypeError(f"FCircuit expected, received {type(bra).__name__}")
        if bra.initial_state is not None:
            self._init_state_bra = self.__qwvf_to_civect(bra.initial_state)
        bra = bra.to_upthendown(self.norb)
        self._bra = bra
        self._compiled_bra = _CompiledCircuit(bra)
        self._is_diagonal = self._variables = None

    @property
    def ket(self) -> FCircuit:
        """FCircuit or None : circuit preparing the ket state, in up-then-down ordering."""
        return self._ket

    @ket.setter
    def ket(self, ket):
        if not isinstance(ket, FCircuit):
            raise TypeError(f"FCircuit expected, received {type(ket).__name__}")
        if ket.initial_state is not None:
            self._init_state_ket = self.__qwvf_to_civect(ket.initial_state)
        ket = ket.to_upthendown(self.norb)
        self._ket = ket
        self._compiled_ket = _CompiledCircuit(ket)
        self._is_diagonal = self._variables = None

    @property
    def variables(self) -> list[Variable]:
        """list of Variable : variables of bra followed by ket, possibly with repetitions."""
        bra = self.bra.variables if self.bra is not None else []
        ket = self.ket.variables if self.ket is not None else []
        return bra + ket

    @property
    def init_state(self) -> tuple:
        """tuple of FermionicWaveFunction : initial states of bra and ket. Setting it sets both."""
        return self.__civect_to_qwvf(self._init_state_bra), self.__civect_to_qwvf(
            self._init_state_ket
        )

    @init_state.setter
    def init_state(self, init_state: QubitWaveFunction):
        self._init_state_bra = self.__qwvf_to_civect(init_state)
        self._init_state_ket = self.__qwvf_to_civect(init_state)

    @property
    def is_diagonal(self):
        """bool : True if bra and ket are the same, i.e. the braket is an expectation value."""
        if self._is_diagonal is None:
            self._is_diagonal = (
                self.bra is None or self.ket is None or self.bra == self.ket
            )
        return self._is_diagonal

    @property
    def U(self):
        """FCircuit or list of FCircuit : the ket if diagonal, otherwise ``[bra, ket]``. Needed by
        tequila Objectives.
        """
        return self.ket if self.is_diagonal else [self.bra, self.ket]

    def __civect_to_qwvf(self, state_dict: dict) -> FermionicWaveFunction:
        return FermionicWaveFunction(
            {k: v for k, v in state_dict.items() if abs(v) > _ZERO_TOL},
            self.norb,
            (self.n_alpha, self.n_beta),
        )

    def __qwvf_to_civect(self, wvf: QubitWaveFunction) -> dict:
        return _qwvf_to_civect(wvf, 2 * self.norb)

    def build_operator(
        self,
        operator: str
        | FermionOperator
        | QubitHamiltonian
        | list
        | list[spex.FermionTerm]
        | None = None,
    ) -> None | Callable | list[spex.FermionTerm]:
        # Supported: "I"/"H"/"HCB" or a Pauli string, openfermion FermionOperator, tequila QubitHamiltonian (callable on state dict)
        #             list of supported operators, spex.FermionTerm or list of it.

        """Convert an operator into a form spex can evaluate.

        Parameters
        ----------
        operator : str or number or FermionOperator or QubitHamiltonian or spex.FermionTerm or list
            "I" (identity), "H" (molecular Hamiltonian), "HCB" (hard-core boson Hamiltonian), a
            constant, an openfermion FermionOperator (interleaved spin orbital ordering), a tequila
            QubitHamiltonian, spex FermionTerms, or a list of these.

        Returns
        -------
        callable or list
            A callable acting on the state for "I" and a QubitHamiltonian, otherwise a list of
            spex terms.

        Raises
        ------
        TequilaException
            If the operator is not supported.
        """

        def from_string(operator: str) -> Callable | list[spex.FermionTerm]:
            if operator.upper() == "I":
                return identity
            elif operator.upper() == "H":
                return self._cached_terms("H", self._build_hamiltonian)
            elif operator.upper() == "HCB":
                return self._cached_terms("HCB", self._build_hcb_hamiltonian)

        if isinstance(operator, str) and operator.upper() not in ["I", "H", "HCB"]:
            # a Pauli string, as on the tequila backend
            operator = paulis.from_string(operator)
        if isinstance(operator, list):
            if all(isinstance(op, spex.FermionTerm) for op in operator):
                return operator
            # build every entry and merge them into one term list
            fermionic, pauli = [], []
            for op in operator:
                built = self.build_operator(op)
                if callable(built):  # identity
                    fermionic.append(spex.FermionTerm([], [], 1.0))
                elif built and isinstance(built[0], tuple):
                    pauli += built
                else:
                    fermionic += built
            if fermionic and pauli:
                raise TequilaException(
                    "Spex BraKet can't mix fermionic and qubit operators in one list"
                )
            operator = pauli if pauli else fermionic
        elif isinstance(operator, spex.FermionTerm):
            return [
                operator,
            ]
        elif isinstance(operator, str):
            operator = from_string(operator)
        elif isinstance(operator, Number):
            operator = [spex.FermionTerm([], [], complex(operator))]
        elif isinstance(operator, FermionOperator):
            # openfermion's terms dict already merges identical terms
            operator = normal_ordered(operator)
            key = ("FermionOperator", self.norb, frozenset(operator.terms.items()))
            if key in _OPERATOR_CACHE:
                _OPERATOR_CACHE.move_to_end(key)
                return _OPERATOR_CACHE[key]
            terms: list[spex.FermionTerm] = []
            for term, weight in operator.terms.items():
                if abs(weight) < _ZERO_TOL:
                    continue
                if len(term) == 0:
                    terms.append(spex.FermionTerm([], [], weight))
                    continue
                # openfermion terms act right-to-left; spex applies annihilation then creation
                # in vector order, so both lists are the reversed tuple order.
                creation = [i for i, a in term if a == 1]
                annihilation = [i for i, a in term if a == 0]
                # openfermion numbers spin-orbitals interleaved (even=alpha, odd=beta);
                # spex works internally in up-then-down ordering, remap the indices.
                creation = [i // 2 + (i % 2) * self.norb for i in creation]
                annihilation = [i // 2 + (i % 2) * self.norb for i in annihilation]
                terms.append(
                    spex.FermionTerm(
                        list(reversed(creation)), list(reversed(annihilation)), weight
                    )
                )
            operator = self._store_terms(key, terms)
        elif isinstance(operator, QubitHamiltonian):
            # spex evaluates <phi|H|psi> for a Pauli hamiltonian in one call, so
            # hand it the terms directly rather than building H|psi> in python.
            # Its Pauli routines index qubits MSB-first while its fermionic
            # states are LSB-indexed, so the indices are flipped here, once.
            n_qubits = 2 * self.norb
            terms = []
            for pauli_string in operator.paulistrings:
                weight = complex(pauli_string.coeff)
                if abs(weight) < _ZERO_TOL:
                    continue
                term = spex.ExpPauliTerm()
                term.pauli_map = {
                    n_qubits - 1 - q: p.upper() for q, p in pauli_string.items()
                }
                terms.append((term, weight))
            # an operator that vanished entirely still has to evaluate to zero
            operator = terms if terms else [spex.FermionTerm([], [], 0.0)]
        else:
            raise TequilaException(f"No operator {type(operator).__name__} supported")

        return operator

    def __call__(
        self, variables: list | dict | Variables = None, *args, **kwargs
    ) -> float:
        """Evaluate the braket, see ``simulate``."""
        if variables is None:
            variables = {}
        return self.simulate(variables=variables)

    def simulate(self, variables: list | dict | Variables = None) -> float:
        """Evaluate the braket for the given variable values.

        Parameters
        ----------
        variables : dict or Variables, optional
            Values of the circuit variables, keyed by Variable or name.

        Returns
        -------
        float
            Real part of the braket.

        Raises
        ------
        TequilaException
            If a variable value is missing or ``variables`` has the wrong type.
        """
        variables = {} if variables is None else variables
        check_variables = {k: k in variables for k in self.extract_variables()}
        if not all(list(check_variables.values())):
            raise TequilaException(
                "Objective did not receive all variables:\n"
                "You gave\n"
                f" {variables}\n"
                " but the objective depends on\n"
                f" {self.extract_variables()}\n"
                " missing values for\n"
                f" {[k for k, v in check_variables.items() if not v]}"
            )
        if isinstance(variables, Variables):
            variables = variables.store
        if not isinstance(variables, dict):
            raise TequilaException(
                f"variables must be a dict or tequila Variables, received {type(variables).__name__}"
            )

        # Normalize keys: Variable objects and their names are both accepted.
        dvars = {}
        for k, val in variables.items():
            name = getattr(k, "name", k)
            dvars[name] = val
            if isinstance(k, Variable):
                dvars[k] = val

        ket = self._compiled_ket
        bra = ket if self.is_diagonal else self._compiled_bra
        basis = self._basis(bra, ket)
        angles = bra.angles(dvars), ket.angles(dvars)
        if basis.last_variables != dvars:
            basis.last_variables, basis.values = dict(dvars), {}
        # the same circuits, angles and operator at the same variables: the value is known
        # (the operator is stored too, so that its id is not used again)
        key = (*angles, id(self.operator))
        if key not in basis.values:
            basis.values[key] = self._evaluate(basis, bra, ket, *angles), self.operator
        return basis.values[key][0]

    def _basis(self, bra: _CompiledCircuit, ket: _CompiledCircuit) -> _Basis:
        """Return the basis of the braket, shared with the brakets of the same circuits up to the angles."""
        initial_bra = self._init_state_ket if bra is ket else self._init_state_bra
        key = (
            tuple(initial_bra.items()),
            tuple(self._init_state_ket.items()),
            bra.structure,
            ket.structure,
            2 * self.norb,
        )
        if self._basis_key != key:
            basis = _BASES.get(key)
            if basis is None:
                runs = [(self._init_state_ket, ket)]
                if bra is not ket:
                    runs.append((initial_bra, bra))
                basis = _BASES[key] = _Basis(runs, 2 * self.norb)
            self._basis_key, self._current_basis = key, basis
        return self._current_basis

    def _evaluate(self, basis, bra, ket, angles_bra, angles_ket) -> float:
        """Run the circuits and return the real part of the braket."""
        ket_state = ket(basis.to_vector(self._init_state_ket), angles_ket, basis)
        bra_state = ket_state
        if bra is not ket:
            bra_state = bra(basis.to_vector(self._init_state_bra), angles_bra, basis)

        if callable(self.operator):  # identity
            return float(real(vdot(bra_state, ket_state)))
        if self.operator and isinstance(self.operator[0], tuple):
            # list of (ExpPauliTerm, weight): a qubit hamiltonian, evaluated by spex
            bra_state, ket_state = basis.to_dict(bra_state), basis.to_dict(ket_state)
            if not bra_state or not ket_state:
                return 0.0
            result = spex.expectation_value(
                bra_state, ket_state, self.operator, 2 * self.norb
            )
        elif (matrix := basis.matrix(self.operator)) is not None:
            result = vdot(bra_state, matrix @ ket_state)
        else:
            result = spex.expectation_value_fermionic(
                basis.to_dict(bra_state), basis.to_dict(ket_state), self.operator
            )
        return float(real(result))

    def extract_variables(self) -> list[Variable]:
        """Return the unique variables of bra and ket."""
        if self._variables is None:
            bra = [] if self.bra is None else self.bra.extract_variables()
            ket = [] if self.ket is None else self.ket.extract_variables()
            in_ket = set(ket)
            self._variables = [v for v in bra if v not in in_ket] + ket
        return list(self._variables)

    def __str__(self):
        res = ""
        if self.is_diagonal:
            res += f"{self._name} with indices: {self.ket} with variables {self.params_ket}"
        else:
            res += (
                f"{self._name} with Bra= {self.bra} with variables {self.params_bra}\n"
            )
            res += f"{len(self._name) * ' '} with Ket= {self.ket} with variables {self.params_ket}"
        return res

    def __repr__(self):
        return self.__str__()

    def count_measurements(self) -> int:
        """Return a cost measure of the braket: ``norb**4``, the size of the two-body integrals."""
        return self.norb**4

    @property
    def molecule(self) -> QuantumChemistryBase:
        """QuantumChemistryBase : molecule of the braket.

        Setting it only reads the number of orbitals and of alpha/beta electrons; the Hamiltonian
        is built from the integrals when it is needed, and cached.
        """
        return self._molecule

    @molecule.setter
    def molecule(self, molecule: QuantumChemistryBase):
        self._molecule = molecule
        self.norb = molecule.n_orbitals
        self.spin = (molecule.parameters.multiplicity - 1) / 2
        self.n_alpha = int((molecule.n_electrons + 2 * self.spin) // 2)
        self.n_beta = int((molecule.n_electrons - 2 * self.spin) // 2)


def _qwvf_to_civect(wvf: QubitWaveFunction, n_qubits: int) -> dict:
    """Convert a QubitWaveFunction to a {bitstring: amplitude} dict in LSB numbering."""
    wvf.n_qubits = n_qubits
    result = {}
    for bs, coeff in wvf.items():
        key = int(bs)
        if wvf.numbering != BitNumbering.LSB:
            key = reverse_int_bits(key, n_qubits)
        if abs(coeff) > _ZERO_TOL:
            result[key] = complex(coeff)
    return result


def _civect_to_qwvf(state_dict: dict, n_qubits: int) -> QubitWaveFunction:
    """Convert a {bitstring: amplitude} dict to a QubitWaveFunction with LSB numbering."""
    wvf = QubitWaveFunction(n_qubits=n_qubits, numbering=BitNumbering.LSB)
    wvf._state = {
        int(k): complex(v) for k, v in (state_dict or {}).items() if abs(v) > _ZERO_TOL
    }
    return wvf


def _act(basis, creation, annihilation):
    """Apply products of creation and annihilation operators to every basis state.

    ``creation`` and ``annihilation`` have one row per product. The operators act in row order,
    annihilation first, as in spex. Return, for every product and state that is not destroyed, the
    row of the product, the position of the state, the state it becomes and the sign.
    """
    creation = asarray(creation, dtype=basis.dtype)
    annihilation = asarray(annihilation, dtype=basis.dtype)
    alive = True
    masks = []
    for orbitals in (annihilation, creation):
        # an operator that appears twice destroys every state
        ordered = sort(orbitals, axis=1)
        distinct = (ordered[:, 1:] != ordered[:, :-1]).all(axis=1)
        alive = alive & asarray(distinct, dtype=bool)[:, None]
        masks.append(bitwise_or.reduce(1 << orbitals, axis=1, initial=0)[:, None])
    destroyed, created = masks
    alive = alive & asarray(basis & destroyed == destroyed, dtype=bool)
    alive = alive & asarray((basis ^ destroyed) & created == 0, dtype=bool)
    row, where = nonzero(alive)
    state, sign = basis[where], ones(len(where))
    for orbitals in (annihilation, creation):
        for p in orbitals[row].T:
            # parity of the electrons below p
            parity = state & ((1 << p) - 1)
            shift = 1 << int(p.max(initial=0)).bit_length()
            while shift > 1:
                shift //= 2
                parity = parity ^ (parity >> shift)
            sign = sign * (1 - 2 * (parity & 1).astype(float))
            state = state ^ (1 << p)
    return row, where, state, sign


class _Basis:
    """Basis states that circuits reach from their initial states, with the excitations and operators on them.

    States are vectors of amplitudes on ``states`` (sorted bitstrings). What does not depend on the
    angles is computed once: which amplitudes an excitation mixes, and the matrix of an operator.

    Parameters
    ----------
    runs : list of tuple
        Pairs (initial state ``{bitstring: amplitude}``, ``_CompiledCircuit``).
    n_qubits : int
        Number of spin orbitals.
    """

    def __init__(self, runs: list, n_qubits: int):
        self._pairs = {}
        self._matrices = {}
        # values of the brakets at the last variables, see SpexExpval.simulate
        self.last_variables, self.values = None, {}
        # bitstrings that do not fit in 64 bits are python integers
        dtype = int64 if n_qubits < 63 else object
        self.states = array([], dtype=dtype)
        for initial, circuit in runs:
            reached = array(sorted(initial), dtype=dtype)
            for _, ops, commuting in circuit.gates:
                size = -1
                while size != len(reached):
                    size = len(reached)
                    for creation, annihilation, _ in ops:
                        if annihilation is None:
                            continue
                        new = [
                            _act(reached, [to], [origin])[2]
                            for to, origin in (
                                (creation, annihilation),
                                (annihilation[::-1], creation[::-1]),
                            )
                        ]
                        reached = union1d(reached, concatenate(new))
                    if commuting:  # each term acts once
                        break
            self.states = union1d(self.states, reached)

    def _find(self, states):
        """Return the positions of ``states`` in the basis and whether they are in it."""
        position = minimum(
            searchsorted(self.states, states), max(len(self.states) - 1, 0)
        )
        return position, self.states[position] == states

    def pairs(self, creation: tuple, annihilation: tuple) -> tuple:
        """Return positions k, l and signs s with ``A|k> = s|l>`` for the excitation A."""
        key = (creation, annihilation)
        if key not in self._pairs:
            _, k, states, sign = _act(self.states, [creation], [annihilation])
            # a partner outside of the basis has amplitude zero whenever A acts
            l, inside = self._find(states)
            self._pairs[key] = k[inside], l[inside], sign[inside]
        return self._pairs[key]

    def matrix(self, terms: list) -> csr_matrix | None:
        """Return the sparse matrix of a list of spex FermionTerms, kept for the next call.

        None at the first call and for a large basis: building the matrix takes longer than one
        evaluation with spex.
        """
        if len(self.states) > _MAX_MATRIX_DIM:
            return None
        if id(terms) not in self._matrices:
            # the list is stored too, so that its id is not used again
            self._matrices[id(terms)] = terms, None
            return None
        if self._matrices[id(terms)][1] is None:
            groups = {}
            for term in terms:
                op = (term.creation_idx, term.annihilation_idx, term.weight)
                groups.setdefault((len(op[0]), len(op[1])), []).append(op)
            rows, cols, data = [zeros(0, dtype=int)], [zeros(0, dtype=int)], [zeros(0)]
            # many terms at once, in blocks of about 1e6 pairs of a term and a state
            block = 1 + 10**6 // max(len(self.states), 1)
            for group in groups.values():
                for start in range(0, len(group), block):
                    creation, annihilation, weights = zip(*group[start : start + block])
                    row, k, states, sign = _act(self.states, creation, annihilation)
                    l, inside = self._find(states)
                    rows.append(l[inside])
                    cols.append(k[inside])
                    data.append((array(weights)[row] * sign)[inside])
            data = concatenate(data)
            if not data.imag.any():
                data = data.real
            matrix = csr_matrix(
                (data, (concatenate(rows), concatenate(cols))),
                shape=(len(self.states),) * 2,
            )
            self._matrices[id(terms)] = terms, matrix
        return self._matrices[id(terms)][1]

    def to_vector(self, state: dict):
        """Convert ``{bitstring: amplitude}`` to a vector, real if all amplitudes are."""
        amplitudes = array(list(state.values()), dtype=complex)
        if not amplitudes.imag.any():
            amplitudes = amplitudes.real
        vector = zeros(len(self.states), dtype=amplitudes.dtype)
        if state:
            vector[self._find(array(list(state), dtype=self.states.dtype))[0]] = (
                amplitudes
            )
        return vector

    def to_dict(self, vector) -> dict:
        """Convert a vector to ``{bitstring: amplitude}`` without the zeros."""
        where = flatnonzero(abs(vector) > _ZERO_TOL)
        return {int(k): complex(v) for k, v in zip(self.states[where], vector[where])}


class _CompiledCircuit:
    """Gates of an (up-then-down) FCircuit translated once into excitations.

    Simulating the circuit then only has to resolve the angles.

    Parameters
    ----------
    circuit : FCircuit or None
        Circuit to compile. None gives an empty circuit.
    """

    def __init__(self, circuit: FCircuit | None):
        from ..minimize import compile

        # list of (parameter, ((creation, annihilation, weight) or (phase mask, None, weight), ...), terms commute) per gate
        self.gates = []
        for gate in [] if circuit is None else circuit.gates:
            ops = []
            if gate.indices is None:
                # generic generator, normal ordered: apply each term w*A + h.c. (the terms commute, see GenericFermionicOperation)
                G = gate.generators[0]
                for term, w in G.terms.items():
                    creation = tuple(p for p, a in term if a)
                    annihilation = tuple(p for p, a in term if not a)
                    if creation == annihilation:
                        # diagonal term: w * (-1)^(k(k-1)/2) * n_p1 ... n_pk, a phase
                        k = len(creation)
                        ops.append(
                            (
                                sum(1 << p for p in creation),
                                None,
                                w.real * (-1) ** (k * (k - 1) // 2),
                            )
                        )
                    elif (
                        creation > annihilation
                    ):  # the adjoint term is skipped, the pairs contain it
                        ops.append((creation, annihilation, complex(w)))
            else:
                # each excitation maps to (creation=[to...], annihilation=[from...], 1j): (p, q) destroys p and creates q
                for term_pairs in gate.indices:
                    creation = tuple(p[1] for p in term_pairs)
                    annihilation = tuple(p[0] for p in term_pairs)
                    if creation == annihilation:
                        # generator a+_p a_p - h.c. = 0, so the gate is exp(-i*theta/2*n_p)
                        ops.append((sum(1 << p for p in creation), None, 1.0))
                        continue
                    n_pairs = len(term_pairs)
                    weight = 1.0j * ((-1) ** (n_pairs * (n_pairs - 1) // 2))
                    ops.append((creation, annihilation, weight))
            parameter = gate.variables
            if isinstance(parameter, Objective) and parameter.has_expectationvalues():
                parameter = compile(parameter)
            self.gates.append(
                (parameter, tuple(ops), gate.indices is not None or gate.commuting)
            )
        # equal for circuits that differ only in the angles
        self.structure = tuple(gate[1:] for gate in self.gates)

    def angles(self, dvars: dict) -> tuple:
        """Return the angle of every gate for the variables in ``dvars``."""
        return tuple(
            float(parameter.map_variables(dvars))
            if isinstance(parameter, Variable)
            else float(parameter(dvars))
            if isinstance(parameter, Objective)
            else float(parameter)
            for parameter, _, _ in self.gates
        )

    def __call__(self, vector, angles: tuple, basis: _Basis):
        """Return ``vector`` (amplitudes on ``basis``) after all gates, with one angle per gate."""
        vector = vector.copy()
        for (_, ops, commuting), theta in zip(self.gates, angles):
            if not commuting:
                vector = expm_multiply(
                    -0.5j * theta * self._generator(ops, basis), vector.astype(complex)
                )
                continue
            for creation, annihilation, weight in ops:
                if annihilation is None:
                    filled = asarray(basis.states & creation == creation, dtype=bool)
                    vector = vector * exp(-0.5j * theta * weight * filled)
                    continue
                # exp(-i theta/2 (w A + h.c.)) rotates every pair |k>, A|k> = s|l>
                k, l, sign = basis.pairs(creation, annihilation)
                size = abs(weight)
                c = cos(0.5 * theta * size)
                mix = -1j * sin(0.5 * theta * size) * weight / size
                if mix.imag == 0:
                    mix = mix.real
                elif not iscomplexobj(vector):
                    vector = vector.astype(complex)
                vk, vl = vector[k], vector[l]
                vector[k] = c * vk - mix.conjugate() * sign * vl
                vector[l] = c * vl + mix * sign * vk
        return vector

    @staticmethod
    def _generator(ops: tuple, basis: _Basis) -> csr_matrix:
        """Return the matrix of a generator whose terms do not commute.

        spex has no such gate. The basis contains every state the generator connects to the state
        (the electron number and :math:`S_z` sector at most, never the whole Fock space).
        """
        G = csr_matrix((len(basis.states),) * 2, dtype=complex)
        for creation, annihilation, weight in ops:
            if annihilation is None:
                filled = basis.states & creation == creation
                k = l = flatnonzero(filled)
                data = 0.5 * weight * ones(len(k))
            else:
                k, l, sign = basis.pairs(creation, annihilation)
                data = weight * sign
            term = csr_matrix((data, (l, k)), shape=G.shape)
            G = G + term + term.conj().T
        return G


def spex_circuit_simulator(
    U, variables, n_orb=None, **backend_kwargs
) -> FermionicWaveFunction:
    """Simulate an FCircuit with spex and return the final wavefunction.

    Parameters
    ----------
    U : FCircuit
        Circuit to simulate. Its initial state is used if present, otherwise the
        vacuum.
    variables : dict, optional
        Values of the circuit variables.
    n_orb : int, optional
        Number of spatial orbitals. Default is inferred from the circuit.
    **backend_kwargs
        Ignored.

    Returns
    -------
    FermionicWaveFunction
        Final state, sparse: only the determinants that are reached are stored. Its ``nelec``
        is that of the first determinant of the initial state, ``(0, 0)`` for the vacuum.
    """
    if n_orb is None:
        n_orb = int(ceil((U.max_qubit() + 1) / 2))
    n_qubits = 2 * n_orb

    # Capture the initial state before to_upthendown, which mutates its n_qubits.
    initial_state = U.initial_state
    state = (
        _qwvf_to_civect(initial_state, n_qubits) if initial_state is not None else {}
    )

    U = U.to_upthendown(n_orb)

    dvars = {}
    if variables is not None:
        for k, val in variables.items():
            name = getattr(k, "name", k)
            dvars[name] = val
            if isinstance(k, Variable):
                dvars[k] = val

    # the sector of the first determinant of the initial state, alpha in the low n_orb bits
    key = next(iter(state), 0)
    nelec = ((key & ((1 << n_orb) - 1)).bit_count(), (key >> n_orb).bit_count())
    circuit = _CompiledCircuit(U)
    basis = _Basis([(state, circuit)], n_qubits)
    vector = circuit(basis.to_vector(state), circuit.angles(dvars), basis)
    return FermionicWaveFunction(basis.to_dict(vector), n_orb, nelec)
