"""Fermionic backend ``"spex"``: sunrise's own sparse wavefunction simulator.

States are stored as sparse dictionaries {bitstring: amplitude} in
up-then-down spin orbital ordering. The wavefunctions it takes and returns are
sparse ``FermionicWaveFunction`` objects: only the electron number is fixed, so
gates that flip a spin are fine.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from hashlib import sha1
from numbers import Number

import spex_tequila as spex
from numpy import ceil, exp, pi, real, zeros
from openfermion import FermionOperator, normal_ordered
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm_multiply
from tequila import QubitHamiltonian, QubitWaveFunction, TequilaException, Variable
from tequila.hamiltonian import paulis
from tequila.objective.objective import Objective, Variables
from tequila.utils.bitstrings import BitNumbering, reverse_int_bits

from sunrise.fermionic_operations.circuit import FCircuit
from sunrise.fermionic_operations.wavefunction import FermionicWaveFunction
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase

from ..fermionic_braket import FermBraketImpl

_ZERO_TOL = 1e-12

# (operator name, norb, core energy, integrals hash) -> terms, least recently used
# entries dropped first, see SpexExpval._cached_terms
_OPERATOR_CACHE: OrderedDict = OrderedDict()
_OPERATOR_CACHE_SIZE = 8


class SpexExpval:
    """Braket (overlap, expectation value or transition element) evaluated with the ``"spex"`` backend.

    The molecular Hamiltonian is built from the molecule's integrals and cached, so brakets of a
    molecule with the same integrals share it. Circuits are compiled once into spex terms and
    applied to the initial state (Hartree-Fock unless a circuit defines one) as sequences of
    fermionic excitations.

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
        # reused. The key is the content of the integrals, not the molecule object:
        # the gradient deep-copies the brakets (molecule included), and a molecule whose
        # orbitals were rotated must not reuse the old terms.
        c, h, g = self.molecule.get_integrals()
        g = g.reorder("chem").elems
        digest = sha1(h.tobytes())
        digest.update(g.tobytes())
        key = (name, self.norb, complex(c), digest.hexdigest())
        if key in _OPERATOR_CACHE:
            _OPERATOR_CACHE.move_to_end(key)
            return _OPERATOR_CACHE[key]
        terms = build(c, h, g)
        _OPERATOR_CACHE[key] = terms
        if len(_OPERATOR_CACHE) > _OPERATOR_CACHE_SIZE:
            _OPERATOR_CACHE.popitem(last=False)
        return terms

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
        return self.bra is None or self.ket is None or self.bra == self.ket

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
                return lambda x: x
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
            operator = terms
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

        check_variables = {
            k: (k in dvars or getattr(k, "name", None) in dvars)
            for k in self.extract_variables()
        }
        if not all(check_variables.values()):
            missing = [k for k, v in check_variables.items() if not v]
            raise TequilaException(
                f"Objective did not receive all variables: {variables} given, missing {missing}"
            )

        ket_state = self._apply_circuit(self._init_state_ket, self._compiled_ket, dvars)
        if self.is_diagonal:
            bra_state = ket_state
        else:
            bra_state = self._apply_circuit(
                self._init_state_bra, self._compiled_bra, dvars
            )

        if callable(self.operator):
            ket_state = self.operator(ket_state)
        if (
            isinstance(self.operator, list)
            and self.operator
            and isinstance(self.operator[0], tuple)
        ):
            # list of (ExpPauliTerm, weight): a qubit hamiltonian, evaluated by spex
            if not bra_state or not ket_state:
                return 0.0
            result = spex.expectation_value(
                bra_state, ket_state, self.operator, 2 * self.norb
            )
        elif isinstance(self.operator, list):
            result = spex.expectation_value_fermionic(
                bra_state, ket_state, self.operator
            )
        else:
            result = spex.expectation_value_fermionic(
                bra_state, ket_state, [spex.FermionTerm([], [], 1.0)]
            )
        return float(real(result))

    def extract_variables(self) -> list[Variable]:
        """Return the unique variables of bra and ket."""
        variables_bra = []
        variables_ket = []
        uniques_bra = []
        if self.bra is not None:
            variables_bra = self.bra.extract_variables()
        if self.ket is not None:
            variables_ket = self.ket.extract_variables()
        for v in variables_bra:
            if v not in variables_ket:
                uniques_bra.append(v)
        return uniques_bra + variables_ket

    def _apply_circuit(self, state: dict, circuit, dvars: dict) -> dict:
        """Apply ``circuit`` to the state dictionary ``state``."""
        return _apply_circuit_to_state(state, circuit, dvars)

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


def _expm_generator(ops: list, theta: float, state: dict) -> dict:
    r"""Apply :math:`e^{-i \theta G / 2}` to ``state``, for a generator whose terms do not commute.

    ``ops`` are the compiled terms of :math:`G`. spex only exponentiates one term at a time, so
    :math:`G` is built as a sparse matrix on the determinants :math:`G` connects to ``state``
    (the electron number and :math:`S_z` sector, never the whole Fock space) and exponentiated
    with ``scipy.sparse.linalg.expm_multiply``. A term :math:`g = (w A + \bar w A^\dagger) / |w|`
    has :math:`g^3 = g`, so :math:`e^{-i \varphi g} = 1 - i \sin\varphi\, g + (\cos\varphi - 1) g^2`
    and the exponentials at :math:`\varphi = \pm\pi/2` give :math:`g = (E_- - E_+) / 2i`.
    """

    def apply_G(psi):
        out = {}
        for diagonal, term in ops:
            if term is None:
                mask, weight = diagonal
                terms = {k: weight * v for k, v in psi.items() if k & mask == mask}
            else:
                w = abs(term.weight)
                plus = spex.apply_fermion_excitation(psi, term, pi / w)
                minus = spex.apply_fermion_excitation(psi, term, -pi / w)
                terms = {
                    k: w * (minus.get(k, 0) - plus.get(k, 0)) / 2j
                    for k in {*plus, *minus}
                }
            for k, v in terms.items():
                out[k] = out.get(k, 0) + v
        return out

    columns, frontier = {}, list(state)
    while frontier:
        k = frontier.pop()
        columns[k] = {i: v for i, v in apply_G({k: 1.0}).items() if abs(v) > _ZERO_TOL}
        frontier += [i for i in columns[k] if i not in columns and i not in frontier]
    index = {k: n for n, k in enumerate(columns)}
    entries = [
        (index[i], index[k], v) for k, c in columns.items() for i, v in c.items()
    ]
    rows, cols, data = zip(*entries) if entries else ((), (), ())
    G = csc_matrix((data, (rows, cols)), shape=(len(index),) * 2, dtype=complex)
    vec = zeros(len(index), dtype=complex)
    for k, v in state.items():
        vec[index[k]] = v
    vec = expm_multiply(-0.5j * theta * G, vec)
    return {k: complex(vec[n]) for k, n in index.items() if abs(vec[n]) > _ZERO_TOL}


class _CompiledCircuit:
    """Gates of an (up-then-down) FCircuit translated once into spex terms.

    Simulating the circuit then only has to resolve the angles.

    Parameters
    ----------
    circuit : FCircuit or None
        Circuit to compile. None gives an empty circuit.
    """

    def __init__(self, circuit: FCircuit | None):
        # list of (parameter, [((phase mask, weight), None) or (None, FermionTerm)], terms commute) per gate
        self.gates = []
        if circuit is None:
            return
        for gate in circuit.gates:
            ops = []
            if gate.indices is None:
                # generic generator, normal ordered: apply each term w*A + h.c. (the terms commute, see GenericFermionicOperation)
                G = gate.generators[0]
                for term, w in G.terms.items():
                    creation = [p for p, a in term if a]
                    annihilation = [p for p, a in term if not a]
                    if creation == annihilation:
                        # diagonal term: w * (-1)^(k(k-1)/2) * n_p1 ... n_pk, applied as a phase by hand as below
                        k = len(creation)
                        ops.append(
                            (
                                (
                                    sum(1 << p for p in creation),
                                    w.real * (-1) ** (k * (k - 1) // 2),
                                ),
                                None,
                            )
                        )
                    elif (
                        creation > annihilation
                    ):  # the adjoint term is skipped, spex adds h.c.
                        ops.append(
                            (None, spex.FermionTerm(creation, annihilation, complex(w)))
                        )
                self.gates.append((gate.variables, ops, gate.commuting))
                continue
            if not gate.indices:
                continue
            # each excitation maps to FermionTerm(creation_idx=[to...], annihilation_idx=[from...], 1j): (p, q) destroys p and creates q
            for term_pairs in gate.indices:
                creation = [p[1] for p in term_pairs]
                annihilation = [p[0] for p in term_pairs]
                if creation == annihilation:
                    # spex drops a+_p a_p terms (generator a+_p a_p - h.c. = 0), so apply exp(-i*theta/2*n_p) by hand
                    ops.append(((sum(1 << p for p in creation), 1.0), None))
                    continue
                n_pairs = len(term_pairs)
                weight = 1.0j * ((-1) ** (n_pairs * (n_pairs - 1) // 2))
                ops.append((None, spex.FermionTerm(creation, annihilation, weight)))
            self.gates.append((gate.variables, ops, True))

    def __call__(self, state: dict, dvars: dict) -> dict:
        """Apply the compiled gates to ``state`` (``{bitstring: amplitude}``) with the angles in ``dvars``."""
        from sunrise import simulate

        state = {} if state is None else state
        result = {int(k): complex(v) for k, v in state.items() if abs(v) > _ZERO_TOL}
        for parameter, ops, commuting in self.gates:
            if isinstance(parameter, Variable):
                theta = float(parameter.map_variables(dvars))
            elif isinstance(parameter, Objective):
                theta = float(simulate(parameter, dvars))
            else:
                theta = parameter
            if not commuting:
                result = _expm_generator(ops, theta, result)
                continue
            for diagonal, term in ops:
                if term is None:
                    mask, weight = diagonal
                    phase = exp(-0.5j * theta * weight)
                    result = {
                        k: v * phase if k & mask == mask else v
                        for k, v in result.items()
                    }
                else:
                    result = spex.apply_fermion_excitation(result, term, theta)
        return result


def _apply_circuit_to_state(state: dict, circuit, dvars: dict) -> dict:
    """Apply all gates of ``circuit`` (an FCircuit or ``_CompiledCircuit``) to ``state``, with variables from ``dvars``."""
    if not isinstance(circuit, _CompiledCircuit):
        circuit = _CompiledCircuit(circuit)
    return circuit(state, dvars)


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
    state = _apply_circuit_to_state(state, U, dvars)
    return FermionicWaveFunction(
        {k: v for k, v in state.items() if abs(v) > _ZERO_TOL}, n_orb, nelec
    )
