"""Fermionic backend ``"fqe"``: simulation with OpenFermion-FQE on number- and spin-conserving
wavefunctions.
"""

from __future__ import annotations

from ctypes import ArgumentError
from numbers import Number

import fqe
import tequila as tq
from fqe.hamiltonians.diagonal_coulomb import DiagonalCoulomb
from fqe.hamiltonians.sparse_hamiltonian import SparseHamiltonian
from numpy import exp, ndarray
from openfermion import hermitian_conjugated
from tequila import BitNumbering, QubitHamiltonian, QubitWaveFunction, TequilaException
from tequila.hamiltonian.paulis import from_string

from sunrise.fermionic_operations.circuit import FCircuit
from sunrise.utils.fermionic_utils import *

from ..fermionic_braket import FermBraketImpl


class FQEBraKet:
    """Braket (overlap, expectation value or transition element) evaluated with the ``"fqe"`` backend.

    Circuits are converted to products of fermionic excitation generators that
    are applied by time evolution to an FQE wavefunction (Hartree-Fock unless the
    circuit defines an initial state).

    Parameters
    ----------
    braket : FermBraketImpl
        Braket to evaluate. Its molecule is required.
    *args, **kwargs
        Ignored.

    Raises
    ------
    TequilaException
        If the operator is not "H"/"hamiltonian", "HCB", "I"/"identity", a
        FermionOperator or a float.

    Notes
    -----
    Terms of a FermionOperator that change :math:`S_z` are dropped, they vanish on the
    fixed-:math:`S_z` FQE wavefunctions (FQE refuses them). Operators with terms beyond two-body
    (e.g. RDM elements after an ``rdm_trafo``) are evaluated as ``SparseHamiltonian``: FQE's
    general Hamiltonian evaluates them wrongly.

    References
    ----------
    N. C. Rubin et al., Quantum 5, 568 (2021).
    """

    def __init__(self, braket: FermBraketImpl, *args, **kwargs):
        self.ket_instructions = None
        self.ket_angles = None  # all variables including function objects
        self.ket_extract_variables_names = None  # only unique variables
        self.ket_original_obj = None
        self.ket_generator = None
        self.bra_instructions = None
        self.bra_angles = None
        self.bra_extract_variables_names = None
        self.bra_original_obj = None
        self.bra_generator = None
        self.fermion_operator = None
        self.overlap_factor = 1.0  # result without h_fqe: overlap_factor * <bra|ket>

        ket = braket.ket
        bra = braket.bra
        mol = braket.molecule
        operator = braket.operator
        self.n_ele = mol.n_electrons
        self.n_orbitals = mol.n_orbitals

        if isinstance(operator, str) and operator.lower() not in [
            "h",
            "hamiltonian",
            "hcb",
            "i",
            "identity",
        ]:
            operator = from_string(operator)
        if isinstance(operator, QubitHamiltonian):
            # Jordan-Wigner with up-then-down qubits back to fermions, as for the other backends
            n_modes = 2 * self.n_orbitals
            fop = openfermion.reverse_jordan_wigner(
                operator.to_openfermion(), n_qubits=n_modes
            )
            fop = openfermion.reorder(
                fop, openfermion.up_then_down, num_modes=n_modes, reverse=True
            )
            # terms changing the number of alpha or beta electrons leave the (n_ele, 0) sector of fqe
            operator = openfermion.FermionOperator()
            for term, coeff in fop.terms.items():
                if all(
                    sum(1 if a else -1 for p, a in term if p % 2 == spin) == 0
                    for spin in (0, 1)
                ):
                    operator += openfermion.FermionOperator(term, coeff)
        if isinstance(operator, openfermion.FermionOperator):
            # fqe evaluates an operator that is only a constant c as c + 1: use the number instead
            normal_ordered = openfermion.normal_ordered(operator)
            if all(term == () for term in normal_ordered.terms):
                operator = normal_ordered.terms.get((), 0.0)

        if isinstance(operator, str):
            if operator.lower() == "h" or operator.lower() == "hamiltonian":
                c, h, g = mol.get_integrals()
                h_of = make_fermionic_hamiltonian(
                    one_body_integrals=h, two_body_integrals=g.elems, constant=c
                )
                self.h_fqe = fqe.get_hamiltonian_from_openfermion(
                    h_of, norb=self.n_orbitals
                )
            elif operator.lower() == "hcb":
                # the hardcore-boson Hamiltonian has a 4-body term, which fqe stores as a dense
                # (2*norb)**8 tensor: the restricted 2-body integrals are equivalent on seniority-zero states
                c, h, g = mol.get_integrals(ordering="chem")
                h, g.elems = hcb_restricted_integrals(h, g.elems)
                h_of = make_fermionic_hamiltonian(
                    one_body_integrals=h,
                    two_body_integrals=g.reorder("of").elems,
                    constant=c,
                )
                self.h_fqe = fqe.get_hamiltonian_from_openfermion(
                    h_of, norb=self.n_orbitals
                )
            elif operator.lower() == "i" or operator.lower() == "identity":
                self.h_fqe = None
        elif isinstance(
            operator, openfermion.ops.operators.fermion_operator.FermionOperator
        ):
            # fqe refuses spin-flip terms, they vanish on its fixed-Sz states anyway
            kept = openfermion.FermionOperator()
            for term, coeff in operator.terms.items():
                if sum((1 - 2 * (i % 2)) * (2 * d - 1) for i, d in term) == 0:
                    kept += openfermion.FermionOperator(term, coeff)
            if not kept.terms:
                self.h_fqe = None
                self.overlap_factor = 0.0
            elif max(map(len, kept.terms)) > 4:
                # fqe's General Hamiltonian gets terms beyond two-body wrong (e.g. after an rdm_trafo)
                self.h_fqe = SparseHamiltonian(kept)
            else:
                self.h_fqe = fqe.get_hamiltonian_from_openfermion(
                    kept, norb=mol.n_orbitals
                )
            self.fermion_operator = kept
        elif isinstance(operator, Number):
            self.h_fqe = None
            self.overlap_factor = operator
        else:
            raise TequilaException(f"Not recognized format {type(operator)}")

        bin_dict = generate_of_binary_dict(self.n_orbitals, self.n_ele // 2)

        # initalize ket properties
        self.ket = ket.to_udud(norb=self.n_orbitals)
        self.ket_wfn = fqe.Wavefunction(
            param=[[self.n_ele, 0, self.n_orbitals]]
        )  # probably only works for H
        if ket.initial_state is None:
            self.ket_wfn.set_wfn(strategy="hartree-fock")
        else:
            set_init_state(
                wfn=self.ket_wfn,
                n_ele=self.n_ele,
                n_orb=self.n_orbitals,
                init_state=ket.initial_state,
                bin_dict=bin_dict,
            )

        self.bra = bra.to_udud(norb=self.n_orbitals)
        self.bra_wfn = fqe.Wavefunction(param=[[self.n_ele, 0, self.n_orbitals]])
        if bra is not None and bra.initial_state is None:
            self.bra_wfn.set_wfn(strategy="hartree-fock")
        else:
            set_init_state(
                wfn=self.bra_wfn,
                n_ele=self.n_ele,
                n_orb=self.n_orbitals,
                init_state=bra.initial_state,
                bin_dict=bin_dict,
            )

        self.ket_time_evolved = None
        self.bra_time_evolved = None

    def __call__(self, variables: dict | list | None = None, *args, **kwargs) -> float:
        """Evaluate the braket for the given variable values.

        Parameters
        ----------
        variables : dict or list or Variables, optional
            Values of the circuit variables used in the time evolution.

        Returns
        -------
        float
            ``<bra|H|ket>``, or ``<bra|ket>`` for the identity operator.

        Raises
        ------
        TequilaException
            If a variable value is missing.
        """
        if variables is None:
            variables = {}
        if self.is_diagonal:
            parameters = self.ket_extract_variables_names
        else:
            parameters = (
                self.ket_extract_variables_names + self.bra_extract_variables_names
            )
        if isinstance(variables, list):
            assert len(variables) == len(self.extract_variables())
            variables = {
                parameters[i]: variables[i] for i in range(len(internal_variables))
            }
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
        internal_variables = deepcopy(variables)
        internal_variables = tq.format_variable_dictionary(internal_variables)

        # each gate is prod_k exp(-i*theta/2*G_k), fqe's time_evolve(t, G) applies exp(-i*t*G)
        # fqe evolves a sum of three-body terms wrongly, so each term T of G_k (they commute) is
        # applied as exp(-i*theta/4*(T + T^dagger)): twice for a pair T, T^dagger, once for T = T^dagger
        ket_t = deepcopy(self.ket_wfn)
        for angle, generators, commuting in self.ket_generator:
            for G in generators:
                if not commuting:
                    # terms that do not commute: exp(-i*theta/2*G) of the whole G, not term by term
                    # (fqe mishandles a constant: evolve G - c, then multiply by exp(-i*theta/2*c))
                    t = 0.5 * angle(internal_variables)
                    c = G.terms.get((), 0.0)
                    ket_t = ket_t.time_evolve(t, SparseHamiltonian(G - c))
                    ket_t.scale(exp(-1j * t * c))
                    continue
                for T in G.get_operators():
                    ket_t = ket_t.time_evolve(
                        0.25 * angle(internal_variables), T + hermitian_conjugated(T)
                    )

        if self.is_diagonal:
            bra_t = None
        else:
            bra_t = deepcopy(self.bra_wfn)
            for angle, generators, commuting in self.bra_generator:
                for G in generators:
                    if not commuting:
                        t = 0.5 * angle(internal_variables)
                        c = G.terms.get((), 0.0)
                        bra_t = bra_t.time_evolve(t, SparseHamiltonian(G - c))
                        bra_t.scale(exp(-1j * t * c))
                        continue
                    for T in G.get_operators():
                        bra_t = bra_t.time_evolve(
                            0.25 * angle(internal_variables),
                            T + hermitian_conjugated(T),
                        )

        self.ket_time_evolved = ket_t
        self.bra_time_evolved = bra_t
        if self.h_fqe is not None:
            try:
                result = fqe.expectationValue(wfn=ket_t, ops=self.h_fqe, brawfn=bra_t)
            except ArgumentError:
                # fqe crashes evaluating some DiagonalCoulomb operators (e.g. RDM elements n_p n_q), see
                # https://github.com/quantumlib/OpenFermion-FQE/issues/142; as a SparseHamiltonian it works
                if (
                    not isinstance(self.h_fqe, DiagonalCoulomb)
                    or self.fermion_operator is None
                ):
                    raise
                self.h_fqe = SparseHamiltonian(self.fermion_operator)
                result = fqe.expectationValue(wfn=ket_t, ops=self.h_fqe, brawfn=bra_t)
        else:
            result = self.overlap_factor * fqe.vdot(bra_t, ket_t)
        return result.real

    def print_ket(self):
        """Print the initial ket wavefunction."""
        self.ket_wfn.print_wfn()

    def print_bra(self):
        """Print the bra."""
        self.bra.print_wfn()

    def print_ket_time_evolved(self):
        """Print the ket after the last evaluation."""
        self.ket_time_evolved.print_wfn()

    def print_bra_time_evolved(self):
        """Print the bra after the last evaluation."""
        self.bra_time_evolved.print_wfn()

    def print_ket_generator(self):
        """Print the (angle, generators) of each gate of the ket."""
        print(self.ket_generator)

    def print_bra_generator(self):
        """Print the (angle, generators) of each gate of the bra."""
        if self.bra_instructions is not None:
            raise ValueError("No bra circuit provided")
        else:
            print(self.bra_generator)

    def extract_ket_variables(self):
        """Return the unique variables of the ket."""
        return self.ket_extract_variables_names

    def extract_bra_variables(self):
        """Return the unique variables of the bra."""
        return self.bra_extract_variables_names

    def extract_variables(self):
        """Return the variables of ket and bra."""
        ket_v = self.extract_ket_variables()

        if self.bra_instructions is not None:
            ket_v += self.extract_bra_variables()
        return ket_v

    @property
    def ket(self) -> FCircuit:
        """FCircuit : circuit preparing the ket state. Setting it builds the excitation generators."""
        return self.ket_original_obj

    @ket.setter
    def ket(self, ket: FCircuit):
        assert isinstance(ket, FCircuit)
        self.ket_instructions = ket.extract_indices()
        self.ket_angles = ket.variables  # all variables including function objects
        self.ket_extract_variables_names = (
            ket.extract_variables()
        )  # only unique variables
        self.ket_original_obj = ket
        self.ket_generator = [
            (gate.variables, gate.generators, getattr(gate, "commuting", True))
            for gate in ket.gates
        ]

    @property
    def bra(self) -> FCircuit:
        """FCircuit : circuit preparing the bra state. Setting it builds the excitation generators."""
        return self.bra_original_obj

    @bra.setter
    def bra(self, bra: FCircuit):
        if bra is None:
            return
        assert isinstance(bra, FCircuit)
        self.bra_instructions = bra.extract_indices()
        self.bra_angles = bra.variables  # all variables including function objects
        self.bra_extract_variables_names = (
            bra.extract_variables()
        )  # only unique variables
        self.bra_original_obj = bra
        self.bra_generator = [
            (gate.variables, gate.generators, getattr(gate, "commuting", True))
            for gate in bra.gates
        ]

    @property
    def constant_dict_ket(self):
        """dict : constants of the ket circuit."""
        return self._constant_dict_ket

    @constant_dict_ket.setter
    def constant_dict_ket(self, constant_dict_ket):
        self._constant_dict_ket = constant_dict_ket

    @property
    def U(self):
        """FCircuit : the ket circuit. Needed by tequila Objectives."""
        return self.ket_original_obj

    def count_measurements(self) -> int:
        """Return a cost measure of the braket: the dimension of the Hamiltonian, or 0 for the
        identity.
        """
        mes = 0
        if self.h_fqe is not None:
            mes = self.h_fqe.dim()
        return mes

    def __str__(self):
        res = ""
        if self.is_diagonal:
            res += f"FQE Expectation Value with indices: {self.ket_instructions} with variables {self.ket_angles}"
        else:
            res += f"FQE Braket with Bra= {self.bra_instructions} with variables {self.bra_angles}\n"
            res += f"           with Ket= {self.ket_instructions} with variables {self.ket_angles}"
        return res

    def __repr__(self):
        return self.__str__()

    @property
    def is_diagonal(self):
        """bool : True if no separate bra is set, i.e. the braket is an expectation value."""
        return self.bra is None


def set_init_state(
    wfn: fqe.Wavefunction,
    n_ele,
    n_orb,
    init_state: list[tuple[str, int] | QubitWaveFunction | ndarray] | QubitWaveFunction,
    bin_dict: dict,
) -> None:
    """Set the initial state of an FQE wavefunction in place and normalize it.

    Parameters
    ----------
    wfn : fqe.Wavefunction
        Wavefunction to modify.
    n_ele : int
        Number of electrons.
    n_orb : int
        Number of spatial orbitals.
    init_state : tuple of (str, float) or QubitWaveFunction or numpy.ndarray
        Initial state, as (bitstring, coefficient) pairs, a wavefunction or a
        coefficient array.
    bin_dict : dict
        Maps bitstrings to indices, see ``generate_of_binary_dict``.

    Raises
    ------
    TequilaException
        If the state has the wrong length or number of ones, or has an unknown type.
    """
    coeff = wfn.get_coeff((n_ele, 0))

    if isinstance(init_state, tuple):
        for state in init_state:
            if len(state[0]) != n_ele:
                raise TequilaException("initial state is to long")
            n_ones = 0
            for binary in state[0]:
                if binary == "1":
                    n_ones += 1
            if n_ones != n_ele // 2:
                raise TequilaException(
                    "initial state has to many ones for the reordrerd JW"
                )

        for state in init_state:
            i = bin_dict[state[0]]
            coeff[i][i] += state[1]
        wfn.set_wfn(strategy="from_data", raw_data={(n_ele, 0): coeff})
        wfn.normalize()

    elif isinstance(init_state, QubitWaveFunction):
        indices, values = init_state_from_wavefunction(
            wvf=init_state, n_orb=n_orb, bin_dict=bin_dict
        )
        for (alpha, beta), value in zip(indices, values):
            coeff[alpha][beta] = value

        wfn.set_wfn(strategy="from_data", raw_data={(n_ele, 0): coeff})
        wfn.normalize()

    elif isinstance(init_state, np.ndarray):
        wfn.set_wfn(strategy="from_data", raw_data={(n_ele, 0): init_state[0]})
        wfn.normalize()

    else:
        raise TequilaException(f"unkown intitial state type {type(init_state[0])}")


def init_state_from_wavefunction(wvf: QubitWaveFunction, n_orb: int, bin_dict: dict):
    """Return the FQE indices and amplitudes of the non-negligible components of ``wvf``.

    Parameters
    ----------
    wvf : QubitWaveFunction
        Wavefunction to convert, in up-then-down order.
    n_orb : int
        Number of spatial orbitals.
    bin_dict : dict
        Map from bitstrings to FQE indices.

    Returns
    -------
    indices : list of tuple of int
        The (alpha string, beta string) indices of each component.
    values : list of complex
        The amplitudes, with their sign.
    """
    indices = []
    values = []
    for idx, i in wvf.items():
        if abs(i) > 1e-6:
            # up-then-down with qubit q as bit q: alpha in the low n_orb bits, beta in the high ones,
            # written like the keys of bin_dict with orbital 0 as the rightmost bit
            k = idx.to_integer(numbering=BitNumbering.LSB)
            alpha = format(k & ((1 << n_orb) - 1), f"0{n_orb}b")
            beta = format(k >> n_orb, f"0{n_orb}b")
            indices.append((bin_dict[alpha], bin_dict[beta]))
            values.append(i)

    return indices, values
