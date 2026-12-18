"""Fermion-to-qubit encodings (Jordan-Wigner, Bravyi-Kitaev, tapered variants, ...).

Most are interfaces to OpenFermion. ``known_encodings`` maps names to classes.
"""

import abc
import warnings

import numpy
import openfermion
from openfermion.transforms.opconversions import bksf
from tequila import BitString, TequilaException, TequilaWarning
from tequila.circuit.circuit import QCircuit
from tequila.circuit.gates import CNOT, H, Phase, X, Y, Z
from tequila.hamiltonian.qubit_hamiltonian import QubitHamiltonian

from .chemistry_tools import prepare_product_state


def known_encodings():
    # convenience for testing and I/O
    """Return the available encodings as dict from normalized name to class or factory.

    Names are upper case without "_" and "-", e.g. "JORDANWIGNER" or "REORDEREDJORDANWIGNER"
    (the "Reordered" aliases use ``up_then_down=True``).

    Examples
    --------
    >>> sorted(sun.chemistry.encodings.known_encodings())
    """
    encodings = {
        "JordanWigner": JordanWigner,
        "BravyiKitaev": BravyiKitaev,
        "BravyiKitaevFast": BravyiKitaevFast,
        "BravyiKitaevTree": BravyiKitaevTree,
        "TaperedBravyiKitaev": TaperedBravyiKitaev,
        "TaperedBinary": TaperedBinary,
    }
    # aliases
    encodings = {
        **encodings,
        "ReorderedJordanWigner": lambda **kwargs: JordanWigner(
            up_then_down=True, **kwargs
        ),
        "ReorderedBravyiKitaev": lambda **kwargs: BravyiKitaev(
            up_then_down=True, **kwargs
        ),
        "ReorderedBravyiKitaevTree": lambda **kwargs: BravyiKitaevTree(
            up_then_down=True, **kwargs
        ),
        "ReorderedTaperedBinary": lambda **kwargs: TaperedBinary(
            up_then_down=True, **kwargs
        ),
    }
    return {
        k.replace("_", "").replace("-", "").upper(): v for k, v in encodings.items()
    }


class EncodingBase(metaclass=abc.ABCMeta):
    # true if the encoding is fully integrated
    # false: can only do special things (like building the Hamiltionian)
    # but is not consistent with UCC gate generation
    """Base class of fermion-to-qubit encodings.

    Calling an instance with an openfermion FermionOperator returns the QubitHamiltonian.
    Spin orbitals are ordered (0_up, 0_down, 1_up, 1_down, ...), or with ``up_then_down``
    all up orbitals come first in the qubit register.

    Parameters
    ----------
    n_electrons : int
        Number of (active) electrons.
    n_orbitals : int
        Number of (active) spatial orbitals.
    up_then_down : bool, optional
        Order the qubits as all up then all down spin orbitals. Default is False.
    n_alpha : int, optional
        Number of spin-up electrons, for the tapered encodings. Default is ``(n_electrons + 1) // 2``.
    """

    _ucc_support = False

    @property
    def supports_ucc(self):
        """bool : True if the encoding is consistent with general UCC gates, False if it only supports special things like building the Hamiltonian."""
        return self._ucc_support

    @property
    def name(self):
        """str : name of the encoding, prefixed with "Reordered" if ``up_then_down``."""
        prefix = ""
        if self.up_then_down:
            prefix = "Reordered"
        if hasattr(self, "_name"):
            return prefix + self._name
        else:
            return prefix + type(self).__name__

    def __init__(self, n_electrons, n_orbitals, up_then_down=False, *args, **kwargs):
        """See the class docstring."""
        self.n_alpha = kwargs.get("n_alpha") or (n_electrons + 1) // 2
        self.n_electrons = n_electrons
        self.n_orbitals = n_orbitals
        self.up_then_down = up_then_down

    def __call__(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> QubitHamiltonian:
        """Return the qubit operator of a fermionic operator in this encoding.

        Parameters
        ----------
        fermion_operator : openfermion.FermionOperator

        Returns
        -------
        QubitHamiltonian
        """
        if self.up_then_down:
            op = openfermion.reorder(
                operator=fermion_operator,
                order_function=openfermion.up_then_down,
                num_modes=2 * self.n_orbitals,
            )
        else:
            op = fermion_operator

        fop = self.do_transform(*args, fermion_operator=op, **kwargs)
        fop.compress()
        return self.post_processing(QubitHamiltonian.from_openfermion(fop))

    def post_processing(self, op, *args, **kwargs):
        """Return the qubit operator after the transformation (identity by default, override if needed)."""
        return op

    def up(self, i):
        """Return the qubit index of the up spin orbital of spatial orbital ``i``.

        Examples
        --------
        >>> q = mol.transformation.up(0)  # qubit of the up spin orbital of orbital 0
        """
        if self.up_then_down:
            return i
        else:
            return 2 * i

    def down(self, i):
        """Return the qubit index of the down spin orbital of spatial orbital ``i``.

        Examples
        --------
        >>> q = mol.transformation.down(0)  # qubit of the down spin orbital of orbital 0
        """
        if self.up_then_down:
            return i + self.n_orbitals
        else:
            return 2 * i + 1

    def do_transform(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> openfermion.QubitOperator:
        """Return the openfermion QubitOperator of a FermionOperator, implemented by the encodings."""
        raise NotImplementedError(
            f"{type(self).__name__}::do_transform: called base class"
        )

    @property
    def n_qubits(self) -> int:
        """Number of qubits of the encoding."""
        return 2 * self.n_orbitals

    def prepare_state(self, state: list) -> QCircuit:
        """Return the circuit preparing a basis state from ``|0...0>``.

        Parameters
        ----------
        state : list of int
            Occupation numbers of the spin orbitals ``[0_up, 0_down, 1_up, 1_down, ...]``.

        Returns
        -------
        tq.QCircuit
            X gates on the qubits set in ``map_state(state)``.
        """
        return prepare_product_state(BitString.from_array(self.map_state(state=state)))

    def map_state(self, state: list, *args, **kwargs) -> list:
        """Return the qubit basis state corresponding to a spin orbital occupation vector.

        Parameters
        ----------
        state : list of int
            Occupation numbers of the spin orbitals ``[0_up, 0_down, 1_up, 1_down, ...]``.

        Returns
        -------
        list of int
            Basis state in this encoding.
        """
        # one creation operator at a time keeps a single basis state, their product has 2**n_electrons terms
        n_qubits = 2 * self.n_orbitals

        spin_orbitals = sorted([i for i, x in enumerate(state) if int(x) == 1])

        from tequila.wavefunction.qubit_wavefunction import QubitWaveFunction

        wfn = QubitWaveFunction.from_basis_state(n_qubits, 0)
        for i in reversed(spin_orbitals):
            op = self(openfermion.FermionOperator(f"{i}^"))
            wfn = wfn.apply_qubitoperator(operator=op)
        assert wfn.length() == 1
        key = next(iter(wfn.keys())).array
        return key

    @abc.abstractmethod
    def me_to_jw(self) -> QCircuit:
        """Return the circuit from this encoding to Jordan-Wigner (needed for the default conversions)."""

    # independent conversion methods, these are used for default conversions
    # arXiv:1808.10402 IV. B. 2, Eq. 57
    # original: https://doi.org/10.1063/1.4768229
    def _jw_to_bk(self) -> QCircuit:
        """Return the circuit from Jordan-Wigner to Bravyi-Kitaev."""
        U = QCircuit()  # Constructs empty circuit

        flipper = False
        for i in range(self.n_orbitals * 2):
            # even qubits only hold their own value
            if i % 2 == 0:
                continue

            # sum always includes the last qubit
            U += CNOT(control=i - 1, target=i)

            # every second odd qubit ties together with the last odd qubit
            if flipper:
                U += CNOT(control=i - 2, target=i)

            flipper = not flipper

            # we have now created the 4x4 blocks on the diagonal of this operators matrix

            # every power of 2 connects to the last power of 2
            # this corresponds to the last row in the recursive definitions being all 1s
            x = numpy.log2(i + 1)
            if x.is_integer() and x >= 3:
                x = int(x)
                U += CNOT(control=2 ** (x - 1) - 1, target=i)

        return U

    def _hcb_to_jw(self):
        """Return the circuit from hard-core boson to Jordan-Wigner (CNOTs from up to down qubits)."""
        U = QCircuit()
        for i in range(self.n_orbitals):
            U += X(target=self.down(i), control=self.up(i))
        return U

    # Convenience Methods
    def jw_to_me(self) -> QCircuit:
        """Return the circuit from Jordan-Wigner to this encoding."""
        return self.me_to_jw().dagger()

    def me_to_bk(self) -> QCircuit:
        """Return the circuit from this encoding to Bravyi-Kitaev."""
        return self.me_to_jw() + self._jw_to_bk()

    def bk_to_me(self) -> QCircuit:
        """Return the circuit from Bravyi-Kitaev to this encoding."""
        return self.me_to_bk().dagger()

    def hcb_to_me(self) -> QCircuit:
        """Return the circuit from the hard-core boson encoding to this encoding.

        Examples
        --------
        >>> U = mol.transformation.hcb_to_me()
        """
        return self._hcb_to_jw() + self.jw_to_me()

    def __str__(self):
        return type(self).__name__


class JordanWigner(EncodingBase):
    """Jordan-Wigner encoding (``openfermion.jordan_wigner``)."""

    _ucc_support = True

    def do_transform(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> openfermion.QubitOperator:
        return openfermion.jordan_wigner(fermion_operator, *args, **kwargs)

    def map_state(self, state: list, *args, **kwargs):
        state = state + [0] * (2 * self.n_orbitals - len(state))
        if self.up_then_down:
            return [state[2 * i] for i in range(self.n_orbitals)] + [
                state[2 * i + 1] for i in range(self.n_orbitals)
            ]
        else:
            return state

    def hcb_to_me(self, *args, **kwargs):
        U = QCircuit()
        for i in range(self.n_orbitals):
            U += X(target=self.down(i), control=self.up(i))
        return U

    def me_to_jw(self) -> QCircuit:
        return QCircuit()

    def jw_to_me(self) -> QCircuit:
        return QCircuit()


class BravyiKitaev(EncodingBase):
    """Bravyi-Kitaev encoding (``openfermion.bravyi_kitaev``)."""

    _ucc_support = True

    def do_transform(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> openfermion.QubitOperator:
        return openfermion.bravyi_kitaev(fermion_operator, n_qubits=self.n_orbitals * 2)

    def me_to_jw(self) -> QCircuit:
        return self._jw_to_bk().dagger()

    def jw_to_me(self) -> QCircuit:
        return self._jw_to_bk()

    def bk_to_me(self) -> QCircuit:
        return QCircuit()

    def me_to_bk(self) -> QCircuit:
        return QCircuit()


class BravyiKitaevTree(EncodingBase):
    """Bravyi-Kitaev tree encoding (``openfermion.bravyi_kitaev_tree``)."""

    _ucc_support = True

    def do_transform(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> openfermion.QubitOperator:
        return openfermion.bravyi_kitaev_tree(
            fermion_operator, n_qubits=self.n_orbitals * 2
        )

    def me_to_jw(self) -> QCircuit:
        r"""Return the circuit from this encoding to Jordan-Wigner.

        The encoding maps the Jordan-Wigner bits linearly, :math:`x \mapsto A x \pmod 2`, so
        :math:`A` is undone with CNOTs (Gaussian elimination over GF(2)). This also gives
        ``hcb_to_me``. ``TaperedBravyiKitaev.me_to_jw`` uses it too, with the rows of its two
        tapered qubits appended.
        """
        n = 2 * self.n_orbitals
        jw = JordanWigner(
            n_electrons=self.n_electrons,
            n_orbitals=self.n_orbitals,
            up_then_down=self.up_then_down,
        )
        A = numpy.zeros((n, n), dtype=int)
        for k in range(n):
            state = [0] * n
            state[k] = 1
            bits = list(self.map_state(state))
            # TaperedBravyiKitaev drops the qubits of the up and of the total parity: they go last
            A[:, list(jw.map_state(state)).index(1)] = (
                bits + [1 - k % 2, 1][: n - len(bits)]
            )
        U = QCircuit()
        for c in range(n):
            if not A[c, c]:
                r = next(r for r in range(c + 1, n) if A[r, c])
                A[c] ^= A[r]
                U += CNOT(control=r, target=c)
            for r in range(n):
                if r != c and A[r, c]:
                    A[r] ^= A[c]
                    U += CNOT(control=c, target=r)
        return U


class BravyiKitaevFast(EncodingBase):
    """Bravyi-Kitaev superfast encoding.

    One qubit per edge of the complete interaction graph of the spin orbitals, so every
    parity-preserving operator acts on the same qubits. Operators are mapped through Majorana
    operators on openfermion's edge operators, since ``openfermion.bravyi_kitaev_fast`` takes the
    graph of each operator and only maps real Hamiltonians.

    References
    ----------
    S. B. Bravyi and A. Y. Kitaev, Ann. Phys. 298, 210 (2002).
    K. Setia and J. D. Whitfield, J. Chem. Phys. 148, 164104 (2018).
    """

    _ucc_support = True

    def __init__(self, n_electrons, n_orbitals, *args, **kwargs):
        if kwargs.pop("up_then_down", False):
            warnings.warn(
                f"{type(self).__name__} has no up_then_down option: its qubits are the edges between spin orbitals, it is ignored",
                TequilaWarning,
            )
        super().__init__(
            *args,
            n_orbitals=n_orbitals,
            n_electrons=n_electrons,
            up_then_down=False,
            **kwargs,
        )
        # the edges (p, q), p < q, as columns: the column index is the qubit of the edge
        self.edge_matrix_indices = numpy.array(numpy.triu_indices(2 * n_orbitals, k=1))

    @property
    def n_qubits(self) -> int:
        return self.edge_matrix_indices.shape[1]

    def do_transform(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> openfermion.QubitOperator:
        # in Majorana operators: gamma_2a gamma_2b = i A_ab
        # and gamma_2v+1 = gamma_2v i B_v, whose B_v commutes with the gamma_2w that follow
        qubit_operator = openfermion.QubitOperator()
        majorana = openfermion.get_majorana_operator(fermion_operator)
        for term, coeff in majorana.terms.items():
            if len(term) % 2:
                raise TequilaException(
                    f"{type(self).__name__} maps parity-preserving operators only, got {fermion_operator}"
                )
            odd = [m // 2 for m in term if m % 2]
            singles = []  # gamma_2v gamma_2v = 1
            for v in [m // 2 for m in term]:
                if singles and singles[-1] == v:
                    singles.pop()
                else:
                    singles.append(v)
            op = openfermion.QubitOperator((), coeff * 1j ** len(odd))
            for a, b in zip(singles[::2], singles[1::2]):
                op = op * (1j * bksf.edge_operator_aij(self.edge_matrix_indices, a, b))
            for v in odd:
                op = op * bksf.edge_operator_b(self.edge_matrix_indices, v)
            qubit_operator += op
        return qubit_operator

    def prepare_state(self, state: list) -> QCircuit:
        """Return the circuit preparing a basis state from ``|0...0>``.

        In this encoding a fermionic basis state is no qubit basis state: the circuit prepares the
        vacuum, the +1 eigenstate of the loop stabilizers, and creates the electrons in pairs.

        Parameters
        ----------
        state : list of int
            Occupation numbers of the spin orbitals ``[0_up, 0_down, 1_up, 1_down, ...]``.

        Returns
        -------
        tq.QCircuit

        Raises
        ------
        TequilaException
            If the number of electrons is odd.
        """
        occupied = [i for i, x in enumerate(state) if int(x) == 1]
        if len(occupied) % 2:
            raise TequilaException(
                f"{type(self).__name__} encodes states with an even number of electrons only"
            )
        # vacuum: the +1 eigenstate of the loop stabilizers of openfermion's vacuum_operator,
        # the triangles (0, i, j): edge (i, j) is in no other triangle, its qubit is the pivot
        gates = {"X": X, "Y": Y, "Z": Z}
        U = QCircuit()
        for pivot, (i, j) in enumerate(self.edge_matrix_indices.T):
            if i == 0:
                continue
            L = openfermion.QubitOperator(())
            for a, b in [(0, i), (i, j), (j, 0)]:
                L = 1j * L * bksf.edge_operator_aij(self.edge_matrix_indices, a, b)
            # (1 + L)/sqrt(2) with the pivot in |0>: H and a phase on the pivot, then the rest of L controlled by it
            ((term, coeff),) = L.terms.items()
            term = dict(term)
            phase = coeff * (1j if term.pop(pivot) == "Y" else 1)
            U += H(target=pivot) + Phase(target=pivot, angle=numpy.angle(phase))
            for q, p in term.items():
                U += gates[p](target=q, control=pivot)
        # c_2a c_2b = a_a^+ a_b^+ on unoccupied a, b
        for a, b in zip(occupied[::2], occupied[1::2]):
            A = bksf.edge_operator_aij(self.edge_matrix_indices, a, b)
            ((term, _),) = A.terms.items()  # the coefficient is a global phase
            for q, p in term:
                U += gates[p](target=q)
        return U

    def me_to_jw(self) -> QCircuit:
        """Raise: there is no circuit from this encoding to Jordan-Wigner.

        The encoding has one qubit per edge, not per spin orbital, and a fermionic basis state is
        an entangled code state, not a qubit basis state (see ``prepare_state``). So there is no
        basis change to Jordan-Wigner, and no ``jw_to_me``, ``me_to_bk`` or ``hcb_to_me`` either.

        Raises
        ------
        TequilaException
            Always.
        """
        raise TequilaException(
            f"{type(self).__name__}::me_to_jw: no circuit, the encoding has one qubit per edge and its basis states are entangled code states"
        )


class TaperedBravyiKitaev(EncodingBase):
    """Tapered Bravyi-Kitaev encoding (``openfermion.symmetry_conserving_bravyi_kitaev``).

    Reduces the Hamiltonian by 2 qubits, ``up_then_down`` cannot be changed. Does not
    work for UCC generators yet. See the OpenFermion documentation for details.

    Parameters
    ----------
    n_electrons, n_orbitals : int
        Number of electrons and spatial orbitals.
    active_fermions : int, optional
        Default is ``n_electrons``.
    active_orbitals : int, optional
        Number of active spin orbitals. Default is ``2 * n_orbitals``.

    References
    ----------
    S. Bravyi, J. M. Gambetta, A. Mezzacapo and K. Temme, arXiv:1701.08213 (2017) (tapering).
    V. Havlíček, M. Troyer and J. D. Whitfield, Phys. Rev. A 95, 032332 (2017), arXiv:1701.07072
    (Bravyi-Kitaev tree encoding).
    """

    _ucc_support = False

    def __init__(
        self,
        n_electrons,
        n_orbitals,
        active_fermions=None,
        active_orbitals=None,
        *args,
        **kwargs,
    ):
        """See the class docstring."""
        if active_fermions is None:
            self.active_fermions = n_electrons
        else:
            self.active_fermions = active_fermions

        if active_orbitals is None:
            self.active_orbitals = (
                n_orbitals * 2
            )  # in openfermion those are spin-orbitals
        else:
            self.active_orbitals = active_orbitals

        if kwargs.pop("up_then_down", False):
            warnings.warn(
                f"{type(self).__name__} has no up_then_down option: openfermion's symmetry_conserving_bravyi_kitaev orders the spin orbitals itself, it is ignored",
                TequilaWarning,
            )
        super().__init__(
            *args,
            n_orbitals=n_orbitals,
            n_electrons=n_electrons,
            up_then_down=False,
            **kwargs,
        )

    def do_transform(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> openfermion.QubitOperator:
        if openfermion.count_qubits(fermion_operator) != self.n_orbitals * 2:
            raise NotImplementedError(
                "TaperedBravyiKitaev not ready for UCC generators yet"
            )
        if self.n_alpha % 2 != (self.active_fermions + 1) // 2 % 2:
            # openfermion fixes the spin-up parity to that of ceil(active_fermions / 2)
            raise TequilaException(
                f"TaperedBravyiKitaev needs (n_electrons + 1) // 2 spin-up electrons up to parity, not {self.n_alpha}"
            )
        return openfermion.symmetry_conserving_bravyi_kitaev(
            fermion_operator,
            active_orbitals=self.active_orbitals,
            active_fermions=self.active_fermions,
        )

    def map_state(self, state: list, *args, **kwargs):
        non_tapered_trafo = BravyiKitaevTree(
            up_then_down=True, n_electrons=self.n_electrons, n_orbitals=self.n_orbitals
        )
        key = non_tapered_trafo.map_state(*args, state=state, **kwargs)
        n_qubits = self.n_orbitals * 2
        active_qubits = [
            i for i in range(n_qubits) if i not in [n_qubits - 1, n_qubits // 2 - 1]
        ]
        key = [key[i] for i in active_qubits]
        return key

    def me_to_jw(self) -> QCircuit:
        r"""Return the circuit from this encoding to Jordan-Wigner.

        The circuit acts on ``2 * n_orbitals`` qubits: the encoding on the first
        ``2 * n_orbitals - 2``, the two tapered qubits after them in :math:`|0\rangle`. X gates set
        them to the up and the total electron parity of ``active_fermions`` (as openfermion tapers
        them), the CNOTs of ``BravyiKitaevTree.me_to_jw`` map to Jordan-Wigner, and CZ gates undo the
        fermionic sign of openfermion's reordering to up then down spin orbitals.

        Returns
        -------
        QCircuit

        Notes
        -----
        Only for ``active_orbitals = 2 * n_orbitals``, like ``map_state``.
        """
        n = 2 * self.n_orbitals
        U = QCircuit()
        if (self.active_fermions + 1) // 2 % 2:
            U += X(target=n - 2)
        if self.active_fermions % 2:
            U += X(target=n - 1)
        U += BravyiKitaevTree.me_to_jw(self)
        # the reordering passes down(i) over up(j) for i < j
        for i in range(self.n_orbitals):
            for j in range(i + 1, self.n_orbitals):
                U += Z(target=self.up(j), control=self.down(i))
        return U


class TaperedBinary(EncodingBase):
    """Tapered binary encoding (``openfermion.binary_code_transform`` with a checksum code).

    Reduces the Hamiltonian by 2 qubits. See the OpenFermion documentation for details.

    Parameters
    ----------
    n_electrons, n_orbitals : int
        Number of electrons and spatial orbitals.
    active_fermions : int, optional
        Default is ``n_electrons``.
    active_orbitals : int, optional
        Number of active spin orbitals. Default is ``2 * n_orbitals``.
    up_then_down : bool, optional
        Order the qubits as all up then all down spin orbitals. Default is False.

    References
    ----------
    M. Steudtner and S. Wehner, New J. Phys. 20, 063010 (2018), arXiv:1712.07067.
    """

    _ucc_support = True

    def __init__(
        self,
        n_electrons,
        n_orbitals,
        active_fermions=None,
        active_orbitals=None,
        up_then_down=False,
        *args,
        **kwargs,
    ):
        """See the class docstring."""
        if active_fermions is None:
            self.active_fermions = n_electrons  # it maybe changed at some point to support different number of alpha and beta electr
        else:
            self.active_fermions = active_fermions
        if active_orbitals is None:
            self.active_orbitals = (
                n_orbitals * 2
            )  # in openfermion those are spin-orbitals
        else:
            self.active_orbitals = active_orbitals
        super().__init__(
            *args,
            n_orbitals=n_orbitals,
            n_electrons=n_electrons,
            up_then_down=up_then_down,
            **kwargs,
        )
        n_beta = self.n_electrons - self.n_alpha
        if self.n_alpha % 2 != n_beta % 2:
            # the checksum code fixes the same parity for spin up and spin down
            raise TequilaException(
                f"TaperedBinary needs spin-up and spin-down electron numbers of the same parity, not {self.n_alpha} and {n_beta}"
            )
        self.spin_parity = bool(self.n_alpha % 2)  # parity of each spin

        self.modes = self.active_orbitals  # asumed n alpha = n beta

    def __call__(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> QubitHamiltonian:
        """Return the qubit operator of a fermionic operator (no reordering is done here, see ``post_processing``)."""
        fop = self.do_transform(*args, fermion_operator=fermion_operator, **kwargs)
        fop.compress()
        return self.post_processing(QubitHamiltonian.from_openfermion(fop))

    def do_transform(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> openfermion.QubitOperator:
        mul = openfermion.interleaved_code(self.modes) * (
            2 * openfermion.transforms.checksum_code(self.modes // 2, self.spin_parity)
        )
        return openfermion.transforms.binary_code_transform(fermion_operator, mul)

    def post_processing(self, op: QubitHamiltonian, *args, **kwargs):
        """Return the qubit operator with the qubits mapped to the (up, down, ...) order unless ``up_then_down``."""
        if not self.up_then_down:
            da = {i: 2 * i for i in range(self.n_orbitals - 1)}
            db = {
                i + self.n_orbitals - 1: 2 * i + 1 for i in range(self.n_orbitals - 1)
            }
            da.update(db)
            op = op.map_qubits(da)
        return op

    def map_state(self, state: list, *args, **kwargs):
        if len(state) < (2 * self.n_orbitals - 2):
            state = state + [0] * (2 * self.n_orbitals - len(state) - 2)
        if self.up_then_down:
            return [state[2 * i] for i in range(self.n_orbitals - 1)] + [
                state[2 * i + 1] for i in range(self.n_orbitals - 1)
            ]
        else:
            return state

    def me_to_jw(self) -> QCircuit:
        """Return the circuit to Jordan-Wigner.

        With ``up_then_down`` the circuit expects qubit ``n_orbitals`` to be free, otherwise
        map it properly.
        """
        U = QCircuit()
        if self.spin_parity:  # since we know the spin parity
            U += X(2 * self.n_orbitals - 2) + X(2 * self.n_orbitals - 1)
        for i in range(
            self.n_orbitals - 1
        ):  # we can taper only one electron per \sigma, we need only to find the difference
            U += CNOT(2 * i, 2 * self.n_orbitals - 2)
            U += CNOT(2 * i + 1, 2 * self.n_orbitals - 1)
        if self.up_then_down:
            da = {2 * i: i for i in range(self.n_orbitals)}
            db = {2 * i + 1: self.n_orbitals + i - 1 for i in range(self.n_orbitals)}
            db.update(da)
            U = U.map_qubits(db)
        return U

    def hcb_to_me(self) -> QCircuit:
        """Return the circuit from the hard-core boson encoding to this encoding.

        The hard-core boson term of the tapered orbital is not projected out, but it does not
        affect expectation values since it is not in the Hamiltonian.
        """
        U = QCircuit()
        for i in range(self.n_orbitals - 1):
            U += CNOT(
                control=i + i * (not self.up_then_down),
                target=i
                + self.up_then_down * (self.n_orbitals - 1)
                + (not self.up_then_down) * (i + 1),
            )
        U.n_qubits = 2 * self.n_orbitals - 2
        return U
