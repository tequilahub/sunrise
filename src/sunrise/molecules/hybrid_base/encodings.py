"""Fermion-to-qubit encodings for hybrid molecules, where each orbital is either fermionic or a hard-core boson.

References
----------
F. J. del Arco Santos et al., Quantum Sci. Technol. (2025), doi:10.1088/2058-9565/adbdee.
"""

from __future__ import annotations

import warnings
from copy import deepcopy
from itertools import combinations

import numpy
import openfermion
from tequila import QubitHamiltonian, TequilaException, TequilaWarning
from tequila.circuit.circuit import QCircuit
from tequila.circuit.gates import X
from tequila.hamiltonian.paulis import Sm, Sp, Z

from sunrise.molecules.qubit_base import encodings as qubit_encodings
from sunrise.molecules.qubit_base.encodings import EncodingBase as EB


def known_encodings():
    # convenience for testing and I/O
    """Return the available encodings as dict.

    Returns
    -------
    dict
        Maps the normalized name (upper case, without "_" and "-", e.g. "JORDANWIGNER",
        "TAPEREDBINARY", "REORDEREDBRAVYIKITAEV") to the encoding class or constructor.
    """
    encodings = {
        "JordanWigner": JordanWigner,
        "BravyiKitaev": BravyiKitaev,
        "BravyiKitaevTree": BravyiKitaevTree,
        "BravyiKitaevFast": BravyiKitaevFast,
        "TaperedBinary": TaperedBinary,
        "TaperedBravyiKitaev": TaperedBravyiKitaev,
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
        "ReorderedTaperedBravyiKitaev": lambda **kwargs: TaperedBravyiKitaev(
            up_then_down=True, **kwargs
        ),
    }
    return {
        k.replace("_", "").replace("-", "").upper(): v for k, v in encodings.items()
    }


class JordanWigner(EB):
    """Jordan-Wigner encoding with per-orbital choice of fermionic ("F") or hard-core boson ("B") treatment.

    Fermionic orbitals use two qubits (alpha and beta spin orbital). Bosonic orbitals describe a
    spin-paired electron pair and use one qubit, or two qubits if ``two_qubit`` is True.
    It is also the base of the other hybrid encodings (Bravyi-Kitaev, tapered), which change only
    the encoding of the fermionic qubits.

    Parameters
    ----------
    n_electrons : int
        Number of electrons.
    n_orbitals : int
        Number of spatial orbitals.
    select : dict
        Encoding "F" or "B" for each spatial orbital, see ``update_select``.
    up_then_down : bool, optional
        If True all alpha qubits come first, then all beta qubits (reordered Jordan-Wigner).
    **kwargs
        ``condense`` (bool, default True) drops the unused beta qubit of bosonic orbitals;
        ``two_qubit`` (bool, default False) uses two qubits for bosonic orbitals (implies
        ``condense=False``).
    """

    _ucc_support = True

    def __init__(
        self, n_electrons, n_orbitals, select: dict, up_then_down=False, *args, **kwargs
    ):
        if "condense" in kwargs:
            self.condense = kwargs["condense"]
            kwargs.pop("condense")
        else:
            self.condense = True
        if "two_qubit" in kwargs:
            self.two_qubit = kwargs["two_qubit"]
            kwargs.pop("two_qubit")
        else:
            self.two_qubit = False
        if self.two_qubit:
            self.condense = False
        super().__init__(
            n_electrons, n_orbitals, up_then_down, n_alpha=kwargs.get("n_alpha")
        )
        self.update_select(select)

    def __call__(
        self, fermion_operator: openfermion.FermionOperator, *args, **kwargs
    ) -> QubitHamiltonian:
        """Transform a fermionic operator to a qubit operator.

        Parameters
        ----------
        fermion_operator : openfermion.FermionOperator or list
            Operator, or list of ``(((spin_orbital, 1 or 0), ...), coefficient)`` terms
            where 1 is creation and 0 annihilation.

        Returns
        -------
        QubitHamiltonian
            The operator in this encoding.
        """
        fop = self.do_transform(*args, fermion_operator=fermion_operator, **kwargs)
        return self.post_processing(fop)

    def post_processing(self, op, *args, **kwargs):
        """Return the transformed operator unchanged (hook for subclasses)."""
        return op

    def do_transform(
        self,
        fermion_operator: openfermion.FermionOperator | list | tuple,
        *args,
        **kwargs,
    ) -> QubitHamiltonian:
        """Transform a fermionic operator to a qubit operator, like the openfermion transforms but taking
        the F/B selection into account.

        For the Bravyi-Kitaev subclasses the fermionic factors are encoded with the corresponding
        qubit encoding, mapped onto the fermionic qubits.

        Parameters
        ----------
        fermion_operator : openfermion.FermionOperator or list
            Operator, or list of ``(((spin_orbital, 1 or 0), ...), coefficient)`` terms. For bosonic
            orbitals on one qubit the particle-conserving terms of a FermionOperator are restricted to
            the states where they are empty or doubly occupied (terms breaking a pair vanish). In
            all other terms and in lists, the alpha operators act on the pair and the beta ones are
            ignored.

        Returns
        -------
        QubitHamiltonian
            Sum of the products of the encoded ladder operators times their coefficients.
        """

        def cre(i: int) -> QubitHamiltonian:
            """Return the creation operator of spin orbital ``i`` (``2*orbital + spin``)."""
            d = self.pos
            a = Sm(d[i])
            if self.two_qubit or (self.select[i // 2] == "F"):
                for n in self.FER_SO[: self.FER_SO.index(d[i])]:
                    a *= Z(n)
            return a

        def anni(i: int) -> QubitHamiltonian:
            """Return the annihilation operator of spin orbital ``i`` (``2*orbital + spin``)."""
            d = self.pos
            a = Sp(d[i])
            if self.two_qubit or (self.select[i // 2] == "F"):
                for n in self.FER_SO[: self.FER_SO.index(d[i])]:
                    a *= Z(n)
            return a

        qop = QubitHamiltonian()
        if type(fermion_operator) is openfermion.FermionOperator:
            lista = list(fermion_operator.terms.items())
        else:
            lista = [*fermion_operator]
        for pair in lista:
            index = pair[0]
            temp = pair[1]
            bos = {i // 2 for i, _ in index if self.select[i // 2] == "B"}
            if (
                bos
                and not self.two_qubit
                and type(fermion_operator) is openfermion.FermionOperator
                and sum(2 * dag - 1 for _, dag in index) == 0  # not for map_state
            ):
                # bring the operators of each orbital together, alpha before beta
                temp *= (-1) ** sum(a[0] > b[0] for a, b in combinations(index, 2))
                index = sorted(index, key=lambda x: x[0])
                for i in bos:
                    alpha, beta = (
                        sum(2 * dag - 1 for k, dag in index if k == so)
                        for so in (2 * i, 2 * i + 1)
                    )
                    if alpha != beta:  # breaks the pair
                        temp = 0
                    elif alpha == 0:  # n_beta = n_alpha = occupation of the pair
                        index = [(2 * i if k // 2 == i else k, dag) for k, dag in index]
                    elif alpha < 0:  # the pair is destroyed by a_beta a_alpha
                        temp *= -1
                if temp == 0:
                    continue
            fer = []
            for term in index:
                if (not self.two_qubit) and (
                    self.select[term[0] // 2] == "B" and (term[0] % 2)
                ):
                    pass
                elif type(self) in (
                    BravyiKitaev,
                    BravyiKitaevTree,
                    BravyiKitaevFast,
                ) and (self.two_qubit or self.select[term[0] // 2] == "F"):
                    # encoded below with the qubit_base encoding of the same name, the modes are the positions in FER_SO
                    fer.append((self.FER_SO.index(self.pos[term[0]]), term[1]))
                else:
                    if term[1]:
                        temp *= cre(term[0])
                    else:
                        temp *= anni(term[0])
            if len(fer):
                # the bosonic operators have no strings, they commute with the fermionic ones
                temp *= getattr(qubit_encodings, type(self).__name__)(
                    n_electrons=self.n_electrons, n_orbitals=len(self.FER_SO) // 2
                )(openfermion.FermionOperator(tuple(fer))).map_qubits(
                    dict(enumerate(self.fer_qubits))
                )
            qop += temp
        return qop

    def hcb_to_me(self, *args, **kwargs):
        """Return the circuit that maps the hard-core boson (HCB) representation to this encoding.

        Unless ``bos``, the circuit ends with ``jw_to_me`` (needed for the Bravyi-Kitaev encodings).

        By default a CNOT copies the alpha qubit to the beta qubit of every fermionic orbital
        (of all orbitals if ``two_qubit``).

        Parameters
        ----------
        all : bool, optional
            Do it for all orbitals, including bosonic ones. Needs ``condense=False``.
        bos : bool, optional
            Do it only for the bosonic orbitals. Needs ``condense=False``. Not together with ``all``.

        Returns
        -------
        QCircuit
            The CNOT circuit.

        Raises
        ------
        ValueError
            For the incompatible combinations above.
        """
        if "all" in kwargs:
            alle = kwargs["all"]
            kwargs.pop("all")
        else:
            alle = False
        if "bos" in kwargs:
            bos = kwargs["bos"]
            kwargs.pop("bos")
        else:
            bos = False

        if bos and self.condense:
            raise ValueError("hcb_to_me called with bos with condensed encoding")
        if bos and alle:
            raise ValueError("hcb_to_me called with all and bos both True")
        if alle and self.condense:
            raise ValueError("hcb_to me asked for all orbitals in condensed encoding")
        U = QCircuit()
        pos = deepcopy(self.pos)
        if not self.two_qubit and bos:
            for i in range(self.n_orbitals):
                if self.select[i] == "B":
                    pos[2 * i + 1] = (
                        i
                        + self.n_orbitals * self.up_then_down
                        + (not self.up_then_down) * (i + 1)
                    )
        for i in range(self.n_orbitals):
            if bos and self.select[i] == "B":
                U += X(target=pos[2 * i + 1], control=pos[2 * i])
            if not bos and (alle or self.two_qubit or self.select[i] == "F"):
                U += X(target=pos[2 * i + 1], control=pos[2 * i])
        if not bos:
            U += self.jw_to_me()
        return U

    def me_to_jw(self) -> QCircuit:
        """Return the circuit from this encoding to Jordan-Wigner (inverse of ``jw_to_me``)."""
        return self.jw_to_me().dagger()

    def jw_to_me(self) -> QCircuit:
        """Return the circuit from Jordan-Wigner to this encoding.

        Identity for Jordan-Wigner; for (tree) Bravyi-Kitaev the circuit of the qubit encoding,
        applied to the qubits of the fermionic spin orbitals.
        """
        if type(self) not in (BravyiKitaev, BravyiKitaevTree) or not len(self.FER_SO):
            return QCircuit()
        return (
            getattr(qubit_encodings, type(self).__name__)(
                n_electrons=self.n_electrons, n_orbitals=len(self.FER_SO) // 2
            )
            .jw_to_me()
            .map_qubits(dict(enumerate(self.FER_SO)))
        )

    def map_state(self, state: list, *args, **kwargs):
        """Map spin orbital occupations to the qubit occupations of this encoding.

        The Bravyi-Kitaev subclasses use the generic mapping of ``EncodingBase``.

        Parameters
        ----------
        state : list of int
            Occupation (0 or 1) of the spin orbitals, ordered ``[0 alpha, 0 beta, 1 alpha, ...]``.
            Missing entries are filled with 0.

        Returns
        -------
        list of int
            Occupation of the qubits.

        Raises
        ------
        ValueError
            If a bosonic orbital has different alpha and beta occupation.
        """
        state = state + [0] * (2 * self.n_orbitals - len(state))
        if not all(
            state[2 * i] == state[2 * i + 1]
            for i in range(self.n_orbitals)
            if self.select[i] == "B"
        ):
            raise ValueError("Incompatible state and encoding selection")
        if type(self) in (BravyiKitaev, BravyiKitaevTree):
            return EB.map_state(self, state)
        for i in range(len(state) // 2):
            if self.select[i] == "B":
                if self.two_qubit:
                    pass
                else:
                    state[2 * i + 1] = 0
        if self.up_then_down:
            up = [state[2 * i] for i in range(self.n_orbitals)]
            down = [state[2 * i + 1] for i in range(self.n_orbitals)]
            if self.condense:
                for i in [*self.select.keys()][::-1]:
                    if self.select[i] == "B":
                        down.pop(i)
            return up + down
        elif self.condense:
            for i in [*self.select.keys()][::-1]:
                if self.select[i] == "B":
                    state.pop(2 * i + 1)
            return state
        else:
            return state

    @property
    def n_qubits(self) -> int:
        """Number of qubits of the encoding."""
        # two qubits per fermionic orbital, one per bosonic orbital unless not condensed (two_qubit implies that)
        select = list(self.select.values())
        return 2 * select.count("F") + select.count("B") * (1 + (not self.condense))

    @property
    def fer_qubits(self) -> list:
        """Qubits the fermionic modes (the spin orbitals in ``FER_SO``) are encoded on."""
        return self.FER_SO

    def up(self, i):
        """Return the qubit index of the up spin orbital of spatial orbital ``i``."""
        return self.pos[2 * i]

    def down(self, i):
        """Return the qubit index of the down spin orbital of spatial orbital ``i``, None if it has
        no qubit.
        """
        try:
            return self.pos[2 * i + 1]
        except KeyError:
            return None

    def update_select(
        self, select: str | dict | list | tuple, n_orb: int | None = None
    ):
        """Set the F/B encoding of the orbitals and recompute the qubit positions.

        Parameters
        ----------
        select : str, dict, list or tuple
            Encoding of each spatial orbital, "F" (fermionic, two qubits) or "B" (hard-core boson,
            one qubit). As str or list e.g. ``"FBB"``, as dict ``{0: "F", 1: "B"}``. Missing
            orbitals are set to "B".
        n_orb : int, optional
            Number of orbitals. Default is ``self.n_orbitals``.

        Raises
        ------
        ValueError
            If a string or dict contains characters other than "F" and "B".
        TypeError
            If ``select`` has another type.
        """
        if n_orb is None:
            n_orb = self.n_orbitals

        def verify_selection_str(select: str, n_orb: int) -> dict:
            """Return the selection as dict, padded with "B" or cut to ``n_orb`` orbitals."""
            sel = {}
            if len(select) >= n_orb:
                select = select[:n_orb]
            else:
                select += (n_orb - len(select)) * "B"
            for i, enc in enumerate(select):
                if enc in ["F", "B"]:
                    sel.update({i: enc})
                else:
                    raise ValueError(
                        f"Warning, encoding character not recognised on position {i}: {enc}.\n Please choose between F (Fermionic) and B (Bosonic)."
                    )
            return sel

        def verify_selection_dict(select: dict, n_orb: int) -> dict:
            """Return the selection as complete dict, missing orbitals are "B"."""
            sel = {}
            for i in range(n_orb):
                if i in [*select.keys()]:
                    if select[i] in ["F", "B"]:
                        sel.update({i: select[i]})
                    else:
                        raise ValueError(
                            f"Warning, encoding character not recognised on entry { ({i: sel[i]}) }.\n Please choose between F (Fermionic) and B (Bosonic)."
                        )
                else:
                    sel.update({i: "B"})
            return sel

        def verify_selection_list(select: list | tuple, n_orb: int) -> dict:
            """Return the selection as dict, padded with "B" or cut to ``n_orb`` orbitals."""
            select = [*select]
            sel = {}
            if len(select) >= n_orb:
                select = select[:n_orb]
            else:
                select = select + (n_orb - len(select)) * ["B"]
            for i in range(len(select)):
                if select[i] in ["F", "B"]:
                    sel.update({i: select[i]})
                else:
                    raise ValueError(
                        f"Warning, encoding character not recognised on position {i}: {select[i]}.\n Please choose between F (Fermionic) and B (Bosonic)."
                    )
            return sel

        def select_to_list(sel):
            """Return the list of fermionic qubits and the dict mapping spin orbitals to qubits."""
            hcb = 0
            FER_SO = []
            pos = {}
            up = self.up_then_down
            two = self.two_qubit
            for i in sel:
                if sel[i] == "B":
                    pos[2 * i] = i + (i - hcb) * (not up)
                    if two:
                        pos[2 * i + 1] = i + self.n_orbitals * up + (not up) * (i + 1)
                        FER_SO.append(pos[2 * i])
                        FER_SO.append(pos[2 * i + 1])
                    elif self.condense:
                        hcb += 1
                else:
                    pos[2 * i] = i + (i - hcb) * (not up)
                    pos[2 * i + 1] = i - hcb + up * self.n_orbitals + (not up) * (i + 1)
                    FER_SO.append(pos[2 * i])
                    FER_SO.append(pos[2 * i + 1])
            return FER_SO, pos

        if type(select) is dict:
            select = verify_selection_dict(select=select, n_orb=n_orb)
        elif type(select) is str:
            select = verify_selection_str(select=select, n_orb=n_orb)
        elif type(select) is list or type(select) is tuple:
            select = verify_selection_list(select=select, n_orb=n_orb)
        else:
            raise TypeError(
                f"Warning, encoding format not recognised: {type(select)}.\n Please choose either a Str, Dict, List or Tuple."
            )
        self.FER_SO, self.pos = select_to_list(select)
        self.select = select


class BravyiKitaev(JordanWigner):
    """Bravyi-Kitaev encoding (``openfermion.bravyi_kitaev``) of the fermionic orbitals.

    The bosonic ("B") orbitals stay hard-core bosons. Parameters as in ``JordanWigner``.
    """


class BravyiKitaevTree(JordanWigner):
    """Bravyi-Kitaev tree encoding (``openfermion.bravyi_kitaev_tree``) of the fermionic orbitals.

    The bosonic ("B") orbitals stay hard-core bosons. Parameters as in ``JordanWigner``.
    """


class BravyiKitaevFast(JordanWigner):
    """Bravyi-Kitaev superfast encoding (``qubit_base.encodings.BravyiKitaevFast``) of the fermionic orbitals.

    One qubit per edge between two fermionic spin orbitals. The edges take the qubits of the
    fermionic spin orbitals and then new qubits after the last one. The bosonic ("B") orbitals stay
    hard-core bosons on their own qubit. Parameters as in ``JordanWigner``, ``up_then_down`` can't be
    changed. There is no ``hcb_to_me``, so ansaetze that need it (e.g. UpCCGSD) are not available.
    """

    def __init__(self, n_electrons, n_orbitals, select: dict, *args, **kwargs):
        if kwargs.pop("up_then_down", False):
            warnings.warn(
                f"{type(self).__name__} has no up_then_down option: its qubits are the edges between spin orbitals, it is ignored",
                TequilaWarning,
            )
        super().__init__(n_electrons, n_orbitals, select, False, *args, **kwargs)

    @property
    def fer_qubits(self) -> list:
        n_edges = len(self.FER_SO) * (len(self.FER_SO) - 1) // 2
        n = super().n_qubits
        return (self.FER_SO + list(range(n, n + n_edges)))[:n_edges]

    @property
    def n_qubits(self) -> int:
        return max([super().n_qubits, *(q + 1 for q in self.fer_qubits)])

    def map_state(self, state: list, *args, **kwargs):
        raise TequilaException(
            f"{type(self).__name__} encodes no basis state as a qubit basis state, use prepare_state"
        )

    def prepare_state(self, state: list) -> QCircuit:
        """Return the circuit preparing a basis state from ``|0...0>``.

        X gates on the occupied bosonic qubits, and the circuit of ``qubit_base.encodings.BravyiKitaevFast``
        on the edge qubits for the fermionic spin orbitals.

        Parameters
        ----------
        state : list of int
            Occupation numbers of the spin orbitals ``[0_up, 0_down, 1_up, 1_down, ...]``.

        Returns
        -------
        tq.QCircuit

        Raises
        ------
        ValueError
            If the two spin orbitals of a bosonic orbital have different occupations.
        """
        state = state + [0] * (2 * self.n_orbitals - len(state))
        fer = [0] * len(self.FER_SO)
        U = QCircuit()
        for i, occ in enumerate(state):
            if self.two_qubit or self.select[i // 2] == "F":
                fer[self.FER_SO.index(self.pos[i])] = occ
            elif state[i - i % 2] != state[i - i % 2 + 1]:
                raise ValueError("Incompatible state and encoding selection")
            elif i % 2 == 0 and occ:
                U += X(target=self.pos[i])
        if len(self.FER_SO):
            U += (
                qubit_encodings.BravyiKitaevFast(
                    n_electrons=self.n_electrons, n_orbitals=len(self.FER_SO) // 2
                )
                .prepare_state(fer)
                .map_qubits(dict(enumerate(self.fer_qubits)))
            )
        return U

    def hcb_to_me(self, *args, **kwargs):
        raise TequilaException(f"{type(self).__name__}::hcb_to_me: unimplemented")

    def jw_to_me(self) -> QCircuit:
        raise TequilaException(f"{type(self).__name__}::jw_to_me: unimplemented")


class TaperedLinearEncoding(JordanWigner):
    r"""Base class of encodings that are a linear map of the hybrid Jordan-Wigner qubits.

    The qubits are :math:`q = A n + s \pmod 2`, with ``n`` the Jordan-Wigner qubits. The tapered
    qubits store fixed electron parities, so they are projected out and stay in :math:`|0\rangle`.
    Subclasses implement ``linear_map``. Parameters as in ``JordanWigner``.
    """

    def linear_map(self) -> tuple[dict, dict, list]:
        """Return the linear map of the encoding (implemented by the subclasses).

        Returns
        -------
        rows : dict
            ``{qubit: Jordan-Wigner qubits whose sum it stores}``; qubits not present are unchanged.
        shift : dict
            ``{qubit: constant bit added}``.
        tapered : list of int
            The tapered qubits.
        """
        raise NotImplementedError(f"{type(self).__name__}::linear_map")

    def matrix(self) -> tuple[list, numpy.ndarray, numpy.ndarray]:
        """Return the qubits of the map and the matrix ``A`` and vector ``s`` in that ordering.

        Returns
        -------
        qubits : list of int
        A : numpy.ndarray
            Binary matrix of the map.
        s : numpy.ndarray
            Binary shift vector.
        """
        rows, shift, _ = self.linear_map()
        qubits = sorted(set(self.pos.values()))
        index = {q: k for k, q in enumerate(qubits)}
        A = numpy.eye(len(qubits), dtype=int)
        for q, row in rows.items():
            A[index[q]] = 0
            for c in row:
                A[index[q], index[c]] ^= 1
        s = numpy.array([shift.get(q, 0) for q in qubits], dtype=int)
        return qubits, A, s

    @staticmethod
    def row_reduction(A: numpy.ndarray) -> list:
        """Return the row operations that bring the binary matrix ``A`` to the identity.

        Parameters
        ----------
        A : numpy.ndarray
            Invertible binary matrix.

        Returns
        -------
        list of tuple of int
            Operations ``(target, control)``, each meaning ``row_target += row_control (mod 2)``.
        """
        A = A.copy()
        ops = []
        for col in range(len(A)):
            if not A[col, col]:
                pivot = next(r for r in range(col + 1, len(A)) if A[r, col])
                A[col] ^= A[pivot]
                ops.append((col, pivot))
            for r in range(len(A)):
                if r != col and A[r, col]:
                    A[r] ^= A[col]
                    ops.append((r, col))
        return ops

    def do_transform(
        self,
        fermion_operator: openfermion.FermionOperator | list | tuple,
        *args,
        **kwargs,
    ) -> QubitHamiltonian:
        r"""Return the Jordan-Wigner operator conjugated with ``jw_to_me`` and projected onto the tapered qubits in :math:`|0\rangle`.

        Parameters
        ----------
        fermion_operator : openfermion.FermionOperator or list
            Operator to transform, see ``JordanWigner.do_transform``.

        Returns
        -------
        QubitHamiltonian
        """
        qop = super().do_transform(fermion_operator, *args, **kwargs)
        if not len(self.FER_SO):
            return qop
        _, _, tapered = self.linear_map()
        qubits, A, s = self.matrix()
        index = {q: k for k, q in enumerate(qubits)}
        # n = A^-1 (q + s)
        Ainv = numpy.eye(len(qubits), dtype=int)
        for t, c in self.row_reduction(A):
            Ainv[t] ^= Ainv[c]

        def image(q: int, p: str) -> openfermion.QubitOperator:
            # conjugation of the single qubit pauli p on q by jw_to_me
            if p == "Y":
                return 1j * image(q, "X") * image(q, "Z")
            if p == "X":  # flips n_q: flips every qubit storing it
                return openfermion.QubitOperator(
                    tuple((qubits[r], "X") for r in numpy.flatnonzero(A[:, index[q]]))
                )
            row = Ainv[index[q]]  # (-1)^n_q
            return (-1) ** int(row @ s % 2) * openfermion.QubitOperator(
                tuple((qubits[k], "Z") for k in numpy.flatnonzero(row))
            )

        projected = openfermion.QubitOperator()
        for term, coeff in qop.to_openfermion().terms.items():
            op = openfermion.QubitOperator((), coeff)
            for q, p in term:
                op *= image(q, p)
            # projection onto |0> of the tapered qubits: X and Y vanish, Z is the identity
            for term, coeff in op.terms.items():
                if any(q in tapered and p != "Z" for q, p in term):
                    continue
                projected += openfermion.QubitOperator(
                    tuple((q, p) for q, p in term if q not in tapered), coeff
                )
        projected.compress()
        return QubitHamiltonian.from_openfermion(projected)

    def jw_to_me(self) -> QCircuit:
        """Return the circuit from the hybrid Jordan-Wigner qubits to this encoding.

        The CNOTs of the row reduction of ``A`` (in reversed order) build the map, and X gates add the
        shift ``s``.

        Returns
        -------
        QCircuit
        """
        U = QCircuit()
        if not len(self.FER_SO):
            return U
        qubits, A, s = self.matrix()
        # A is the product of the row operations reducing it, in reversed order
        for t, c in self.row_reduction(A)[::-1]:
            U += X(target=qubits[t], control=qubits[c])
        for k in numpy.flatnonzero(s):
            U += X(target=qubits[k])
        return U

    def map_state(self, state: list, *args, **kwargs):
        r"""Map spin orbital occupations to the qubit occupations of this encoding.

        The Jordan-Wigner occupations ``n`` are mapped to :math:`A n + s \pmod 2`.

        Parameters
        ----------
        state : list of int
            Occupation of the spin orbitals, see ``JordanWigner.map_state``.

        Returns
        -------
        list of int
        """
        state = list(super().map_state(state, *args, **kwargs))
        if not len(self.FER_SO):
            return state
        qubits, A, s = self.matrix()
        n = numpy.array([state[q] for q in qubits], dtype=int)
        for q, v in zip(qubits, (A @ n + s) % 2):
            state[q] = int(v)
        return state


class TaperedBinary(TaperedLinearEncoding):
    r"""Tapered binary encoding: checksum code on top of the hybrid Jordan-Wigner encoding.

    The qubits of the last fermionic orbital store the alpha and beta electron parities, which are
    fixed, so they are tapered and stay in :math:`|0\rangle`. The bosonic qubits enter both parities,
    since they hold one alpha and one beta electron. Parameters as in ``JordanWigner``.

    References
    ----------
    M. Steudtner and S. Wehner, New J. Phys. 20, 063010 (2018), arXiv:1712.07067.
    """

    def linear_map(self) -> tuple[dict, dict, list]:
        """Return the checksum map, see ``TaperedLinearEncoding.linear_map``."""
        alpha = [self.pos[2 * i] for i in range(self.n_orbitals)]
        beta = [
            self.pos[2 * i + 1]
            if (self.two_qubit or self.select[i] == "F")
            else self.pos[2 * i]
            for i in range(self.n_orbitals)
        ]
        qa, qb = self.FER_SO[-2], self.FER_SO[-1]
        n_beta = self.n_electrons - self.n_alpha
        return (
            {qa: alpha, qb: beta},
            {qa: self.n_alpha % 2, qb: n_beta % 2},
            [qa, qb],
        )


class TaperedBravyiKitaev(TaperedLinearEncoding):
    r"""Tapered (symmetry-conserving) Bravyi-Kitaev encoding on top of the hybrid Jordan-Wigner encoding.

    A Bravyi-Kitaev tree acts on the alpha and on the beta fermionic qubits. The alpha root stores
    the alpha parity and the beta root the total parity; both are fixed, so they are tapered and stay
    in :math:`|0\rangle`. The bosonic qubits enter the alpha parity; they hold two electrons, so they
    do not change the total one. Parameters as in ``JordanWigner``.

    References
    ----------
    S. Bravyi, J. M. Gambetta, A. Mezzacapo and K. Temme, arXiv:1701.08213 (2017) (tapering).
    V. Havlíček, M. Troyer and J. D. Whitfield, Phys. Rev. A 95, 032332 (2017), arXiv:1701.07072
    (Bravyi-Kitaev tree encoding).
    """

    def linear_map(self) -> tuple[dict, dict, list]:
        """Return the Bravyi-Kitaev tree map with tapered roots, see ``TaperedLinearEncoding.linear_map``."""
        alpha, beta = self.FER_SO[0::2], self.FER_SO[1::2]
        rows = {}
        for modes in [alpha, beta]:
            tree = openfermion.FenwickTree(len(modes))
            for j in range(len(modes)):
                # qubit j stores the sum of its subtree
                subtree, stack = [], [tree.get_node(j)]
                while stack:
                    node = stack.pop()
                    subtree.append(modes[node.index])
                    stack += node.children
                rows[modes[j]] = subtree
        bos = [
            self.pos[2 * i]
            for i in range(self.n_orbitals)
            if self.select[i] == "B" and not self.two_qubit
        ]
        rows[alpha[-1]] = rows[alpha[-1]] + bos
        rows[beta[-1]] = rows[beta[-1]] + alpha
        shift = {
            alpha[-1]: self.n_alpha % 2,
            beta[-1]: self.n_electrons % 2,
        }
        return rows, shift, [alpha[-1], beta[-1]]
