"""Wavefunction of a fixed number of electrons in ``n_orb`` orbitals, sparse (spex) or as a CI vector (ffsim, fqe, tcc)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from tequila import BitNumbering, BitString, QubitWaveFunction, TequilaException
from tequila.utils.bitstrings import reverse_int_bits


class FermionicWaveFunction(QubitWaveFunction):
    r"""Wavefunction of ``n_orb`` spatial orbitals and a fixed number of electrons.

    The easiest way to write one is as a sum of determinants, like on paper; the number of
    orbitals and electrons follow from it (see ``from_string``). Each ``|...>`` lists the
    occupation of the spin orbitals in up-then-down order, qubit 0 first: the alpha
    orbitals ``0 .. n_orb-1``, then the beta orbitals.

    It is a ``QubitWaveFunction`` on ``2 * n_orb`` qubits (LSB numbering: the alpha orbitals are
    the low ``n_orb`` bits of a key, the beta orbitals the high ones) that never stores the
    :math:`2^N` qubit states. Everything that works for a ``QubitWaveFunction`` (``inner``,
    ``norm``, ``normalize``, ``isclose``, indexing, arithmetic) works here. There are two
    storages, like the sparse and dense ``QubitWaveFunction``:

    - **Sparse** (default): a dictionary of the determinants with a non-zero amplitude, as the
      ``"spex"`` backend uses and returns. Only the number of electrons is enforced, the
      determinants may have different :math:`S_z` (spin-flip gates).
    - **CI vector**: the amplitudes of one :math:`(n_\alpha, n_\beta)` sector, as the ``"ffsim"``,
      ``"fqe"`` and ``"tcc"`` backends use and return. It has the layout of PySCF and ffsim:
      address ``i_alpha * n_beta_strings + i_beta``, the strings of each spin in increasing order.

    Parameters
    ----------
    state : QubitWaveFunction or dict or numpy.ndarray, optional
        A wavefunction in up-then-down ordering, from which ``n_orb`` and ``nelec`` are read
        (``nelec`` from its first determinant); or a dictionary {LSB integer of the determinant:
        amplitude}; or the CI vector of the sector. Default is the zero state.
    n_orb : int, optional
        Number of spatial orbitals. Needed unless ``state`` is a ``QubitWaveFunction``.
    nelec : tuple of int, optional
        Number of alpha and beta electrons. Needed unless ``state`` is a ``QubitWaveFunction``.
    dense : bool, optional
        Store the CI vector of the sector, which has :math:`\binom{n_{orb}}{n_\alpha}
        \binom{n_{orb}}{n_\beta}` amplitudes. Default is True for a ``numpy.ndarray`` and
        False otherwise.

    Attributes
    ----------
    n_orb : int
        Number of spatial orbitals.
    nelec : tuple of int
        Number of alpha and beta electrons. For a CI vector this is its sector; for a sparse
        state it is that of the reference determinant, and only ``sum(nelec)`` is enforced.

    Raises
    ------
    ValueError
        If ``n_orb`` or ``nelec`` can not be inferred, or the CI vector has the wrong length.
    TequilaException
        If ``state`` has amplitudes outside the sector (CI vector) or with another number of
        electrons (sparse).

    See Also
    --------
    from_string : Write the state as a sum of determinants.
    to_qubit_wavefunction : Convert to a plain sparse ``QubitWaveFunction``.
    sunrise.simulate : Returns one for every fermionic backend.
    sunrise.QuantumChemistryBase.compute_fci : Returns the FCI state as one (up-then-down molecules).

    Notes
    -----
    A CI vector can not leave its sector, so setting an amplitude outside it, or adding qubits,
    raises; use a sparse state or ``to_qubit_wavefunction`` for that. Items are indexed by the
    integer of the qubit basis state (LSB numbering) or by a tequila ``BitString``.

    Examples
    --------
    A sum of determinants of 4 spatial orbitals with 2 alpha and 2 beta electrons:

    >>> import sunrise as sun
    >>> wfn = sun.FermionicWaveFunction.from_string("0.6|11001100> - 0.8|10101010>")
    >>> wfn.n_orb, wfn.nelec
    (4, (2, 2))
    >>> complex(wfn[0b110011])  # the amplitude of |11001100>
    (0.6+0j)

    The same from a ``QubitWaveFunction``, or from a CI vector (here Hartree-Fock for 2 orbitals
    and one alpha and one beta electron):

    >>> import numpy as np
    >>> import tequila as tq
    >>> wfn = sun.FermionicWaveFunction(tq.QubitWaveFunction.from_string("|11001100>"))
    >>> hf = sun.FermionicWaveFunction(np.array([1, 0, 0, 0]), n_orb=2, nelec=(1, 1))
    >>> hf.dense, wfn.dense
    (True, False)

    As the initial state of a circuit:

    >>> U = sun.FCircuit(initial_state=wfn) + sun.gates.UC(0, 1, "a")
    """

    def __init__(
        self,
        state: QubitWaveFunction | dict | np.ndarray | None = None,
        n_orb: int | None = None,
        nelec: tuple[int, int] | None = None,
        dense: bool | None = None,
    ):
        if isinstance(state, FermionicWaveFunction):
            n_orb = state.n_orb if n_orb is None else n_orb
            nelec = state.nelec if nelec is None else nelec
        elif isinstance(state, QubitWaveFunction):
            n_orb = state.n_qubits // 2 if n_orb is None else n_orb
            if nelec is None:
                # the sector of the first determinant, alpha in the low n_orb bits
                key = next(state.keys(), None)
                if key is None:
                    raise ValueError("the sector of an empty wavefunction is unknown")
                k = key.to_integer(numbering=BitNumbering.LSB)
                nelec = ((k & ((1 << n_orb) - 1)).bit_count(), (k >> n_orb).bit_count())
        if n_orb is None or nelec is None:
            raise ValueError(
                "n_orb and nelec are needed, unless state is a QubitWaveFunction"
            )
        is_civec = not (state is None or isinstance(state, (QubitWaveFunction, dict)))
        super().__init__(2 * n_orb, numbering=BitNumbering.LSB, init_state=False)
        self.n_orb = n_orb
        self.nelec = (int(nelec[0]), int(nelec[1]))
        self._alpha = self._beta = None
        if is_civec or dense:
            # occupation strings of each spin in increasing order, as in pyscf.fci.cistring
            self._alpha, self._beta = (
                np.array(
                    sorted(
                        sum(1 << i for i in occ)
                        for occ in combinations(range(n_orb), n)
                    ),
                    dtype=np.int64,
                )
                for n in self.nelec
            )
            dim = len(self._alpha) * len(self._beta)
            self._state = np.zeros(dim, dtype=complex)
        else:
            self._state = {}
        if is_civec:
            self._state = np.array(state, dtype=complex).ravel()
            if len(self._state) != dim:
                raise ValueError(
                    f"CI vector of the sector {self.nelec} in {n_orb} orbitals must have "
                    f"{dim} amplitudes, received {len(self._state)}"
                )
        elif isinstance(state, QubitWaveFunction):
            for k, v in state.raw_items():
                if v != 0:
                    if state.numbering != BitNumbering.LSB:
                        k = reverse_int_bits(k, state.n_qubits)
                    self[k] = v
        elif isinstance(state, dict):
            for k, v in state.items():
                if v != 0:
                    self[k] = v

    @classmethod
    def from_string(
        cls, string: str, numbering: BitNumbering = BitNumbering.MSB
    ) -> FermionicWaveFunction:
        r"""Create the sparse state from a sum of determinants, written like on paper.

        Parameters
        ----------
        string : str
            Determinants with coefficients, e.g. ``"0.6|11001100> - 0.8|10101010>"``. Each
            ``|...>`` lists the occupation of the spin orbitals, qubit 0 first: the alpha
            orbitals, then the beta orbitals. All determinants must have the same number of
            electrons.
        numbering : BitNumbering, optional
            Numbering of the bitstrings in ``string``. Default is MSB, as for
            ``QubitWaveFunction.from_string``.

        Returns
        -------
        FermionicWaveFunction
            The state, not normalized. ``n_orb`` is half the number of bits, ``nelec`` the number
            of ones in the alpha and beta half of the first determinant.

        Raises
        ------
        TequilaException
            If the determinants have different numbers of electrons.

        Examples
        --------
        >>> wfn = sun.FermionicWaveFunction.from_string("|11001100>")  # Hartree-Fock
        """
        return cls(QubitWaveFunction.from_string(string, numbering))

    @property
    def dense(self) -> bool:
        """bool : True if the state is stored as the CI vector of one sector, False if sparse."""
        return isinstance(self._state, np.ndarray)

    def _address(self, key: int | BitString) -> int | None:
        """Return where a qubit basis state is stored (CI vector address or LSB integer), None if it can not be."""
        if isinstance(key, BitString):
            key = (
                key.integer
                if key.numbering == BitNumbering.LSB
                else reverse_int_bits(key.integer, key.nbits)
            )
        key = int(key)
        if not self.dense:
            ok = key.bit_count() == sum(self.nelec) and key >> (2 * self.n_orb) == 0
            return key if ok else None
        a, b = key & ((1 << self.n_orb) - 1), key >> self.n_orb
        ia = np.searchsorted(self._alpha, a)
        ib = np.searchsorted(self._beta, b)
        if (
            ia < len(self._alpha)
            and self._alpha[ia] == a
            and ib < len(self._beta)
            and self._beta[ib] == b
        ):
            return int(ia * len(self._beta) + ib)
        return None

    def __getitem__(self, key: int | BitString) -> complex:
        """Return the amplitude of a qubit basis state (LSB integer or BitString), 0 if it can not be in the state."""
        address = self._address(key)
        if address is None:
            return 0
        return self._state[address] if self.dense else self._state.get(address, 0)

    def __setitem__(self, key: int | BitString, value: complex) -> None:
        """Set the amplitude of a qubit basis state (LSB integer or BitString); only 0 is allowed where the state can not have any."""
        address = self._address(key)
        if address is not None:
            self._state[address] = value if self.dense else complex(value)
        elif value != 0:
            raise TequilaException(
                f"basis state {key} has not the {self.nelec} electrons of the "
                f"{'CI vector sector' if self.dense else 'wavefunction'}, "
                "convert with to_qubit_wavefunction() first"
            )

    def raw_items(self):
        """Return a generator of the (LSB integer key, amplitude) pairs: those of the sector for a CI vector, the stored ones if sparse."""
        if not self.dense:
            return super().raw_items()
        keys = (self._alpha[:, None] | (self._beta[None, :] << self.n_orb)).ravel()
        return zip(keys.tolist(), self._state)

    def set_state(self, value, copy: bool = True) -> None:
        """Not supported: convert with ``to_qubit_wavefunction`` first."""
        raise TequilaException(
            "a FermionicWaveFunction can not be set to a qubit state vector, "
            "convert with to_qubit_wavefunction() first"
        )

    def __imul__(self, other: complex):
        if self.dense:
            self._state *= other
        else:
            for k in self._state:
                self._state[k] *= other
        return self

    def inner(self, other: QubitWaveFunction) -> complex:
        """Return the inner product with another wavefunction, directly on the CI vectors if they share the sector."""
        if (
            self.dense
            and isinstance(other, FermionicWaveFunction)
            and other.dense
            and (other.n_orb, other.nelec) == (self.n_orb, self.nelec)
        ):
            return np.vdot(self._state, other._state)
        return super().inner(other)

    def to_qubit_wavefunction(self) -> QubitWaveFunction:
        """Return the state as a plain sparse ``QubitWaveFunction`` (LSB numbering), without the zero amplitudes.

        Returns
        -------
        QubitWaveFunction
            The same state, with no restriction on the amplitudes that can be set.
        """
        result = QubitWaveFunction(self.n_qubits, numbering=BitNumbering.LSB)
        for k, v in self.raw_items():
            if v != 0:
                result[k] = v
        return result
