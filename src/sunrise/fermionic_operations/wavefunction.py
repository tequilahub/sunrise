"""Wavefunction of one particle-number and spin sector, stored as a CI vector for the fermionic backends."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from tequila import BitNumbering, BitString, QubitWaveFunction, TequilaException
from tequila.utils.bitstrings import reverse_int_bits


class FermionicWaveFunction(QubitWaveFunction):
    r"""Wavefunction of one particle-number and spin sector :math:`(n_\alpha, n_\beta)`, stored as a CI vector.

    The easiest way to write one is as a sum of determinants, like on paper; the number of
    orbitals and electrons follow from it (see ``from_string``). Each ``|...>`` lists the
    occupation of the spin orbitals in up-then-down order, qubit 0 first: the alpha
    orbitals ``0 .. n_orb-1``, then the beta orbitals.

    It is a ``QubitWaveFunction`` on ``2 * n_orb`` qubits (LSB numbering: the alpha orbitals are
    the low ``n_orb`` bits of a key, the beta orbitals the high ones), of which only the
    :math:`\binom{n_{orb}}{n_\alpha}\binom{n_{orb}}{n_\beta}` amplitudes of one sector are
    stored. Everything that works for a ``QubitWaveFunction`` (``inner``, ``norm``,
    ``normalize``, ``isclose``, indexing, arithmetic) works here, without the :math:`2^N` qubit
    states. The fermionic backends read and return it directly.

    Parameters
    ----------
    state : QubitWaveFunction or numpy.ndarray, optional
        A wavefunction in up-then-down ordering, from which ``n_orb`` and ``nelec`` are read
        (``nelec`` from its first determinant); or the CI vector, with the layout of PySCF and
        ffsim: address ``i_alpha * n_beta_strings + i_beta``, the strings of each spin in
        increasing order. Default is the zero vector.
    n_orb : int, optional
        Number of spatial orbitals. Needed unless ``state`` is a ``QubitWaveFunction``.
    nelec : tuple of int, optional
        Number of alpha and beta electrons. Needed unless ``state`` is a ``QubitWaveFunction``.

    Attributes
    ----------
    n_orb : int
        Number of spatial orbitals.
    nelec : tuple of int
        Number of alpha and beta electrons.

    Raises
    ------
    ValueError
        If ``n_orb`` or ``nelec`` can not be inferred, or the CI vector has the wrong length.
    TequilaException
        If ``state`` has amplitudes outside the sector.

    See Also
    --------
    from_string : Write the state as a sum of determinants.
    to_qubit_wavefunction : Convert to a sparse ``QubitWaveFunction``.
    sunrise.simulate : Returns one with the ``"ffsim"``, ``"fqe"`` and ``"tcc"`` backends.
    sunrise.QuantumChemistryBase.compute_fci : Returns the FCI state as one (up-then-down molecules).

    Notes
    -----
    Setting an amplitude outside the sector, or adding qubits, raises; convert with
    ``to_qubit_wavefunction`` first. Items are indexed by the integer of the qubit basis state
    (LSB numbering) or by a tequila ``BitString``.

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

    As the initial state of a circuit:

    >>> U = sun.FCircuit(initial_state=wfn) + sun.gates.UC(0, 1, "a")
    """

    def __init__(
        self,
        state: QubitWaveFunction | np.ndarray | None = None,
        n_orb: int | None = None,
        nelec: tuple[int, int] | None = None,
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
        super().__init__(2 * n_orb, numbering=BitNumbering.LSB, init_state=False)
        self.n_orb = n_orb
        self.nelec = (int(nelec[0]), int(nelec[1]))
        # occupation strings of each spin in increasing order, as in pyscf.fci.cistring
        self._alpha, self._beta = (
            np.array(
                sorted(
                    sum(1 << i for i in occ) for occ in combinations(range(n_orb), n)
                ),
                dtype=np.int64,
            )
            for n in self.nelec
        )
        dim = len(self._alpha) * len(self._beta)
        if isinstance(state, FermionicWaveFunction) and (
            state.n_orb,
            state.nelec,
        ) == (n_orb, self.nelec):
            self._state = state._state.copy()
        elif isinstance(state, QubitWaveFunction):
            self._state = np.zeros(dim, dtype=complex)
            for k, v in state.raw_items():
                if state.numbering != BitNumbering.LSB:
                    k = reverse_int_bits(k, state.n_qubits)
                self[k] = v
        elif state is None:
            self._state = np.zeros(dim, dtype=complex)
        else:
            self._state = np.array(state, dtype=complex).ravel()
            if len(self._state) != dim:
                raise ValueError(
                    f"CI vector of the sector {self.nelec} in {n_orb} orbitals must have "
                    f"{dim} amplitudes, received {len(self._state)}"
                )

    @classmethod
    def from_string(
        cls, string: str, numbering: BitNumbering = BitNumbering.MSB
    ) -> FermionicWaveFunction:
        r"""Create the state from a sum of determinants, written like on paper.

        Parameters
        ----------
        string : str
            Determinants with coefficients, e.g. ``"0.6|11001100> - 0.8|10101010>"``. Each
            ``|...>`` lists the occupation of the spin orbitals, qubit 0 first: the alpha
            orbitals, then the beta orbitals. All determinants must have the same
            :math:`(n_\alpha, n_\beta)`.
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
            If the determinants are in different sectors.

        Examples
        --------
        >>> wfn = sun.FermionicWaveFunction.from_string("|11001100>")  # Hartree-Fock
        """
        return cls(QubitWaveFunction.from_string(string, numbering))

    def _address(self, key: int | BitString) -> int | None:
        """Return the CI vector address of a qubit basis state, None if it is outside the sector."""
        if isinstance(key, BitString):
            key = (
                key.integer
                if key.numbering == BitNumbering.LSB
                else reverse_int_bits(key.integer, key.nbits)
            )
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
        """Return the amplitude of a qubit basis state (LSB integer or BitString), 0 outside the sector."""
        address = self._address(key)
        return 0 if address is None else self._state[address]

    def __setitem__(self, key: int | BitString, value: complex) -> None:
        """Set the amplitude of a qubit basis state (LSB integer or BitString); outside the sector only 0 is allowed."""
        address = self._address(key)
        if address is not None:
            self._state[address] = value
        elif value != 0:
            raise TequilaException(
                f"basis state {key} is outside the (n_alpha, n_beta) = {self.nelec} sector, "
                "convert with to_qubit_wavefunction() first"
            )

    def raw_items(self):
        """Return a generator of the (LSB integer key, amplitude) pairs of the sector."""
        keys = (self._alpha[:, None] | (self._beta[None, :] << self.n_orb)).ravel()
        return zip(keys.tolist(), self._state)

    def set_state(self, value, copy: bool = True) -> None:
        """Not supported: the state is a CI vector, convert with ``to_qubit_wavefunction`` first."""
        raise TequilaException(
            "a FermionicWaveFunction can not be set to a qubit state vector, "
            "convert with to_qubit_wavefunction() first"
        )

    def __imul__(self, other: complex):
        self._state *= other
        return self

    def inner(self, other: QubitWaveFunction) -> complex:
        """Return the inner product with another wavefunction, directly on the CI vectors if they share the sector."""
        if isinstance(other, FermionicWaveFunction) and (other.n_orb, other.nelec) == (
            self.n_orb,
            self.nelec,
        ):
            return np.vdot(self._state, other._state)
        return super().inner(other)

    def to_qubit_wavefunction(self) -> QubitWaveFunction:
        """Return the state as a sparse ``QubitWaveFunction`` (LSB numbering), without the zero amplitudes.

        Returns
        -------
        QubitWaveFunction
            The same state, no longer restricted to the sector.
        """
        result = QubitWaveFunction(self.n_qubits, numbering=BitNumbering.LSB)
        for k, v in self.raw_items():
            if v != 0:
                result[k] = v
        return result
