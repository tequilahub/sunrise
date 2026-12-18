"""Wavefunction of one particle-number and spin sector, stored as a CI vector for the fermionic backends."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from tequila import BitNumbering, BitString, QubitWaveFunction, TequilaException
from tequila.utils.bitstrings import reverse_int_bits


class FermionicWaveFunction(QubitWaveFunction):
    r"""Wavefunction with fixed :math:`(n_\alpha, n_\beta)`, stored as a CI vector.

    A ``QubitWaveFunction`` on ``2 * n_orb`` qubits in up-then-down ordering (LSB numbering:
    the alpha orbitals are the low ``n_orb`` bits of a key, the beta orbitals the high ones),
    of which only the :math:`\binom{n_{orb}}{n_\alpha}\binom{n_{orb}}{n_\beta}` amplitudes of
    one sector are stored. The CI vector has the layout of PySCF and ffsim: address
    ``i_alpha * n_beta_strings + i_beta``, the strings of each spin in increasing order.
    The fermionic backends read and return it without going through the :math:`2^N` qubit
    states; everything else works as for any ``QubitWaveFunction``.

    Parameters
    ----------
    n_orb : int
        Number of spatial orbitals.
    nelec : tuple of int
        Number of alpha and beta electrons.
    state : numpy.ndarray or QubitWaveFunction, optional
        CI vector in the layout above, or a wavefunction (in up-then-down ordering) to convert.
        Default is the zero vector.

    Raises
    ------
    ValueError
        If the CI vector has the wrong length.
    TequilaException
        If ``state`` has amplitudes outside the sector.

    See Also
    --------
    to_qubit_wavefunction : Convert to a sparse ``QubitWaveFunction``.

    Notes
    -----
    Setting an amplitude outside the sector, or adding qubits, raises; convert with
    ``to_qubit_wavefunction`` first.

    Examples
    --------
    >>> wfn = sun.FermionicWaveFunction(2, (1, 1), [1.0, 0.0, 0.0, 0.0])  # |1010>, up-then-down
    >>> U = sun.FCircuit(initial_state=wfn) + gates.UC(0, 1, "a")
    """

    def __init__(
        self,
        n_orb: int,
        nelec: tuple[int, int],
        state: np.ndarray | QubitWaveFunction | None = None,
    ):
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
        address = self._address(key)
        return 0 if address is None else self._state[address]

    def __setitem__(self, key: int | BitString, value: complex) -> None:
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
