"""Fermionic swap circuits (``FermionicSWAP``) for rearranging orbitals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import tequila

if TYPE_CHECKING:
    # only for type hints, importing it at runtime would be circular
    from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase


@dataclass
class FermionicSWAP:
    """Build fermionic swap circuits for a molecule with qubits ordered as [up0, down0, up1, down1, ...].

    Parameters
    ----------
    mol : QuantumChemistryBase
        Molecule the circuits are built for.

    Examples
    --------
    >>> fswap = FermionicSWAP(mol)
    >>> U = fswap.f_swap(0, 3)
    """

    mol: QuantumChemistryBase

    def f(self, i: int, j: int) -> tequila.QCircuit:
        """Return the exact fermionic swap of two adjacent qubit modes, the building block of ``f_swap``.

        The gate is a SWAP followed by a CZ, built from 2 CNOTs (and 2 Hadamards)::

            |00> -> |00>, |01> -> |10>, |10> -> |01>, |11> -> -|11>

        Parameters
        ----------
        i : int
            First qubit index.
        j : int
            Second qubit index.

        Returns
        -------
        tq.QCircuit

        Notes
        -----
        Written by Francisco Javier Del Arco Santos.

        Examples
        --------
        >>> U = FermionicSWAP(mol).f(0, 1)
        """
        return (
            tequila.gates.H(target=i)
            + tequila.gates.CNOT(target=j, control=i)
            + tequila.gates.CNOT(target=i, control=j)
            + tequila.gates.H(target=j)
        )

    def f_swap(self, i: int, j: int) -> tequila.QCircuit:
        """Swap orbitals ``i`` and ``j`` (both spin components) with fermionic antisymmetry.

        Parameters
        ----------
        i : int
            Index of the first orbital.
        j : int
            Index of the second orbital.

        Returns
        -------
        tq.QCircuit
            A circuit that performs the fermionic swap.

        Notes
        -----
        Assumes the qubits are ordered as [up0, down0, up1, down1, ...], so that the spin-up and
        spin-down qubits of each orbital are adjacent. Each spin component is swapped directly, with
        the Jordan-Wigner sign of the modes in between as CZs: about ``4 * |j - i| + 6`` two-qubit
        gates, instead of the ``16 * |j - i| - 8`` of a network of adjacent swaps. The order of ``i``
        and ``j`` does not matter. Written by Francisco Javier Del Arco Santos.

        Examples
        --------
        ``f_swap(0, 1)`` performs the following transformations::

            +|0011> -> +|1100>
            +|0101> -> -|0101>

        >>> U = FermionicSWAP(mol).f_swap(0, 3)
        """
        i, j = min(i, j), max(i, j)
        U = tequila.QCircuit()
        if i == j:
            return U
        for p, q in [(2 * i, 2 * j), (2 * i + 1, 2 * j + 1)]:
            # f(p, q) swaps the modes with the sign of a double occupation, the CZs between the CNOTs
            # add the Jordan-Wigner sign (-1)^N of the modes in between when only one of p, q is occupied
            U += (
                self.f(p, q)
                + tequila.gates.CNOT(control=p, target=q)
                + tequila.gates.Z(target=list(range(p + 1, q)), control=q)
                + tequila.gates.CNOT(control=p, target=q)
            )
        return U
