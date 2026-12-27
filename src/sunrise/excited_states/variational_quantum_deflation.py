"""Variational quantum deflation (VQD) for excited states.

References
----------
O. Higgott, D. Wang and S. Brierley, Quantum 3, 156 (2019), doi:10.22331/q-2019-07-01-156.
"""

from numbers import Number

import tequila as tq
from openfermion import FermionOperator

from sunrise.expval import ExpectationValue, Fidelity
from sunrise.fermionic_operations.circuit import FCircuit
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase


def vqd_projection_method(
    H: tq.QubitHamiltonian | FermionOperator | str,
    U: tq.QCircuit | FCircuit,
    circuit_list: list[tq.QCircuit | FCircuit],
    constant_list: list[Number],
    mol: QuantumChemistryBase | None = None,
):
    r"""Return the variational quantum deflation (VQD) objective for the circuit ``U``.

    The energy is penalized by the overlap with each previously optimized state
    :math:`|\psi_k\rangle = V_k|0\rangle`,

    .. math::
        E = \langle\psi|H|\psi\rangle + \sum_k \beta_k |\langle\psi_k|\psi\rangle|^2,
        \qquad |\psi\rangle = U|0\rangle,

    built with ``sunrise.ExpectationValue`` and ``sunrise.Fidelity``. Minimizing it gives the
    next excited state. Tequila qubit circuits give the tequila objectives (the fidelity is the
    probability of the all-zero state after :math:`V_k U^\dagger`), sunrise FCircuits the
    fermionic brakets, to be optimized with ``sunrise.minimize``.

    Parameters
    ----------
    H : tq.QubitHamiltonian or FermionOperator or str
        Hamiltonian. For FCircuits, "H" is the molecular Hamiltonian of ``mol``.
    U : tq.QCircuit or FCircuit
        Circuit of the state being optimized.
    circuit_list : list of tq.QCircuit or FCircuit
        Circuits :math:`V_k` of the previously optimized states, of the same kind as ``U``.
    constant_list : list of float
        Penalty weights :math:`\beta_k`, one per previous state. They must exceed the energy gap
        to the wanted state, otherwise the minimum is a lower state plus the penalty.
    mol : QuantumChemistryBase, optional
        Molecule providing the integrals and the number of electrons for FCircuits.
        Not needed for qubit circuits.

    Returns
    -------
    tq.Objective
        VQD objective, to be minimized.

    Raises
    ------
    ValueError
        If ``circuit_list`` and ``constant_list`` differ in length.

    See Also
    --------
    sunrise.Fidelity : Squared overlap of two circuits.

    Examples
    --------
    >>> E1 = sun.excited_states.vqd_projection_method(H, U1, [U0], [1.0])
    >>> result = sun.minimize(E1)
    >>> E1 = sun.excited_states.vqd_projection_method("H", F1, [F0], [1.0], mol=mol)  # FCircuits
    """
    if len(circuit_list) != len(constant_list):
        raise ValueError(
            f"Circuit_list and constant_list have different lengths. len(circuit_list): '{len(circuit_list)}', len(constant_list): '{len(constant_list)}'"
        )
    E = ExpectationValue(U=U, H=H, mol=mol)
    for V_k, beta_k in zip(circuit_list, constant_list):
        E += beta_k * Fidelity(ket=U, bra=V_k, mol=mol)
    return E
