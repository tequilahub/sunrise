"""Fermionic operators (OpenFermion ``FermionOperator``), their one- and two-body coefficients and exact energies.

Spin orbitals are labeled interleaved: ``2 * i`` is spatial orbital ``i`` with spin up,
``2 * i + 1`` with spin down. An operator stores its terms in ``op.terms``, a dict from tuples of
``(spin orbital, 1 for creation or 0 for annihilation)`` to coefficients.
"""

from __future__ import annotations

import itertools
import warnings

import numpy
from openfermion import (
    FermionOperator,
    get_sparse_operator,
    hermitian_conjugated,
    is_hermitian,
    jw_get_ground_state_at_particle_number,
    normal_ordered,
)
from openfermion import jordan_wigner as _jordan_wigner
from pyscf import fci
from tequila import QubitHamiltonian, TequilaException

__all__ = [
    "FermionOperator",
    "annihilation_op",
    "creation_op",
    "exact_energy",
    "hermitian_conjugated",
    "integrals_from_operator",
    "is_hermitian",
    "jordan_wigner",
    "normal_ordered",
    "number_op",
    "operator_from_integrals",
    "s2_op",
    "sm_op",
    "sp_op",
    "sz_op",
]


def creation_op(orbital: int, coefficient: float = 1.0) -> FermionOperator:
    """Return the creation operator of a spin orbital.

    Parameters
    ----------
    orbital : int
        Index of the spin orbital (``2 * i`` up, ``2 * i + 1`` down).
    coefficient : float, optional
        Prefactor of the operator. Default is 1.0.

    Returns
    -------
    FermionOperator

    Examples
    --------
    >>> hopping = sun.creation_op(0) * sun.annihilation_op(2) + sun.creation_op(2) * sun.annihilation_op(0)
    """
    return FermionOperator(((orbital, 1),), coefficient)


def annihilation_op(orbital: int, coefficient: float = 1.0) -> FermionOperator:
    """Return the annihilation operator of a spin orbital.

    Parameters
    ----------
    orbital : int
        Index of the spin orbital (``2 * i`` up, ``2 * i + 1`` down).
    coefficient : float, optional
        Prefactor of the operator. Default is 1.0.

    Returns
    -------
    FermionOperator
    """
    return FermionOperator(((orbital, 0),), coefficient)


def number_op(orbital: int) -> FermionOperator:
    """Return the number operator of a spin orbital.

    Parameters
    ----------
    orbital : int
        Index of the spin orbital (``2 * i`` up, ``2 * i + 1`` down).

    Returns
    -------
    FermionOperator
    """
    return creation_op(orbital) * annihilation_op(orbital)


def sz_op(n_orbitals: int) -> FermionOperator:
    """Return the total :math:`S_z` operator of ``n_orbitals`` spatial orbitals.

    Parameters
    ----------
    n_orbitals : int
        Number of spatial orbitals.

    Returns
    -------
    FermionOperator
    """
    sz = FermionOperator()
    for i in range(n_orbitals):
        sz += 0.5 * (number_op(2 * i) - number_op(2 * i + 1))
    return sz


def sp_op(n_orbitals: int) -> FermionOperator:
    """Return the total :math:`S_+` operator of ``n_orbitals`` spatial orbitals.

    Parameters
    ----------
    n_orbitals : int
        Number of spatial orbitals.

    Returns
    -------
    FermionOperator
    """
    sp = FermionOperator()
    for i in range(n_orbitals):
        sp += creation_op(2 * i) * annihilation_op(2 * i + 1)
    return sp


def sm_op(n_orbitals: int) -> FermionOperator:
    """Return the total :math:`S_-` operator of ``n_orbitals`` spatial orbitals.

    Parameters
    ----------
    n_orbitals : int
        Number of spatial orbitals.

    Returns
    -------
    FermionOperator
    """
    return hermitian_conjugated(sp_op(n_orbitals))


def s2_op(n_orbitals: int) -> FermionOperator:
    """Return the total :math:`S^2` operator of ``n_orbitals`` spatial orbitals.

    Parameters
    ----------
    n_orbitals : int
        Number of spatial orbitals.

    Returns
    -------
    FermionOperator
    """
    sz = sz_op(n_orbitals)
    return sm_op(n_orbitals) * sp_op(n_orbitals) + sz * (sz + 1)


def operator_from_integrals(
    constant: float, h: numpy.ndarray, g: numpy.ndarray
) -> FermionOperator:
    r"""Return the fermionic Hamiltonian with spin-independent one- and two-body coefficients.

    :math:`H = c + \sum_{pq\sigma} h_{pq} a^\dagger_{p\sigma} a_{q\sigma}
    + \frac{1}{2} \sum_{pqrs\sigma\tau} g_{pqrs} a^\dagger_{p\sigma} a^\dagger_{q\tau} a_{r\tau} a_{s\sigma}`.

    Parameters
    ----------
    constant : float
        Constant term (energy offset).
    h : numpy.ndarray
        One-body coefficients ``h[p, q]``.
    g : numpy.ndarray
        Two-body coefficients ``g[p, q, r, s]`` in OpenFermion ordering.

    Returns
    -------
    FermionOperator

    See Also
    --------
    integrals_from_operator : The inverse.

    Examples
    --------
    >>> h = numpy.array([[0.0, -1.0], [-1.0, 0.5]])  # two orbitals with hopping
    >>> g = numpy.zeros((2, 2, 2, 2))
    >>> H = sun.operators.operator_from_integrals(0.0, h, g)
    """
    H = FermionOperator((), constant)
    for (p, q), s in itertools.product(numpy.argwhere(h).tolist(), range(2)):
        H += FermionOperator(((2 * p + s, 1), (2 * q + s, 0)), h[p, q])
    for (p, q, r, t), s, u in itertools.product(
        numpy.argwhere(g).tolist(), range(2), range(2)
    ):
        if (p, s) != (q, u) and (r, u) != (t, s):  # a_i a_i vanishes
            H += FermionOperator(
                ((2 * p + s, 1), (2 * q + u, 1), (2 * r + u, 0), (2 * t + s, 0)),
                0.5 * g[p, q, r, t],
            )
    return H


def integrals_from_operator(
    hamiltonian: FermionOperator,
) -> tuple[float, numpy.ndarray, numpy.ndarray]:
    """Return the constant and the one- and two-body coefficients of a spin-adapted Hamiltonian.

    Parameters
    ----------
    hamiltonian : FermionOperator
        Hamiltonian in interleaved spin orbitals.

    Returns
    -------
    tuple of (float, numpy.ndarray, numpy.ndarray)
        Constant, one-body coefficients ``h[p, q]`` and two-body coefficients ``g[p, q, r, s]`` in
        OpenFermion ordering, as in ``operator_from_integrals``.

    Raises
    ------
    TequilaException
        If the Hamiltonian is not hermitian, not real, has terms other than a constant,
        :math:`a^\\dagger_p a_q` and :math:`a^\\dagger_p a^\\dagger_q a_r a_s`, or is not spin-adapted,
        i.e. its coefficients depend on the spin.

    See Also
    --------
    operator_from_integrals : The inverse.
    """
    if not is_hermitian(hamiltonian):
        raise TequilaException("the hamiltonian is not hermitian")
    ordered = normal_ordered(hamiltonian)
    n_orbitals = (max((i for t in ordered.terms for i, _ in t), default=0) + 2) // 2
    constant = 0.0
    one_body = numpy.zeros((2 * n_orbitals,) * 2, dtype=complex)
    two_body = numpy.zeros((2 * n_orbitals,) * 4, dtype=complex)
    for term, coefficient in ordered.terms.items():
        actions = [a for _, a in term]
        indices = tuple(i for i, _ in term)
        if not actions:
            constant = coefficient
        elif actions == [1, 0]:
            one_body[indices] = coefficient
        elif actions == [1, 1, 0, 0]:
            two_body[indices] = coefficient
        else:
            raise TequilaException(
                "the hamiltonian has terms other than constant, a^p a_q and a^p a^q a_r a_s"
            )
    if not all(
        numpy.allclose(numpy.imag(t), 0.0) for t in (constant, one_body, two_body)
    ):
        raise TequilaException("the hamiltonian has complex coefficients")
    one_body, two_body = one_body.real, two_body.real
    # normal ordering keeps one of a^p a^q a_r a_s and its index exchanges (q p, s r), which flip the sign:
    # spread it over all of them, then the up-down block holds g[p, q, r, s] / 4
    two_body = (
        two_body
        - two_body.transpose(1, 0, 2, 3)
        - two_body.transpose(0, 1, 3, 2)
        + two_body.transpose(1, 0, 3, 2)
    ) / 4
    h = one_body[::2, ::2]
    g = 4 * two_body[::2, 1::2, 1::2, ::2]
    rest = normal_ordered(
        hamiltonian - operator_from_integrals(float(constant.real), h, g)
    )
    if any(abs(c) > 1e-8 for c in rest.terms.values()):
        raise TequilaException(
            "the hamiltonian is not spin-adapted: its coefficients depend on the spin"
        )
    return float(constant.real), h, g


def jordan_wigner(operator: FermionOperator) -> QubitHamiltonian:
    """Return the qubit operator of a fermionic operator in the Jordan-Wigner encoding.

    Qubit ``k`` is spin orbital ``k`` (interleaved, ``2 * i`` up, ``2 * i + 1`` down), the same
    encoding as ``FCircuit.to_qcircuit()`` without a molecule, so the two fit together in
    ``tq.ExpectationValue``.

    Parameters
    ----------
    operator : FermionOperator
        Fermionic operator, e.g. a Hamiltonian.

    Returns
    -------
    QubitHamiltonian

    Examples
    --------
    >>> H = sun.creation_op(0) * sun.annihilation_op(2) + sun.creation_op(2) * sun.annihilation_op(0)
    >>> sun.operators.jordan_wigner(H)
    +0.5000Y(0)Z(1)Y(2)+0.5000X(0)Z(1)X(2)
    """
    return QubitHamiltonian.from_openfermion(_jordan_wigner(operator))


def exact_energy(hamiltonian: FermionOperator, n_particles: int) -> float:
    """Return the exact ground-state energy of a fermionic Hamiltonian with ``n_particles`` particles.

    Spin-adapted Hamiltonians are diagonalized in the particle-number sector with PySCF's
    Davidson solver on their one- and two-body coefficients, for any number of particles. Others
    (e.g. spin-dependent fields, complex or higher-body terms) are diagonalized as sparse matrices in
    the full Fock space, which needs memory exponential in the number of spin orbitals.

    Parameters
    ----------
    hamiltonian : FermionOperator
        Hermitian, particle-conserving Hamiltonian in interleaved spin orbitals.
    n_particles : int
        Number of particles. A particle-conserving Hamiltonian has eigenstates for every number of
        particles, so it can not be read from the operator.

    Returns
    -------
    float

    Raises
    ------
    TequilaException
        If the Hamiltonian is not hermitian or does not conserve the number of particles.

    Examples
    --------
    >>> H = sun.creation_op(0) * sun.annihilation_op(2) + sun.creation_op(2) * sun.annihilation_op(0)
    >>> round(sun.operators.exact_energy(-H, n_particles=1), 6)
    -1.0
    """
    if not is_hermitian(hamiltonian):
        raise TequilaException("the hamiltonian is not hermitian")
    if any(2 * sum(a for _, a in term) != len(term) for term in hamiltonian.terms):
        raise TequilaException(
            "the hamiltonian does not conserve the number of particles"
        )
    try:
        c, h, g = integrals_from_operator(hamiltonian)
    except TequilaException:
        # shortcut: dense in the particle-number sector, fine up to about 20 spin orbitals
        sparse = get_sparse_operator(hamiltonian)
        return float(jw_get_ground_state_at_particle_number(sparse, n_particles)[0])
    # PySCF wants g[p, s, q, r]; direct_spin1 also assumes g[p, s, q, r] = g[s, p, q, r], which models may break
    g = g.transpose(0, 3, 1, 2)
    if numpy.allclose(g, g.transpose(1, 0, 2, 3)):
        solver = fci.direct_spin1.FCI()
    else:
        solver = fci.direct_nosym.FCI()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="direct_nosym.kernel")
        energy = solver.kernel(
            h, g, len(h), n_particles, max_cycle=2000, max_space=100
        )[0]
    return float(energy + c)
