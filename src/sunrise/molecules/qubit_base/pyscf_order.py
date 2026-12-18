"""Orbital coefficients of any backend in the atomic orbital (AO) order of PySCF, for the functions that use PySCF."""

from __future__ import annotations

import warnings

import numpy
from tequila import TequilaWarning


def orbital_coefficients_for_pyscf(molecule, pyscf_mol) -> numpy.ndarray:
    """Return the orbital coefficients of ``molecule`` with the AOs in the order of ``pyscf_mol``.

    The backends order the shells of an atom and the functions of a shell differently. The order is found by
    comparing the overlap and one-body integrals, as transformed molecules do not keep the one of their backend.
    If it is not found (e.g. Psi4 turned the molecule, or another basis set) the coefficients are returned
    unchanged, with a warning.

    Parameters
    ----------
    molecule : QuantumChemistryBase
        Any sunrise molecule.
    pyscf_mol : pyscf.gto.Mole
        PySCF molecule with the same geometry and basis set.

    Returns
    -------
    numpy.ndarray
        Orbital coefficients, the rows are the AOs of ``pyscf_mol``.
    """
    manager = molecule.integral_manager
    coefficients = numpy.asarray(manager.orbital_coefficients)
    order = _find_order(
        (manager.overlap_integrals, manager.one_body_integrals),
        (
            pyscf_mol.intor("int1e_ovlp"),
            pyscf_mol.intor("int1e_kin") + pyscf_mol.intor("int1e_nuc"),
        ),
        pyscf_mol,
        manager._basis_convention,
    )
    if order is None:
        warnings.warn(
            "the atomic orbitals of this molecule are not the ones of PySCF (other orientation or basis set), "
            "its orbitals will be wrong",
            TequilaWarning,
        )
        return coefficients
    return coefficients[numpy.argsort(order)]


def _shell_size(l: int, cart: bool) -> int:
    return (l + 1) * (l + 2) // 2 if cart else 2 * l + 1


def _find_order(integrals, reference, pyscf_mol, convention) -> list[int] | None:
    """Return the PySCF AO of each AO, found shell by shell, or None."""
    if any(a.shape != b.shape for a, b in zip(integrals, reference)):
        return None
    order = []
    for atom in range(pyscf_mol.natm):
        # (angular momentum, first AO), general contractions are several shells
        shells = [
            (pyscf_mol.bas_angular(b), start)
            for b in pyscf_mol.atom_shell_ids(atom)
            for start in range(
                pyscf_mol.ao_loc[b],
                pyscf_mol.ao_loc[b + 1],
                _shell_size(pyscf_mol.bas_angular(b), pyscf_mol.cart),
            )
        ]
        while shells:
            # the shells of equal angular momentum have the same order in all backends
            for shell in {l: (l, start) for l, start in reversed(shells)}.values():
                l, start = shell
                # p: x, y, z or (psi4) z, x, y; others: -l, ..., l or (psi4, MOLDEN) 0, 1, -1, 2, -2, ...
                m = [l] + [l + s * k for k in range(1, l + 1) for s in (1, -1)]
                orders = [range(2 * l + 1), (2, 0, 1) if l == 1 else m]
                if pyscf_mol.cart and l > 1:
                    # cartesian: xx, xy, xz, yy, yz, zz, ... in all backends
                    orders = [range(_shell_size(l, True))]
                # the integrals of a single atom fit both, take the one of its backend
                if convention == "psi4" or (convention == "nwchem" and l > 1):
                    orders.reverse()
                for functions in orders:
                    trial = order + [start + i for i in functions]
                    new = slice(len(order), len(trial))
                    if all(
                        numpy.allclose(
                            a[new, : len(trial)],
                            b[numpy.ix_(trial[new], trial)],
                            rtol=1e-5,
                            atol=1e-5,
                        )
                        for a, b in zip(integrals, reference)
                    ):
                        break
                else:
                    continue
                break
            else:
                return None
            order = trial
            shells.remove(shell)
    return order
