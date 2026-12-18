"""Generation of CLPO and HAO orbitals with JANPA from the MOLDEN file of NWChem."""

from __future__ import annotations

import contextlib
import os
import tempfile
from numbers import Number

import numpy as np
from janpa.io.molden import MoldenFile
from tequila import TequilaException

from sunrise.molecules.qubit_base.chemistry_tools import CholeskyTensor
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase

from .janpa_tools import clpo_molecule, hao_molecule, run_janpa


def _mp2_occupations(mol: QuantumChemistryBase, molden_file: MoldenFile) -> np.ndarray:
    """Return the diagonal of the (unrelaxed, all electron) MP2 density matrix in the Hartree-Fock orbitals of ``molden_file``."""
    mol.is_closed_shell(verify=True)  # pairs of electrons
    manager = mol.integral_manager
    c = molden_file.get_mo_coef_matrix().T
    e = np.array([mo.energy for mo in molden_file.mos])
    n = mol.parameters.total_n_electrons // 2
    g = manager.two_body_integrals
    if isinstance(g, CholeskyTensor):
        g = g.to_dense()
    g = g.reorder(to="chem").elems
    iajb = np.einsum(
        "pqrs, pi, qa, rj, sb -> iajb",
        g,
        *[c[:, :n], c[:, n:]] * 2,
        optimize=True,
    )
    ov = e[:n, None] - e[None, n:]
    t = iajb / (ov[:, :, None, None] + ov[None, None])
    weight = 2 * t * (2 * t - t.transpose(0, 3, 2, 1))
    return np.concatenate([2 - weight.sum((1, 2, 3)), weight.sum((0, 2, 3))])


def _run_janpa_pipeline(
    mol,
    use_mp2: bool = False,
    thres: Number = 1e-9,
    silent: bool = True,
    custom_edges=None,
    avisar: bool = True,
):
    """Run JANPA on the Hartree-Fock orbitals of NWChem, see ``run_janpa``. The AOs of ``mol`` are in the order of the MOLDEN file."""
    if getattr(mol, "molden", None) is None:
        raise TequilaException(
            "backend='nwchem' needs a molecule whose orbitals were computed by NWChem"
        )
    with tempfile.TemporaryDirectory() as tmpdir, open(os.devnull, "w") as devnull:
        molden = os.path.join(tmpdir, "temp.molden")
        with open(molden, "w") as f:
            f.write(mol.molden)
        if use_mp2:
            molden_file = MoldenFile.load(molden)
            for mo, occ in zip(molden_file.mos, _mp2_occupations(mol, molden_file)):
                mo.occupancy = occ
            molden_file.save(molden)
        with (
            contextlib.redirect_stdout(devnull) if silent else contextlib.nullcontext()
        ):
            return run_janpa(molden, thres, custom_edges, avisar)


def generate_CLPO_molecule_edges_nwchem(
    mol: QuantumChemistryBase,
    atom_edges: list[tuple[int]] | None = None,
    thres: Number = 1.0e-12,
    silent: bool = True,
    use_active: bool = True,
    return_aviso: bool = False,
    use_mp2: bool = False,
    **kwargs,
) -> tuple[QuantumChemistryBase, list]:
    """Generate an NWChem molecule with CLPO orbitals and the corresponding graph edges.

    The parameters and returns are the ones of ``generate_CLPO_molecule_edges``. JANPA reads the MOLDEN file of the
    Hartree-Fock calculation of ``mol``, NWChem does not run again.

    Raises
    ------
    TypeError
        If both ``atom_edges`` and ``edges`` are given.
    TequilaException
        If the orbitals of ``mol`` were not computed by NWChem.
    """
    legacy_edges = kwargs.pop("edges", None)  # former name of atom_edges
    if legacy_edges is not None:
        if atom_edges is not None:
            raise TypeError("pass atom_edges or edges, not both")
        atom_edges = legacy_edges
    custom_edges = None
    if atom_edges is not None:
        custom_edges = [tuple([int(e) for e in edge]) for edge in atom_edges]

    _, clpo_to_ao, graph, aviso, _ = _run_janpa_pipeline(
        mol, use_mp2, thres, silent, custom_edges, avisar=not use_active
    )
    return clpo_molecule(
        mol, clpo_to_ao, graph, aviso, use_active, return_aviso, **kwargs
    )


def generate_CLPO_molecule_nwchem(*args, **kwargs) -> QuantumChemistryBase:
    """Generate an NWChem molecule with CLPO orbitals.

    Same as ``generate_CLPO_molecule_edges_nwchem`` but the graph edges are not returned.
    """
    mol, _, *aviso = generate_CLPO_molecule_edges_nwchem(*args, **kwargs)
    return (mol, *aviso) if aviso else mol


def generate_HAO_molecule_nwchem(
    mol: QuantumChemistryBase,
    thres: Number = 1.0e-9,
    silent: bool = True,
    use_active: bool = True,
    ret2act: bool = False,
    use_mp2: bool = False,
    return_edges: bool = False,
    **kwargs,
) -> QuantumChemistryBase:
    """Generate an NWChem molecule with HAO (hybrid atomic orbital) orbitals.

    The parameters and returns are the ones of ``generate_HAO_molecule``, and with ``return_edges`` the ones of
    ``generate_HAO_molecule_edges``. JANPA reads the MOLDEN file of the Hartree-Fock calculation of ``mol``.

    Raises
    ------
    TequilaException
        If the orbitals of ``mol`` were not computed by NWChem.
    """
    aho_to_ao, _, _, _, hao_edges = _run_janpa_pipeline(mol, use_mp2, thres, silent)
    return hao_molecule(
        mol, aho_to_ao, hao_edges, use_active, ret2act, return_edges, **kwargs
    )


def generate_HAO_molecule_edges_nwchem(
    *args, **kwargs
) -> tuple[QuantumChemistryBase, list]:
    """Generate an NWChem molecule with HAO orbitals and the SPA edges on the HAOs.

    Same as ``generate_HAO_molecule_nwchem`` with ``return_edges=True``: JANPA runs only once.
    """
    return generate_HAO_molecule_nwchem(*args, return_edges=True, **kwargs)
