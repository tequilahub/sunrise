"""Generation of CLPO and HAO orbitals with JANPA on top of PySCF."""

from __future__ import annotations

import contextlib
import os
import tempfile
from dataclasses import dataclass
from numbers import Number

import numpy as np
from pyscf import mp, scf
from pyscf.tools import molden as pyscf_molden

from sunrise import MoleculeFromPyscf, MoleculeToPyscf
from sunrise.molecules.fermionic_base import FermionicBase
from sunrise.molecules.hybrid_base import HybridBase
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase

from .janpa_tools import clpo_molecule, hao_molecule, run_janpa


@dataclass
class __custom_mf_conteiner:
    mo_coeff: np.ndarray = None
    mo_occ: list[Number] = None
    mo_energy: list[Number] = None


def _run_janpa_pipeline(
    pfmol,
    mo_coeff,
    mo_occ,
    mo_energy,
    thres=1e-9,
    silent=True,
    custom_edges=None,
    avisar: bool = True,
):
    """Run JANPA (NPA and CLPO) on PySCF orbitals through a temporary MOLDEN file and return the AHO and CLPO coefficients (n_ao, n_orb), the graph and the aviso list. UHF orbitals (alpha and beta stacked as in PySCF) give the CLPOs of the spin-averaged density."""
    if pfmol.cart and any(pfmol.bas_angular(i) >= 2 for i in range(pfmol.nbas)):
        raise ValueError(
            "JANPA (HAO/CLPO) needs spherical basis functions, this molecule has cartesian d (or higher) functions. "
            "Use a molecule with spherical ones (e.g. pyscf cart=False), MRA molecules run it on a spherical copy"
        )
    with tempfile.TemporaryDirectory() as tmpdir, open(os.devnull, "w") as devnull:
        molden_in = os.path.join(tmpdir, "temp.molden")
        ctx = (
            contextlib.redirect_stdout(devnull) if silent else contextlib.nullcontext()
        )

        with ctx:
            # UHF orbitals are written as alpha then beta MOs; JANPA builds the CLPOs from their total density
            spins = [(mo_coeff, mo_occ, mo_energy)]
            if np.ndim(mo_coeff) == 3:
                spins = zip(mo_coeff, mo_occ, mo_energy)
            with open(molden_in, "w") as f:
                pyscf_molden.header(pfmol, f)
                for (coeff, occ, ene), label in zip(spins, ("Alpha", "Beta")):
                    pyscf_molden.orbital_coeff(
                        pfmol, f, coeff, spin=label, occ=occ, ene=ene
                    )
            aho_to_ao, clpo_to_ao, graph, aviso, hao_graph = run_janpa(
                molden_in, thres, custom_edges, avisar
            )

    # janpa keeps the MOLDEN AO order of the file, which differs from the pyscf one for d, f and g shells:
    # MOLDEN position k holds the pyscf AO ao_order[k]
    ao_order = np.argsort(pyscf_molden.order_ao_index(pfmol))
    return aho_to_ao[ao_order], clpo_to_ao[ao_order], graph, aviso, hao_graph


def generate_CLPO_molecule_edges_pyscf(
    mol: QuantumChemistryBase,
    atom_edges: list[tuple[int]] | None = None,
    thres: Number = 1.0e-12,
    silent: bool = True,
    use_active: bool = True,
    return_aviso: bool = False,
    use_mp2: bool = False,
    spin_average: bool = False,
    **kwargs,
) -> tuple[QuantumChemistryBase, list]:
    """Generate a molecule with CLPO orbitals and the corresponding graph edges via PySCF.

    CLPOs (Chemist's Localized Property-optimized Orbitals) are built with JANPA from a natural population analysis; they
    are bonds, lone pairs and their antibonding partners, and define the graph used by SPA.

    Parameters
    ----------
    mol : QuantumChemistryBase
        Any sunrise molecule.
    atom_edges : list of tuple of int, optional
        Bonds imposed on the CLPOs, given as 0-based atom indices, e.g. ``[(0, 3), (1, 2)]``
        for linear H4 (repeat a pair for a double bond). The bonds
        between the other atom pairs are found automatically from the Hartree-Fock density
        (MP2 with ``use_mp2``).
    thres : float
        Convergence threshold of the JANPA hybrid-orbital optimization.
    silent : bool
        If True, suppress the JANPA output.
    use_active : bool
        If True, keep the active space of ``mol`` (the CLPOs are rotated into it). Otherwise
        all orbitals are replaced by the orthogonalized CLPOs.
    return_aviso : bool
        If True, also return the orbitals that do not have the expected double occupancy
        (the same information as the emitted warnings).
    use_mp2 : bool
        If True, use the MP2 density to initialize JANPA, otherwise the Hartree-Fock one.
    spin_average : bool
        Only for UHF orbitals given with ``pyscf_object`` or ``mo_coeff`` (alpha and beta stacked
        as in PySCF): if True, build one set of CLPOs from the spin-averaged density. Default is False,
        which raises for UHF orbitals.
    **kwargs
        ``edges`` is the former name of ``atom_edges`` and is still accepted.
        ``pyscf_object`` (a PySCF mean-field object) or the three of ``mo_coeff``, ``mo_occ``
        and ``mo_energy`` replace the internal PySCF Hartree-Fock run. The result is then
        the responsibility of the user, JANPA only considers HF or MP2 references.
        With ``use_active``, ``frozen``, ``core``, ``active`` and ``unfreeze`` are passed
        on to the orbital transformation, see ``sunrise.orbital_transformations.transform``.

    Returns
    -------
    mol : QuantumChemistryBase
        Molecule with CLPO orbitals.
    edges : list of tuple of int
        Graph edges (pairs of orbital indices in the active space, or single indices for
        lone pairs), ready for SPA.
    aviso : list of tuple, optional
        Only if ``return_aviso`` is True. See Notes.

    Raises
    ------
    TypeError
        If both ``atom_edges`` and ``edges`` are given.
    NotImplementedError
        If the orbitals are UHF and ``spin_average`` is False.

    Notes
    -----
    Each aviso entry is ``(mo_type, orb_idx, occupation)``. It lists the orbitals that do not have
    the expected double occupancy: ``mo_type`` 1 is a lone pair with occupation between 0.5
    and 1.5, 2 a bonding/antibonding pair whose summed occupation is below 1.7, with ``orb_idx``
    the tuple ``(idx, idx + 1)``.
    With ``use_active``, ``orb_idx`` is the active-space index (None if the orbital ended up in
    the frozen core), otherwise the index in the full CLPO list.
    """

    legacy_edges = kwargs.pop("edges", None)  # former name of atom_edges
    if legacy_edges is not None:
        if atom_edges is not None:
            raise TypeError("pass atom_edges or edges, not both")
        atom_edges = legacy_edges

    pfmol = MoleculeToPyscf(mol)
    if "pyscf_object" in kwargs:
        mf = kwargs.pop("pyscf_object")
    elif "mo_coeff" in kwargs and "mo_occ" in kwargs and "mo_energy" in kwargs:
        mf = __custom_mf_conteiner(
            kwargs["mo_coeff"], kwargs["mo_occ"], kwargs["mo_energy"]
        )
        kwargs.pop("mo_coeff")
        kwargs.pop("mo_occ")
        kwargs.pop("mo_energy")
    else:
        mf = scf.RHF(pfmol).run()
        if use_mp2:
            fr = [2 for _ in range(mol.parameters.get_number_of_core_electrons() // 2)]
            rdm1 = mp.MP2(mf).run().make_rdm1()
            mf = __custom_mf_conteiner(
                mf.mo_coeff, fr + np.diag(rdm1).tolist(), mf.mo_energy
            )
    unrestricted = np.ndim(mf.mo_coeff) == 3
    if unrestricted and not spin_average:
        raise NotImplementedError(
            "UHF orbitals give separate alpha and beta CLPOs, which a sunrise molecule cannot hold; "
            "pass spin_average=True to build the CLPOs from the spin-averaged density"
        )
    # the CLPOs come in the AOs of pfmol. Other backends (e.g. psi4) order and orient their AOs differently, then the
    # molecule is built again on the pyscf AOs, keeping its active space
    s = mol.integral_manager.overlap_integrals
    if s.shape != (pfmol.nao, pfmol.nao) or not np.allclose(
        s, pfmol.intor("int1e_ovlp")
    ):
        # UHF orbitals: the molecule keeps its own RHF orbitals, the CLPOs come from the UHF density
        mol = MoleculeFromPyscf(
            pfmol,
            mo_coeff=None if unrestricted else mf.mo_coeff,
            transformation=mol.transformation,
            active_orbitals=[o.idx_total for o in mol.integral_manager.active_orbitals],
            nature="fermionic"
            if isinstance(mol, FermionicBase)
            else "hybrid"
            if isinstance(mol, HybridBase)
            else "qubit",
        )
    # atom_edges are bonds imposed on the CLPOs between 0-based atoms, e.g. [(1, 2), (1, 2)] for a double bond between atoms 1
    # and 2; the bonds between the other atom pairs are found automatically. Atoms do not depend on the active space,
    # so they are passed as given. Cast to native int to avoid np.int64 string representation issues
    custom_edges = None
    if atom_edges is not None:
        custom_edges = [tuple([int(e) for e in edge]) for edge in atom_edges]

    # clpo_to_ao is now (n_ao, n_clpo) after the transpose fix in _run_janpa_pipeline
    _, clpo_to_ao_full, graph_full, aviso, _ = _run_janpa_pipeline(
        pfmol,
        mf.mo_coeff,
        mf.mo_occ,
        mf.mo_energy,
        thres=thres,
        silent=silent,
        custom_edges=custom_edges,
        avisar=not use_active,
    )

    return clpo_molecule(
        mol, clpo_to_ao_full, graph_full, aviso, use_active, return_aviso, **kwargs
    )


def generate_HAO_molecule_pyscf(
    mol: QuantumChemistryBase,
    thres: Number = 1.0e-9,
    silent: bool = True,
    use_active: bool = True,
    ret2act: bool = False,
    use_mp2: bool = False,
    return_edges: bool = False,
    spin_average: bool = False,
    **kwargs,
) -> QuantumChemistryBase:
    """Generate a molecule with HAO (hybrid atomic orbital) orbitals via PySCF.

    HAOs are the atom-centered hybrids that JANPA builds before combining them into CLPOs.

    Parameters
    ----------
    mol : QuantumChemistryBase
        Any sunrise molecule.
    thres : float
        Convergence threshold of the JANPA hybrid-orbital optimization.
    silent : bool
        If True, suppress the JANPA output.
    use_active : bool
        If True, keep the active space of ``mol``. Otherwise all orbitals are replaced by the
        orthogonalized HAOs.
    ret2act : bool
        If True and ``use_active`` is True, also return the dictionary mapping the HAO index
        in the full list to its index after the active-space transformation.
    use_mp2 : bool
        If True, use the MP2 density to initialize JANPA, otherwise the Hartree-Fock one.
    return_edges : bool
        If True, also return the edges of the CLPO graph on the HAOs (SPA format): ``(hybrid, H)``
        for each bond and ``(hybrid,)`` for each lone pair. With ``use_active`` the indices are
        those of the active space, otherwise those of the full HAO list.
    spin_average : bool
        Only for UHF orbitals given with ``pyscf_object`` or ``mo_coeff`` (alpha and beta stacked
        as in PySCF): if True, build one set of HAOs from the spin-averaged density. Default is False,
        which raises for UHF orbitals.
    **kwargs
        ``pyscf_object`` (a PySCF mean-field object) or the three of ``mo_coeff``, ``mo_occ``
        and ``mo_energy`` replace the internal PySCF Hartree-Fock run. The result is then
        the responsibility of the user, JANPA only considers HF or MP2 references.
        With ``use_active``, ``frozen``, ``core``, ``active`` and ``unfreeze`` are passed
        on to the orbital transformation, see ``sunrise.orbital_transformations.transform``.

    Returns
    -------
    mol : QuantumChemistryBase
        Molecule with HAO orbitals.
    to_active : dict of int to int, optional
        Only if ``ret2act`` and ``use_active`` are True.
    edges : list of tuple of int, optional
        Only if ``return_edges`` is True.

    Raises
    ------
    NotImplementedError
        If the orbitals are UHF and ``spin_average`` is False.
    """

    pfmol = MoleculeToPyscf(mol)
    if "pyscf_object" in kwargs:
        mf = kwargs.pop("pyscf_object")
    elif "mo_coeff" in kwargs and "mo_occ" in kwargs and "mo_energy" in kwargs:
        mf = __custom_mf_conteiner(
            mo_coeff=kwargs["mo_coeff"],
            mo_occ=kwargs["mo_occ"],
            mo_energy=kwargs["mo_energy"],
        )
        kwargs.pop("mo_coeff")
        kwargs.pop("mo_occ")
        kwargs.pop("mo_energy")
    else:
        mf = scf.RHF(pfmol).run()
        if use_mp2:
            fr = [2 for _ in range(mol.parameters.get_number_of_core_electrons() // 2)]
            rdm1 = mp.MP2(mf).run().make_rdm1()
            mf = __custom_mf_conteiner(
                mo_coeff=mf.mo_coeff,
                mo_occ=fr + np.diag(rdm1).tolist(),
                mo_energy=mf.mo_energy,
            )
    unrestricted = np.ndim(mf.mo_coeff) == 3
    if unrestricted and not spin_average:
        raise NotImplementedError(
            "UHF orbitals give separate alpha and beta HAOs, which a sunrise molecule cannot hold; "
            "pass spin_average=True to build the HAOs from the spin-averaged density"
        )
    # the HAOs come in the AOs of pfmol. Other backends (e.g. psi4) order and orient their AOs differently, then the
    # molecule is built again on the pyscf AOs, keeping its active space
    s = mol.integral_manager.overlap_integrals
    if s.shape != (pfmol.nao, pfmol.nao) or not np.allclose(
        s, pfmol.intor("int1e_ovlp")
    ):
        # UHF orbitals: the molecule keeps its own RHF orbitals, the CLPOs come from the UHF density
        mol = MoleculeFromPyscf(
            pfmol,
            mo_coeff=None if unrestricted else mf.mo_coeff,
            transformation=mol.transformation,
            active_orbitals=[o.idx_total for o in mol.integral_manager.active_orbitals],
            nature="fermionic"
            if isinstance(mol, FermionicBase)
            else "hybrid"
            if isinstance(mol, HybridBase)
            else "qubit",
        )

    # aho_to_ao_full is now (n_ao, n_hyb) after the transpose fix in _run_janpa_pipeline
    # aviso indexes the CLPOs, not the HAOs returned here, so it is warned and returned in full CLPO indices
    aho_to_ao_full, _, _, _, hao_edges = _run_janpa_pipeline(
        pfmol,
        mf.mo_coeff,
        mf.mo_occ,
        mf.mo_energy,
        thres=thres,
        silent=silent,
        avisar=True,
    )

    return hao_molecule(
        mol, aho_to_ao_full, hao_edges, use_active, ret2act, return_edges, **kwargs
    )


def generate_HAO_molecule_edges_pyscf(
    mol: QuantumChemistryBase,
    thres: Number = 1.0e-9,
    silent: bool = True,
    use_active: bool = True,
    ret2act: bool = False,
    use_mp2: bool = False,
    **kwargs,
) -> tuple[QuantumChemistryBase, list]:
    """Generate a molecule with HAO orbitals and the SPA edges on the HAOs via PySCF.

    Same as ``generate_HAO_molecule_pyscf`` with ``return_edges=True``: JANPA runs only once.

    Returns
    -------
    mol : QuantumChemistryBase
        Molecule with HAO orbitals.
    to_active : dict of int to int, optional
        Only if ``ret2act`` and ``use_active`` are True.
    edges : list of tuple of int
        SPA edges on the HAOs.
    """
    return generate_HAO_molecule_pyscf(
        mol, thres, silent, use_active, ret2act, use_mp2, return_edges=True, **kwargs
    )


def generate_CLPO_molecule_pyscf(
    mol: QuantumChemistryBase,
    atom_edges: list | None = None,
    thres: Number = 1.0e-12,
    silent: bool = True,
    use_active: bool = True,
    return_aviso: bool = False,
    use_mp2: bool = False,
    spin_average: bool = False,
    **kwargs,
) -> QuantumChemistryBase:
    """Generate a molecule with CLPO orbitals via PySCF.

    Same as ``generate_CLPO_molecule_edges`` but the graph edges are not returned.

    Parameters
    ----------
    mol : QuantumChemistryBase
        Any sunrise molecule.
    atom_edges : list of tuple of int, optional
        Bonds imposed on the CLPOs, given as 0-based atom indices, e.g. ``[(0, 3), (1, 2)]``
        for linear H4 (repeat a pair for a double bond). The bonds
        between the other atom pairs are found automatically from the Hartree-Fock density
        (MP2 with ``use_mp2``).
    thres : float
        Convergence threshold of the JANPA hybrid-orbital optimization.
    silent : bool
        If True, suppress the JANPA output.
    use_active : bool
        If True, keep the active space of ``mol`` (the CLPOs are rotated into it). Otherwise
        all orbitals are replaced by the orthogonalized CLPOs.
    return_aviso : bool
        If True, also return the orbitals that do not have the expected double occupancy
        (the same information as the emitted warnings).
    use_mp2 : bool
        If True, use the MP2 density to initialize JANPA, otherwise the Hartree-Fock one.
    spin_average : bool
        Only for UHF orbitals given with ``pyscf_object`` or ``mo_coeff`` (alpha and beta stacked
        as in PySCF): if True, build one set of CLPOs from the spin-averaged density. Default is False,
        which raises for UHF orbitals.
    **kwargs
        ``edges`` is the former name of ``atom_edges`` and is still accepted.
        ``pyscf_object`` (a PySCF mean-field object) or the three of ``mo_coeff``, ``mo_occ``
        and ``mo_energy`` replace the internal PySCF Hartree-Fock run. The result is then
        the responsibility of the user, JANPA only considers HF or MP2 references.
        With ``use_active``, ``frozen``, ``core``, ``active`` and ``unfreeze`` are passed
        on to the orbital transformation, see ``sunrise.orbital_transformations.transform``.

    Returns
    -------
    mol : QuantumChemistryBase
        Molecule with CLPO orbitals.
    aviso : list of tuple, optional
        Only if ``return_aviso`` is True. See Notes.

    Raises
    ------
    TypeError
        If both ``atom_edges`` and ``edges`` are given.
    NotImplementedError
        If the orbitals are UHF and ``spin_average`` is False.

    Notes
    -----
    Each aviso entry is ``(mo_type, orb_idx, occupation)``. It lists the orbitals that do not have
    the expected double occupancy: ``mo_type`` 1 is a lone pair with occupation between 0.5
    and 1.5, 2 a bonding/antibonding pair whose summed occupation is below 1.7, with ``orb_idx``
    the tuple ``(idx, idx + 1)``.
    With ``use_active``, ``orb_idx`` is the active-space index (None if the orbital ended up in
    the frozen core), otherwise the index in the full CLPO list.
    """
    if return_aviso:
        mol_out, _, aviso = generate_CLPO_molecule_edges_pyscf(
            mol,
            atom_edges,
            thres,
            silent,
            use_active,
            return_aviso,
            use_mp2,
            spin_average,
            **kwargs,
        )
        return mol_out, aviso
    else:
        mol_out, _ = generate_CLPO_molecule_edges_pyscf(
            mol,
            atom_edges,
            thres,
            silent,
            use_active,
            return_aviso,
            use_mp2,
            spin_average,
            **kwargs,
        )
        return mol_out
