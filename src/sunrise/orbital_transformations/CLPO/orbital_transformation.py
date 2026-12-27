"""Entry points to generate CLPO and HAO orbitals with JANPA, dispatching to the PySCF, Psi4 or
NWChem implementation.

References
----------
T. Y. Nikolaienko and L. A. Bulavin, Int. J. Quantum Chem. 119, e25798 (2019), doi:10.1002/qua.25798.
T. Y. Nikolaienko, L. A. Bulavin and D. M. Hovorun, Comput. Theor. Chem. 1050, 15 (2014), doi:10.1016/j.comptc.2014.10.002.
"""

from __future__ import annotations

from numbers import Number

from sunrise.molecules.qubit_base import INSTALLED_QCHEMISTRY_BACKENDS
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase

try:
    from .pyscf_janpa_interface import (
        generate_CLPO_molecule_edges_pyscf,
        generate_CLPO_molecule_pyscf,
        generate_HAO_molecule_edges_pyscf,
        generate_HAO_molecule_pyscf,
    )
except ImportError:
    pass

try:
    from .psi4_janpa_interface import (
        generate_CLPO_molecule_edges_psi4,
        generate_CLPO_molecule_psi4,
        generate_HAO_molecule_edges_psi4,
        generate_HAO_molecule_psi4,
    )
except ImportError:
    pass

try:
    from .nwchem_janpa_interface import (
        generate_CLPO_molecule_edges_nwchem,
        generate_CLPO_molecule_nwchem,
        generate_HAO_molecule_edges_nwchem,
        generate_HAO_molecule_nwchem,
    )
except ImportError:
    pass

HAS_PYSCF = "pyscf" in INSTALLED_QCHEMISTRY_BACKENDS
HAS_PSI4 = "psi4" in INSTALLED_QCHEMISTRY_BACKENDS


def generate_CLPO_molecule_edges(
    mol: QuantumChemistryBase,
    atom_edges: list[tuple[int]] | None = None,
    thres: Number = 1.0e-12,
    silent: bool = True,
    use_active: bool = True,
    return_aviso: bool = False,
    use_mp2: bool = False,
    backend: str | None = None,
    **kwargs,
) -> tuple[QuantumChemistryBase, list]:
    r"""Generate a molecule with CLPO orbitals and the corresponding graph edges.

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
        If True, use MP2 to initialize JANPA, otherwise Hartree-Fock.
    backend : {"pyscf", "psi4", "nwchem"}, optional
        Chemistry backend for the HF/MP2 calculation and the MOLDEN file. "nwchem" is only for NWChem
        molecules and their default, the others are guessed from the basis convention of the molecule, its type, the kwargs or the installed backends.
    **kwargs
        ``edges`` is the former name of ``atom_edges`` and is still accepted.
        Passed to the backend. PySCF: ``pyscf_object`` or ``mo_coeff`` + ``mo_occ`` + ``mo_energy``
        replace the internal Hartree-Fock run, the result is then the responsibility of the user
        (JANPA only considers HF or MP2 references). Psi4: a Psi4 wavefunction passed as ``wfn``
        replaces the internal Hartree-Fock run; with ``use_mp2``, MP2 runs on top of it.
        ``spin_average``: True builds the orbitals of UHF ``pyscf_object`` or ``mo_coeff`` (PySCF), or of
        a UHF Psi4 wavefunction, from the spin-averaged density; False (default) raises for UHF orbitals.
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

    See Also
    --------
    generate_CLPO_molecule : Only the molecule, without edges.
    generate_HAO_molecule : Hybrid atomic orbitals, the building blocks of the CLPOs.

    Notes
    -----
    Each aviso entry is ``(mo_type, orb_idx, occupation)``. It lists the orbitals that do not have
    the expected double occupancy: ``mo_type`` 1 is a lone pair with occupation between 0.5
    and 1.5, 2 a bonding/antibonding pair whose summed occupation is below 1.7, with ``orb_idx``
    the tuple ``(idx, idx + 1)``.
    With ``use_active``, ``orb_idx`` is the active-space index (None if the orbital ended up in
    the frozen core), otherwise the index in the full CLPO list.

    Examples
    --------
    >>> mol = sun.Molecule(geometry="N 0 0 0\nN 0 0 1.1", basis_set="sto-3g")
    >>> mol, edges = sun.CLPO.generate_CLPO_molecule_edges(mol, silent=True)
    >>> U = mol.make_ansatz("HCB-SPA", edges=edges)
    """
    if backend is None:
        backend = __pick_chem_backend(mol, **kwargs)

    if backend.lower() == "psi4":
        return generate_CLPO_molecule_edges_psi4(
            mol=mol,
            atom_edges=atom_edges,
            thres=thres,
            silent=silent,
            use_active=use_active,
            return_aviso=return_aviso,
            use_mp2=use_mp2,
            **kwargs,
        )
    elif backend.lower() == "nwchem":
        return generate_CLPO_molecule_edges_nwchem(
            mol=mol,
            atom_edges=atom_edges,
            thres=thres,
            silent=silent,
            use_active=use_active,
            return_aviso=return_aviso,
            use_mp2=use_mp2,
            **kwargs,
        )
    else:
        return generate_CLPO_molecule_edges_pyscf(
            mol=mol,
            atom_edges=atom_edges,
            thres=thres,
            silent=silent,
            use_active=use_active,
            return_aviso=return_aviso,
            use_mp2=use_mp2,
            **kwargs,
        )


def generate_HAO_molecule(
    mol: QuantumChemistryBase,
    thres: Number = 1.0e-9,
    silent: bool = True,
    use_active: bool = True,
    ret2act: bool = False,
    use_mp2: bool = False,
    backend: str | None = None,
    **kwargs,
) -> QuantumChemistryBase:
    """Generate a molecule with HAO (hybrid atomic orbital) orbitals.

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
        If True, use MP2 to initialize JANPA, otherwise Hartree-Fock.
    backend : {"pyscf", "psi4", "nwchem"}, optional
        Chemistry backend for the HF/MP2 calculation and the MOLDEN file. "nwchem" is only for NWChem
        molecules and their default, for the others it is "pyscf".
    **kwargs
        Passed to the backend. PySCF: ``pyscf_object`` or ``mo_coeff`` + ``mo_occ`` + ``mo_energy``
        replace the internal Hartree-Fock run, the result is then the responsibility of the user
        (JANPA only considers HF or MP2 references). Psi4: a Psi4 wavefunction passed as ``wfn``
        replaces the internal Hartree-Fock run; with ``use_mp2``, MP2 runs on top of it.
        ``spin_average``: True builds the orbitals of UHF ``pyscf_object`` or ``mo_coeff`` (PySCF), or of
        a UHF Psi4 wavefunction, from the spin-averaged density; False (default) raises for UHF orbitals.
        With ``use_active``, ``frozen``, ``core``, ``active`` and ``unfreeze`` are passed
        on to the orbital transformation, see ``sunrise.orbital_transformations.transform``.

    Returns
    -------
    mol : QuantumChemistryBase
        Molecule with HAO orbitals.
    to_active : dict of int to int, optional
        Only if ``ret2act`` and ``use_active`` are True.

    See Also
    --------
    generate_CLPO_molecule : Chemist's Localized Property-optimized Orbitals built from the HAOs.
    generate_CLPO_molecule_edges : CLPOs together with their SPA edges.

    Examples
    --------
    >>> mol = sun.CLPO.generate_HAO_molecule(mol, silent=True)
    """
    if backend is None:
        backend = "nwchem" if __use_nwchem(mol, **kwargs) else "pyscf"
    if backend.lower() == "psi4":
        return generate_HAO_molecule_psi4(
            mol=mol,
            thres=thres,
            silent=silent,
            use_active=use_active,
            ret2act=ret2act,
            use_mp2=use_mp2,
            **kwargs,
        )
    elif backend.lower() == "nwchem":
        return generate_HAO_molecule_nwchem(
            mol=mol,
            thres=thres,
            silent=silent,
            use_active=use_active,
            ret2act=ret2act,
            use_mp2=use_mp2,
            **kwargs,
        )
    else:
        return generate_HAO_molecule_pyscf(
            mol=mol,
            thres=thres,
            silent=silent,
            use_active=use_active,
            ret2act=ret2act,
            use_mp2=use_mp2,
            **kwargs,
        )


def generate_HAO_molecule_edges(
    mol: QuantumChemistryBase,
    thres: Number = 1.0e-9,
    silent: bool = True,
    use_active: bool = True,
    ret2act: bool = False,
    use_mp2: bool = False,
    backend: str | None = None,
    **kwargs,
) -> tuple[QuantumChemistryBase, list]:
    """Generate a molecule with HAO orbitals together with the SPA edges on the HAOs.

    The edges are those of the CLPO graph (see ``generate_CLPO_molecule_edges``), written on the
    HAOs: ``(hybrid, H)`` for each bond and ``(hybrid,)`` for each lone pair. JANPA runs only once.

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
        If True, use MP2 to initialize JANPA, otherwise Hartree-Fock.
    backend : {"pyscf", "psi4", "nwchem"}, optional
        Chemistry backend for the HF/MP2 calculation and the MOLDEN file. "nwchem" is only for NWChem
        molecules and their default, for the others it is "pyscf".
    **kwargs
        Passed to the backend, see ``generate_HAO_molecule``.

    Returns
    -------
    mol : QuantumChemistryBase
        Molecule with HAO orbitals.
    to_active : dict of int to int, optional
        Only if ``ret2act`` and ``use_active`` are True.
    edges : list of tuple of int
        SPA edges, with active-space indices if ``use_active``, otherwise indices in the full
        HAO list.

    See Also
    --------
    generate_HAO_molecule : HAO molecule without the edges.
    generate_CLPO_molecule_edges : CLPOs together with their SPA edges.

    Examples
    --------
    >>> mol, edges = sun.CLPO.generate_HAO_molecule_edges(mol, silent=True)
    >>> U = mol.make_ansatz("SPA", edges=edges)
    """
    if backend is None:
        backend = "nwchem" if __use_nwchem(mol, **kwargs) else "pyscf"
    if backend.lower() == "psi4":
        return generate_HAO_molecule_edges_psi4(
            mol=mol,
            thres=thres,
            silent=silent,
            use_active=use_active,
            ret2act=ret2act,
            use_mp2=use_mp2,
            **kwargs,
        )
    elif backend.lower() == "nwchem":
        return generate_HAO_molecule_edges_nwchem(
            mol=mol,
            thres=thres,
            silent=silent,
            use_active=use_active,
            ret2act=ret2act,
            use_mp2=use_mp2,
            **kwargs,
        )
    else:
        return generate_HAO_molecule_edges_pyscf(
            mol=mol,
            thres=thres,
            silent=silent,
            use_active=use_active,
            ret2act=ret2act,
            use_mp2=use_mp2,
            **kwargs,
        )


def generate_CLPO_molecule(
    mol: QuantumChemistryBase,
    atom_edges: list | None = None,
    thres: Number = 1.0e-12,
    silent: bool = True,
    use_active: bool = True,
    return_aviso: bool = False,
    use_mp2: bool = False,
    backend: str | None = None,
    **kwargs,
) -> QuantumChemistryBase:
    """Generate a molecule with CLPO orbitals.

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
        If True, use MP2 to initialize JANPA, otherwise Hartree-Fock.
    backend : {"pyscf", "psi4", "nwchem"}, optional
        Chemistry backend for the HF/MP2 calculation and the MOLDEN file. "nwchem" is only for NWChem
        molecules and their default, for the others it is "pyscf".
    **kwargs
        ``edges`` is the former name of ``atom_edges`` and is still accepted.
        Passed to the backend. PySCF: ``pyscf_object`` or ``mo_coeff`` + ``mo_occ`` + ``mo_energy``
        replace the internal Hartree-Fock run, the result is then the responsibility of the user
        (JANPA only considers HF or MP2 references). Psi4: a Psi4 wavefunction passed as ``wfn``
        replaces the internal Hartree-Fock run; with ``use_mp2``, MP2 runs on top of it.
        ``spin_average``: True builds the orbitals of UHF ``pyscf_object`` or ``mo_coeff`` (PySCF), or of
        a UHF Psi4 wavefunction, from the spin-averaged density; False (default) raises for UHF orbitals.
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

    See Also
    --------
    generate_CLPO_molecule_edges : Also return the SPA edges of the CLPOs.
    generate_HAO_molecule : Hybrid atomic orbitals, the building blocks of the CLPOs.

    Notes
    -----
    Each aviso entry is ``(mo_type, orb_idx, occupation)``. It lists the orbitals that do not have
    the expected double occupancy: ``mo_type`` 1 is a lone pair with occupation between 0.5
    and 1.5, 2 a bonding/antibonding pair whose summed occupation is below 1.7, with ``orb_idx``
    the tuple ``(idx, idx + 1)``.
    With ``use_active``, ``orb_idx`` is the active-space index (None if the orbital ended up in
    the frozen core), otherwise the index in the full CLPO list.

    Examples
    --------
    >>> mol = sun.CLPO.generate_CLPO_molecule(mol)
    """
    if backend is None:
        backend = "nwchem" if __use_nwchem(mol, **kwargs) else "pyscf"
    if backend.lower() == "psi4":
        return generate_CLPO_molecule_psi4(
            mol=mol,
            atom_edges=atom_edges,
            thres=thres,
            silent=silent,
            use_active=use_active,
            return_aviso=return_aviso,
            use_mp2=use_mp2,
            **kwargs,
        )
    elif backend.lower() == "nwchem":
        return generate_CLPO_molecule_nwchem(
            mol=mol,
            atom_edges=atom_edges,
            thres=thres,
            silent=silent,
            use_active=use_active,
            return_aviso=return_aviso,
            use_mp2=use_mp2,
            **kwargs,
        )
    else:
        return generate_CLPO_molecule_pyscf(
            mol=mol,
            atom_edges=atom_edges,
            thres=thres,
            silent=silent,
            use_active=use_active,
            return_aviso=return_aviso,
            use_mp2=use_mp2,
            **kwargs,
        )


def __use_nwchem(mol: QuantumChemistryBase, **kwargs) -> bool:
    """Return whether the orbitals of ``mol`` were computed by NWChem and no PySCF ones are given instead."""
    return getattr(mol, "molden", None) is not None and not (
        "pyscf_object" in kwargs or "mo_coeff" in kwargs
    )


def __pick_chem_backend(mol: QuantumChemistryBase, **kwargs) -> str:
    """Return "nwchem" for NWChem molecules, otherwise "pyscf" or "psi4" from the installed backends, the basis convention of the
    molecule, its type or the kwargs (default "pyscf")."""
    if __use_nwchem(mol, **kwargs):
        return "nwchem"
    if not HAS_PSI4 and HAS_PYSCF:
        return "pyscf"
    if not HAS_PYSCF and HAS_PSI4:
        return "psi4"
    # kept when the orbitals are transformed (e.g. native orbitals), unlike the type
    convention = getattr(mol.integral_manager, "_basis_convention", None)
    if convention in ("pyscf", "psi4"):
        return convention
    if "psi4" in type(mol).__name__.lower():
        return "psi4"
    if "pyscf" in type(mol).__name__.lower():
        return "pyscf"
    if "pyscf_object" in kwargs or "mo_coeff" in kwargs:
        return "pyscf"
    if "wfn" in kwargs:
        return "psi4"
    return "pyscf"  # default
