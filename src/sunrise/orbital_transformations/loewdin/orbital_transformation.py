"""Native (Löwdin) orbitals: coefficients and molecules in the orthonormalized basis functions."""

from __future__ import annotations

from copy import deepcopy

import numpy

from sunrise.molecules.fermionic_base import FermionicBase
from sunrise.molecules.hybrid_base import HybridBase
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase
from sunrise.orbital_transformations.orbital_transformation import (
    get_active,
    get_core,
    orthogonalize,
    orthogonalize_active_space,
)


def get_native_coefficients(integral_manager) -> numpy.ndarray:
    """Return the coefficients of the native orbitals, the Löwdin-orthonormalized basis functions.

    Parameters
    ----------
    integral_manager : IntegralManager
        Integral manager of the molecule, which holds the overlap matrix of the basis.

    Returns
    -------
    numpy.ndarray
        Coefficient matrix :math:`S^{-1/2}`, the identity if the basis is already orthogonal.
        With fewer orbitals than basis functions, the native functions projected onto the
        orbital space, one per orbital.

    See Also
    --------
    transform_to_native_orbitals : Put these orbitals into the integral manager.
    """
    S = integral_manager.overlap_integrals
    if integral_manager.basis_is_orthogonal():
        d = numpy.eye(S.shape[0])
    else:
        # not orthogonalize(eye, S): its rounding differs at 1e-16 and flips ties in get_active
        sv, U = numpy.linalg.eigh(S)
        s = numpy.diag(numpy.asarray([1.0 / numpy.sqrt(x) for x in sv]))
        d = U.dot(s.dot(U.transpose()))
    C = integral_manager.orbital_coefficients
    if C is None or C.shape[0] == C.shape[1]:
        return d
    # fewer orbitals than basis functions (e.g. spherical orbitals on cartesian functions):
    # native functions projected onto the span of C, the n_mo most inside it, orthonormalized
    d = C @ (C.T @ S @ d)
    return orthogonalize(d[:, get_active(C, d, S, list(range(C.shape[1])))], S)


def transform_to_native_orbitals(integral_manager) -> None:
    """Replace the orbitals of an integral manager by the native orbitals, in place.

    Parameters
    ----------
    integral_manager : IntegralManager
        Integral manager to change.

    See Also
    --------
    get_native_coefficients : The coefficients that are set.
    generate_loewdin_molecule : Native orbitals for a whole molecule, with core and active space.
    """
    integral_manager.orbital_coefficients = get_native_coefficients(integral_manager)
    integral_manager._orbital_type = (
        f"orthonormalized-{integral_manager._basis_name}-basis"
    )


def generate_loewdin_molecule(
    mol: QuantumChemistryBase,
    inplace: bool = False,
    core: list | None = None,
    **kwargs,
) -> QuantumChemistryBase:
    """Generate a molecule in the native (Löwdin, orthonormalized atomic) orbital basis.

    For standard basis sets these are the orthonormalized Gaussian basis functions. This is what
    ``mol.use_native_orbitals`` calls, for qubit, hybrid and fermionic molecules. For hybrid molecules the F/B
    selection is carried over to the new orbitals, so check that it is still what you want.

    Parameters
    ----------
    mol : QuantumChemistryBase
        Any sunrise molecule.
    inplace : bool, optional
        Update ``mol`` instead of returning a new one. Default is False.
    core : list of int, optional
        Core orbitals, taken out of the active space and doubly occupied, on top of the frozen
        orbitals of the molecule. Given as indices in its active space (see ``print_basis_info``).
        The electron count is kept: a core orbital that is empty in Hartree-Fock takes the electrons
        of the highest occupied active orbital. Default is the frozen orbitals of the molecule.
    frozen : list of int, optional
        Keyword argument. Orbitals taken out of the active space, like ``core``, but occupied as in
        Hartree-Fock: occupied ones stay doubly occupied, virtual ones stay frozen but empty. If
        ``frozen`` or ``core`` is given, the active native orbitals are chosen by their smallest
        overlap with the orbitals taken out. An orbital given in both ``frozen`` and ``core`` is
        core.
    active : list of int, optional
        Keyword argument. Active orbitals, given as indices in the active space of the default
        native molecule (``use_native_orbitals()`` without ``frozen``, ``core`` and ``active``), so
        they can be picked from its ``print_basis_info`` or orbital plots. Default is all of them,
        or the orbitals with smallest overlap with ``frozen`` and ``core`` if given; with only
        ``active`` the orbitals taken out are chosen among all orbitals and occupied as in Hartree-
        Fock. Without a frozen core these are the indices of the full native basis: for H, He, H,
        ``active=[0, 1, 2]`` selects the three atomic 1s orbitals; with ``core=[0]`` and no
        ``active``, ``active=[0, 2]`` is selected, since the He 1s orbital overlaps most with the
        lowest HF orbital.
    unfreeze : list of int, optional
        Keyword argument. Frozen orbitals of the molecule, given by their index in the full orbital
        list, that join its active space before ``frozen``, ``core`` and ``active`` are applied, so
        the active- space indices count them too. Default is none.
    reference_orbitals : list of int, optional
        Keyword argument. Doubly occupied orbitals, ``N//2`` entries (N = total number of electrons).
        Sets the number of electrons in the active space.

    Returns
    -------
    QuantumChemistryBase
        Molecule in the native basis (``mol`` if ``inplace``), of the same class as ``mol``.

    See Also
    --------
    sunrise.molecules.qubit_base.qc_base.QuantumChemistryBase.use_orbitals : Pick any of the orbital bases by name.

    Examples
    --------
    >>> mol = sun.Molecule(geometry=geometry, basis_set="sto-3g")
    >>> mol = generate_loewdin_molecule(mol)
    """
    is_hybrid = isinstance(mol, HybridBase)
    is_fermionic = isinstance(mol, FermionicBase)

    c = mol.integral_manager.orbital_coefficients.copy()
    s = mol.integral_manager.overlap_integrals.copy()
    d = get_native_coefficients(mol.integral_manager)

    # unfreeze: total indices of frozen orbitals of mol that join its active space
    unfreeze = kwargs.pop("unfreeze", [])
    fixed = [i.idx_total for i in mol.integral_manager.orbitals if i.idx is None]
    assert all(i in fixed for i in unfreeze), f"unfreeze {unfreeze} not in {fixed}"
    fixed = [i for i in fixed if i not in unfreeze]
    act_tot = [
        i.idx_total for i in mol.integral_manager.orbitals if i.idx_total not in fixed
    ]
    # frozen and core: active-space indices of mol taken out of the active space, on top
    # of its frozen orbitals; core ones are doubly occupied, frozen ones as in Hartree-Fock.
    # From here on `core` holds all orbitals taken out, `occupied` the core ones.
    frozen = kwargs.pop("frozen", None)
    occupied = []
    if core is not None or frozen is not None:
        if isinstance(core, int):
            core = [core]
        # any order, repeats removed; an orbital in both frozen and core is core
        core = sorted(set(core or []))
        frozen = sorted(set(frozen or []) - set(core))
        occupied = [act_tot[i] for i in core]
        core = sorted(fixed + [act_tot[i] for i in frozen] + occupied)
    if "active" in kwargs:
        # active-space indices of the default native molecule (core and active not given)
        default_active = get_active(c, d, s, act_tot)
        active = [default_active[i] for i in sorted(set(kwargs.pop("active")))]
        if core is None:
            core = get_core(c, d, s, active)
    else:
        if core is None:
            core = fixed
        active = get_active(
            c,
            d,
            s,
            [i for i in range(len(mol.integral_manager.orbitals)) if i not in core],
        )
    assert len(active) + len(core) == len(mol.integral_manager.orbitals)
    reference_orbitals = [i.idx_total for i in mol.integral_manager.reference_orbitals]
    if occupied:
        # core orbitals empty in Hartree-Fock take their electrons from the highest active ones
        reference_orbitals = sorted(set(reference_orbitals) | set(occupied))
        extra = len(reference_orbitals) - mol.parameters.total_n_electrons // 2
        drop = [i for i in reference_orbitals if i not in core][::-1][:extra]
        reference_orbitals = [i for i in reference_orbitals if i not in drop]
        assert len(drop) == extra, "more core orbitals than electron pairs"
    if "reference_orbitals" in kwargs:
        given = kwargs.pop("reference_orbitals")
        assert len(given) == mol.parameters.total_n_electrons // 2, (
            f"Number of  provided reference_orbitals incorrect. Expected {mol.parameters.total_n_electrons // 2}, received {len(given)}"
        )
        reference_orbitals = given
    to_active = [i for i in range(len(mol.integral_manager.orbitals)) if i not in core]
    to_active = {active[i]: to_active[i] for i in range(len(active))}
    # with unfreeze the active space changes even without core, so it is rebuilt here
    if len(core) or unfreeze:
        # keep the core orbitals at their own indices (`core` is passed as
        # frozen_idx below) and only replace the active columns
        c_combined = c.copy()
        for act_idx in active:
            c_combined[:, to_active[act_idx]] = d[:, act_idx]
        # TODO: if core was picked from active (get_core) the active orbitals can be linearly dependent after projection -> non orthonormal coeff. Use the frozen complement fallback of orbital_transformations/orbital_transformation.transform
        coeff = orthogonalize_active_space(c_combined, s, core, [*to_active.values()])
        if is_hybrid:
            if (
                not all(i == to_active[i] for i in to_active)
                and len(mol.BOS_MO)
                and len(mol.FER_MO)
            ):
                print("Orbital may be reordered, please double check F/B selection")
            if len(active) == len(mol.select):
                new_select = {i: mol.select[i] for i in range(len(active))}
            else:
                # do not shadow `s` (the overlap integrals) - still needed below
                remaining = {i: mol.select[i] for i in mol.select if i not in core}
                new_select = {
                    i: remaining[[*remaining.keys()][i]] for i in range(len(remaining))
                }
        integral_manager = mol.initialize_integral_manager(
            one_body_integrals=mol.integral_manager.one_body_integrals,
            two_body_integrals=mol.integral_manager.two_body_integrals,
            constant_term=mol.integral_manager.constant_term,
            active_orbitals=[*to_active.values()],
            reference_orbitals=reference_orbitals,
            frozen_orbitals=core,
            orbital_coefficients=coeff,
            overlap_integrals=s,
            orbital_type=f"orthonormalized-{mol.integral_manager._basis_name}-basis",
            # same AOs as the molecule: keep their order convention and cartesian/spherical d functions
            basis_convention=mol.integral_manager._basis_convention,
            cartesian=mol.integral_manager._cartesian,
        )
        if inplace:
            mol.integral_manager = integral_manager
            if is_hybrid:
                mol.update_select(new_select)
            return mol
        parameters = deepcopy(mol.parameters)
        if is_hybrid:
            return HybridBase(
                parameters=parameters,
                integral_manager=integral_manager,
                transformation=mol.transformation,
                select=new_select,
                two_qubit=mol.two_qubit,
                condense=mol.condense,
                integral_tresh=mol.integral_tresh,
                active_orbitals=[*to_active.values()],
            )
        if is_fermionic:
            return FermionicBase(
                parameters=parameters,
                integral_manager=integral_manager,
                fermionic_backend=mol.fermionic_backend,
                active_orbitals=[*to_active.values()],
            )
        return QuantumChemistryBase(
            parameters=parameters,
            integral_manager=integral_manager,
            transformation=mol.transformation,
            active_orbitals=[*to_active.values()],
        )
    # can not be an instance of a specific backend (otherwise we get inconsistencies with classical methods in the backend)
    if inplace:
        transform_to_native_orbitals(mol.integral_manager)
        return mol
    integral_manager = deepcopy(mol.integral_manager)
    transform_to_native_orbitals(integral_manager)
    if is_hybrid:
        return HybridBase(
            parameters=deepcopy(mol.parameters),
            integral_manager=integral_manager,
            transformation=mol.transformation,
            select=mol.select,
            two_qubit=mol.two_qubit,
            condense=mol.condense,
            integral_tresh=mol.integral_tresh,
        )
    if is_fermionic:
        return FermionicBase(
            parameters=mol.parameters,
            integral_manager=integral_manager,
            fermionic_backend=mol.fermionic_backend,
        )
    return QuantumChemistryBase(
        parameters=mol.parameters,
        integral_manager=integral_manager,
        transformation=mol.transformation,
    )
