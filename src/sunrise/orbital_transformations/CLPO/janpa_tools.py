"""Steps shared by the JANPA interfaces: run JANPA on a MOLDEN file and build the molecule from its orbitals."""

from __future__ import annotations

from copy import deepcopy
from numbers import Number
from warnings import warn

import numpy as np
from janpa.clpo.lodesc import LO_TYPE_BD, LO_TYPE_LP, LO_TYPE_NB, LO_TYPE_RY
from janpa.clpo.lpo import CLPOOptions, create_clpos
from janpa.io.molden import MoldenFile
from janpa.npa.npa import run_npa

from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase
from sunrise.orbital_transformations.orbital_transformation import (
    orthogonalize,
    transform,
)


def extract_clpo_graph(
    npa_res, clpo_res, avisar: bool = True
) -> tuple[list[tuple[int, ...]], str]:
    """Extract the CLPO graph from JANPA results.

    Parameters
    ----------
    npa_res : object
        JANPA natural population analysis result, from ``janpa.npa.npa.run_npa``.
    clpo_res : object
        JANPA CLPO result, from ``janpa.clpo.lpo.create_clpos``.
    avisar : bool
        If True, warn about orbitals that do not have the expected double occupancy.

    Returns
    -------
    nodes : list of tuple of int
        Orbital indices of each graph node: ``(i,)`` for a lone pair, ``(i, i + 1)`` for a bond.
    aviso : list of tuple
        ``(lo_type, index, occupation)`` of the orbitals without the expected double occupancy.
    """
    Q = clpo_res.clpo.nao_to_hybrids @ clpo_res.clpo.lo_to_hybrids.T
    sds_clpo = Q.T @ npa_res.sds_nao @ Q
    occupancies = np.diag(sds_clpo)
    lo_types = clpo_res.clpo.lo_types

    nodes = []
    n_lo = len(occupancies)
    i = 0
    aviso = []
    while i < n_lo:
        lo_type = int(lo_types[i])
        occ = float(round(occupancies[i], 5))

        if lo_type == LO_TYPE_LP:
            if 0.5 < occ < 1.5:
                aviso.append((lo_type, i, occ))
            if occ < 1.0:
                i += 1
                continue
            nodes.append((i,))
            i += 1

        elif lo_type == LO_TYPE_RY:
            i += 1

        elif lo_type == LO_TYPE_BD:
            if i + 1 >= n_lo or lo_types[i + 1] != LO_TYPE_NB:
                raise ValueError(f"BD orbital {i} without following NB orbital")
            bd_occ = occ
            nb_occ = float(round(occupancies[i + 1], 5))
            if bd_occ + nb_occ < 1.7:
                aviso.append((lo_type, (i, i + 1), bd_occ + nb_occ))
            nodes.append((i, i + 1))
            i += 2

        else:
            i += 1

    if avisar:
        _raise_aviso(aviso)
    return nodes, aviso


def run_janpa(
    molden: str, thres: Number = 1e-9, custom_edges=None, avisar: bool = True
):
    """Run JANPA (NPA and CLPO) on a MOLDEN file and return the AHO and CLPO coefficients (n_ao, n_orb) in the AO order of the file, the graph, the aviso list and the graph on the AHOs."""
    molden_file = MoldenFile.load(molden)
    molden_file.coords_to_au()
    molden_file.to_unnormalized_primitive_coefs()

    npa_res = run_npa(molden_file)

    clpo_opts = CLPOOptions(hybr_opt_conv_thresh=thres, hybr_opt_max_iter=1000)
    if custom_edges is not None:
        clpo_opts.edges = str(custom_edges)

    clpo_res = create_clpos(
        npa_res.sds_nao, npa_res.nao, molden_file.centers, clpo_opts
    )
    graph, aviso = extract_clpo_graph(npa_res, clpo_res, avisar)
    # the same graph on the hybrids: each CLPO is made of the hybrids with non zero weight
    hao_graph = [
        tuple(
            np.flatnonzero(
                np.abs(clpo_res.clpo.lo_to_hybrids[list(node)]).sum(axis=0) > 1.0e-8
            ).tolist()
        )
        for node in graph
    ]

    # the rows of these matrices are orbitals, sunrise has them in the columns
    aho_to_ao = clpo_res.clpo.nao_to_hybrids.T @ npa_res.nao_to_ao
    clpo_to_ao = clpo_res.clpo.lo_to_hybrids @ aho_to_ao
    return aho_to_ao.T, clpo_to_ao.T, graph, aviso, hao_graph


def clpo_molecule(
    mol: QuantumChemistryBase,
    clpo_to_ao_full: np.ndarray,
    graph_full: list,
    aviso: list,
    use_active: bool,
    return_aviso: bool,
    **kwargs,
):
    """Return ``mol`` in the CLPOs of ``run_janpa`` with their edges, see ``generate_CLPO_molecule_edges``."""
    if use_active:
        nmol_full = deepcopy(mol)
        nmol_full.integral_manager.orbital_coefficients = clpo_to_ao_full
        nmol_full.integral_manager._orbital_type = "CLPO"

        mol_out, to_active = transform(
            original=mol,
            modified=nmol_full,
            orbital_type="CLPO",
            **kwargs,
        )

        # full CLPO index -> active space index (core orbitals need not be the first ones)
        tot2act = {o.idx_total: o.idx for o in mol_out.integral_manager.orbitals}
        to_active = {k: tot2act[v] for k, v in to_active.items()}
        graph = [
            tuple([to_active[i] for i in edge if i in to_active]) for edge in graph_full
        ]
        graph = [g for g in graph if len(g)]

        # aviso holds full CLPO indices: warn and only then move them to the active space, mapping them once
        _raise_aviso(aviso, to_active)
        aviso = _map_aviso(aviso, to_active)
    else:
        mo_matrix = orthogonalize(
            clpo_to_ao_full, mol.integral_manager.overlap_integrals
        )
        mol_out = deepcopy(mol)
        mol_out.integral_manager.orbital_coefficients = mo_matrix
        mol_out.integral_manager._orbital_type = "CLPO"
        graph = graph_full
    if return_aviso:
        return mol_out, graph, aviso
    return mol_out, graph


def hao_molecule(
    mol: QuantumChemistryBase,
    aho_to_ao_full: np.ndarray,
    hao_edges: list,
    use_active: bool,
    ret2act: bool,
    return_edges: bool,
    **kwargs,
):
    """Return ``mol`` in the HAOs of ``run_janpa``, see ``generate_HAO_molecule`` and ``generate_HAO_molecule_edges``."""
    if use_active:
        nmol_full = deepcopy(mol)
        nmol_full.integral_manager.orbital_coefficients = aho_to_ao_full
        nmol_full.integral_manager._orbital_type = "HAO"
        mol_out, to_active = transform(
            original=mol,
            modified=nmol_full,
            orbital_type="HAO",
            **kwargs,
        )
        # full HAO index -> active space index (core orbitals need not be the first ones)
        tot2act = {o.idx_total: o.idx for o in mol_out.integral_manager.orbitals}
        to_active = {k: tot2act[v] for k, v in to_active.items()}
        edges = [tuple([to_active[i] for i in e if i in to_active]) for e in hao_edges]
        edges = [e for e in edges if len(e)]
        if ret2act and return_edges:
            return mol_out, to_active, edges
        if ret2act:
            return mol_out, to_active
        if return_edges:
            return mol_out, edges
        return mol_out
    else:
        mo_matrix = orthogonalize(
            aho_to_ao_full, mol.integral_manager.overlap_integrals
        )
        mol_out = deepcopy(mol)
        mol_out.integral_manager.orbital_coefficients = mo_matrix
        mol_out.integral_manager._orbital_type = "HAO"
        if return_edges:
            return mol_out, hao_edges
        return mol_out


def _map_aviso(
    aviso: list[tuple[int, int | tuple[int, int], float]],
    to_active: dict[int, int] | None,
    ncore: int = 0,
) -> list[tuple[int, int | tuple[int, int], float]]:
    """Move the aviso orbital indices from the full CLPO list to the active space (None for those in the frozen core)."""

    def move(idx):
        return to_active[idx] - ncore if idx in to_active else None

    return [
        (
            lo_type,
            tuple(move(i) for i in idx) if isinstance(idx, tuple) else move(idx),
            occ,
        )
        for lo_type, idx, occ in aviso
    ]


def _raise_aviso(
    aviso: list[tuple[int, int | tuple[int, int], float]],
    to_active: dict[int, int] | None = None,
    ncore: int = 0,
):
    """Warn about the aviso orbitals, given by their index in the full CLPO list. With ``to_active`` the indices are shown in the active space and frozen-core orbitals are reported as such."""
    warnings = {
        LO_TYPE_LP: "Lone Pair {i} found with occupation close to 1 => {occ:.5f}, take care.",
        LO_TYPE_BD: "Bond pair orbitals [{i},{j}] population expected under expected 2e-, predicted: {occ:.5f}, take care with predicted edges.",
    }

    def name(idx):
        if to_active is None:
            return str(idx)
        if idx in to_active:
            return str(to_active[idx] - ncore)
        return f"frozen (CLPO {idx})"

    for lo_type, idx, occ in aviso:
        if lo_type == LO_TYPE_BD:
            warn(warnings[lo_type].format(i=name(idx[0]), j=name(idx[1]), occ=occ))
        else:
            warn(warnings[lo_type].format(i=name(idx), occ=occ))
