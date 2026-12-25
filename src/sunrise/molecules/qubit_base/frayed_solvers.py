"""
Solvers for FrayedEndsMixin.refine_orbitals: ``f(mol, **kwargs) -> (energy, rdm1, rdm2) or (energy, rdm1, rdm2, U, variables)``

The rdms are spin summed in dirac ordering, as mol.compute_rdms (and frayedends OrbitalRefinement) expect::

    rdm1[p, q] = <p^ q>,  rdm2[p, q, r, s] = <p^ q^ s r>

Variational solvers also return their circuit(s) and optimal variables: refine_orbitals gives the variables back
as initial_values in the next iteration (warm start, so the solver has to accept initial_values) and saves them in the checkpoint
They run in the sunrise process, only the orbital refinement runs in the frayedends worker, so any method works here
New solvers: write the function and add it to SOLVERS
"""

from __future__ import annotations

import functools
import importlib.util
import typing
from warnings import warn

import numpy
from pyscf import fci
from tequila import QCircuit

import sunrise as sun
from sunrise.excited_states import vqd_projection_method
from sunrise.fermionic_operations import FCircuit
from sunrise.molecules.qubit_base.frayedends_interface import (
    SunriseFrayedEndsException,
    SunriseFrayedEndWarning,
)
from sunrise.valence_bond.fastspa import (
    SPASolver,
    make_decomposed_clusters,
    spa_rdms,
    spa_rdms_bosonic,
    spa_solve_graph,
)


def _custom(x, mol):
    # circuit or hamiltonian given as it is or as a function of the molecule (rebuilt for the orbitals of every iteration)
    return x(mol) if callable(x) else x


def vqe(
    mol,
    ansatz: str | None = None,
    ansatz_kwargs: dict | None = None,
    U=None,
    H: typing.Callable | None = None,
    silent: bool = True,
    hcb: bool | None = None,
    **minimize_kwargs,
):
    """
    VQE with any ansatz of mol.make_ansatz, minimize_kwargs go to sn.minimize

    Parameters
    ----------
    hcb : bool, optional
        the circuit is in the hardcore boson encoding (hardcore boson hamiltonian), default: "HCB" in the ansatz name.
        Give hcb=True for own HCB circuits U
    U : optional
        custom circuit instead of the ansatz, a circuit or a function ``f(mol) -> circuit``
    H : callable, optional
        custom hamiltonian, a function ``f(mol) -> hamiltonian`` (the integrals change with the orbitals, so no fixed one).
        The refinement uses the rdms of the state with the integrals of the molecule
    """
    if U is None and ansatz is None:
        raise SunriseFrayedEndsException(
            "vqe needs a circuit: give an ansatz name (e.g. ansatz='UpCCGSD') or a circuit U in solver_kwargs"
        )
    if U is None and ansatz.upper() in ["HCB-SPA", "SPA"]:
        if H is not None:
            # the spa solver builds its own hamiltonian from the integrals of the molecule
            raise SunriseFrayedEndsException(
                f"vqe with ansatz={ansatz} runs the spa solver, which does not take an own H: "
                "give the SPA circuit as U (e.g. U=lambda m: m.make_ansatz(name='HCB-SPA')) to use H"
            )
        # only a given hcb (use_hcb of refine_orbitals, not the name): spa then gives the pair (hardcore boson) rdms
        return spa(mol=mol, hcb=bool(hcb), **(ansatz_kwargs or {}), **minimize_kwargs)
    if hcb is None:
        hcb = ansatz is not None and "HCB" in ansatz.upper()
    U = (
        mol.make_ansatz(name=ansatz, **(ansatz_kwargs or {}))
        if U is None
        else _custom(U, mol)
    )
    if H is not None:
        H = H(mol)
    else:
        H = mol.make_hardcore_boson_hamiltonian() if hcb else mol.make_hamiltonian()
    result = sun.minimize(
        sun.ExpectationValue(H=H, U=U, mol=mol), silent=silent, **minimize_kwargs
    )
    rdm1, rdm2 = mol.compute_rdms(U=U, variables=result.variables, use_hcb=hcb)
    return result.energy, rdm1, rdm2, U, result.variables


def spa(
    mol,
    edges: list | None = None,
    grouping: int | list | None = None,
    hcb: bool = False,
    **kwargs,
):
    """
    SPA, edges in active space indices (e.g. [(0, 1), (2, 3)])
    edges of at most 2 orbitals: classical solver of spafastprototype (no circuit, as SPASolver), kwargs are ignored
    otherwise HCB-SPA with the spafastprototype SPASolver (decomposed expectation value and fast_rdm, without edges: PNO structure
    of the molecule), grouping as in spafastprototype.make_decomposed_clusters, kwargs go to sn.minimize
    hcb: the classical solver gives the pair (hardcore boson) rdms (spa_rdms_bosonic), see refine_orbitals(use_hcb=True)
    """
    if grouping is None:
        grouping = 8
    if edges is not None and len(edges) and all(len(edge) < 3 for edge in edges):
        variables, energy = spa_solve_graph(mol=mol, graph=edges)
        rdm1, rdm2 = (spa_rdms_bosonic if hcb else spa_rdms)(
            edges=edges, variables=variables, n_orbitals=mol.n_orbitals
        )
        return energy, rdm1, rdm2
    # hybrid molecules with fermionic orbitals: the HCB Hamiltonian needs all orbitals bosonic
    fermionic_orbitals = bool(getattr(mol, "FER_MO", None))
    U = mol.make_ansatz(
        name="SPA" if fermionic_orbitals else "HCB-SPA",
        **({} if edges is None else {"edges": edges}),
    )
    if isinstance(U, FCircuit) or fermionic_orbitals:
        # no HCB circuit for the SPASolver, plain sunrise expectation value
        result = sun.minimize(
            sun.ExpectationValue(H="H", U=U, mol=mol),
            silent=kwargs.pop("silent", True),
            **kwargs,
        )
        rdm1, rdm2 = mol.compute_rdms(U=U, variables=result.variables)
        return result.energy, rdm1, rdm2, U, result.variables
    solver = SPASolver(
        decompose=True, grouping=make_decomposed_clusters(U, grouping), edges=edges
    )
    # the SPASolver gives its own variables to sun.minimize as initial_values
    solver.variables = kwargs.pop("initial_values", None)
    result = solver(mol.make_hardcore_boson_hamiltonian(), U, mol, **kwargs)
    rdm1, rdm2 = solver.compute_rdms(U=U, variables=result.variables, molecule=mol)
    return result.energy, rdm1, rdm2, U, result.variables


def upccgsd(mol, **kwargs):
    return vqe(mol, "UpCCGSD", **kwargs)


def upccd(mol, **kwargs):
    return vqe(mol, "UpCCD", **kwargs)


def fci_solver(mol, **kwargs):
    """pyscf FCI in the active space (singlet, as sa_fci of the worker), kwargs go to fci.direct_spin0.kernel"""
    c, h, g = mol.get_integrals(ordering="chem")
    energy, civec = fci.direct_spin0.kernel(
        h, g.elems, mol.n_orbitals, mol.n_electrons, **kwargs
    )
    rdm1, rdm2 = fci.direct_spin0.make_rdm12(civec, mol.n_orbitals, mol.n_electrons)
    # pyscf: rdm2[p, q, r, s] = <p^ r^ s q>
    return energy + c, rdm1, rdm2.transpose(0, 2, 1, 3)


def vqd(
    mol,
    n_roots: int,
    ansatz: str = "UpCCGSD",
    ansatz_kwargs: dict | list[dict] | None = None,
    U: list | None = None,
    H: typing.Callable | None = None,
    beta: float | list[float] = 1.0,
    weights: list[float] | None = None,
    silent: bool = True,
    hcb: bool | None = None,
    **minimize_kwargs,
):
    """
    State average over n_roots states (ground + n_roots - 1 excited) of the variational quantum deflation,
    for refine_orbitals: returns the mean energy, the averaged rdms, the circuits and the variables of all roots

    Every root k gets its own circuit ``mol.make_ansatz(name=ansatz, label=k, **ansatz_kwargs[k])``.
    The excited roots need initial_values away from 0: the reference is a stationary point of the overlap penalty

    Parameters
    ----------
    ansatz_kwargs : dict or list of dict, optional
        one dict for all roots or a list with a dict per root (a "name" in it replaces ansatz)
    U : list, optional
        custom circuits instead, a list with a circuit or a function ``f(mol) -> circuit`` per root
        (different variables per root, the variables of all roots are returned together)
    H : callable, optional
        custom hamiltonian, a function ``f(mol) -> hamiltonian``, as in vqe
    beta : float or list of float, optional
        penalty of the overlap with each lower root (one for all or a list per root), larger than the gap to the wanted state
        (a warning if a root ends below a lower one: beta too small)
    weights : list of float, optional
        weight of every root in the averaged energy and rdms (default equal)
    hcb : bool, optional
        the circuits are in the hardcore boson encoding (hardcore boson hamiltonian), as in vqe.
        Default: "HCB" in the ansatz name (of every root). Give hcb=True for own HCB circuits U
    **minimize_kwargs
        go to sun.minimize of every root (initial_values may hold the variables of all roots).
    """
    if U is not None and len(U) != n_roots:
        raise SunriseFrayedEndsException(
            f"vqd needs one circuit per root: {len(U)} circuits in U for n_roots={n_roots}"
        )
    if not isinstance(ansatz_kwargs, list):
        ansatz_kwargs = [ansatz_kwargs or {}] * n_roots
    if hcb is None:
        names = [kw.get("name", ansatz) for kw in ansatz_kwargs]
        hcb = U is None and all(n is not None and "HCB" in n.upper() for n in names)
    if H is not None:
        H = H(mol)
    else:
        H = mol.make_hardcore_boson_hamiltonian() if hcb else mol.make_hamiltonian()
    if not isinstance(beta, list):
        beta = [beta] * n_roots
    lower, circuits, variables, energies, rdm1s, rdm2s = [], [], {}, [], [], []
    for k in range(n_roots):
        Uk = (
            mol.make_ansatz(**{"name": ansatz, "label": k, **ansatz_kwargs[k]})
            if U is None
            else _custom(U[k], mol)
        )
        shared = set(Uk.extract_variables()) & set(variables)
        if shared:
            # the variables of all roots go back together (warm start, checkpoint): same names would overwrite each other
            warn(
                f"root {k} shares variables with a lower root ({sorted(map(str, shared))[:3]}...), "
                "give every circuit its own label (e.g. mol.make_ansatz(..., label=k))",
                SunriseFrayedEndWarning,
            )
        objective = vqd_projection_method(H, Uk, lower, beta[:k])
        result = sun.minimize(objective, silent=silent, **minimize_kwargs)
        # sun.minimize gives back all initial_values (other roots too), keep the variables of this root
        result.variables = {v: result.variables[v] for v in Uk.extract_variables()}
        energies.append(
            sun.simulate(sun.ExpectationValue(H=H, U=Uk, mol=mol), result.variables)
        )
        if k > 0 and energies[-1] < energies[-2] - 1.0e-6:
            warn(
                f"vqd root {k} energy {energies[-1]} below root {k - 1} ({energies[-2]}): "
                f"beta={beta[k - 1]} smaller than the gap, the root fell back to a lower state",
                SunriseFrayedEndWarning,
            )
        rdm1, rdm2 = mol.compute_rdms(U=Uk, variables=result.variables, use_hcb=hcb)
        rdm1s.append(rdm1)
        rdm2s.append(rdm2)
        circuits.append(Uk)
        variables.update(result.variables)
        # the lower roots enter the next objectives with their angles fixed
        lower.append(Uk.map_variables(result.variables))
    return (
        numpy.average(energies, weights=weights),
        numpy.average(rdm1s, axis=0, weights=weights),
        numpy.average(rdm2s, axis=0, weights=weights),
        circuits,
        variables,
    )


def hcb_rdms(rdm1, rdm2):
    """
    Pair (hardcore boson) rdms of a seniority zero state from its spin summed rdms (dirac), as frayedends
    OrbitalRefinement(use_hcb=True) takes them (as spa_rdms_bosonic):
    rdm1[p, q] = <b_p^+ b_q> = rdm2[p, p, q, q] / 2, rdm2[p, q] = <n_p n_q> = rdm2[p, q, p, q] / 4 (p != q), rdm2[p, p] = n_p
    Other states (e.g. with singles) lose their broken pairs
    """
    rdm1, rdm2 = numpy.asarray(rdm1), numpy.asarray(rdm2)
    p, q = numpy.ix_(range(rdm1.shape[0]), range(rdm1.shape[0]))
    pairs1 = rdm2[p, p, q, q] / 2
    pairs2 = rdm2[p, q, p, q] / 4
    numpy.fill_diagonal(pairs2, numpy.diag(rdm1) / 2)
    return pairs1, pairs2


SOLVERS = {
    "spa": spa,
    "vqe": vqe,
    "vqd": vqd,
    "upccgsd": upccgsd,
    "upccd": upccd,
    "fci": fci_solver,
}


def get_solver(solver: str | typing.Callable) -> typing.Callable:
    """
    solver: a name in SOLVERS, a callable, or "path/to/file.py:function" for a function in a custom file
    (the user is responsible that it follows the solver signature above),
    a circuit (vqe with it) or a list of circuits (vqd, a root per circuit, solver_kwargs as beta still apply)
    """
    if isinstance(solver, (QCircuit, FCircuit)):
        return functools.partial(vqe, U=solver)
    if isinstance(solver, list):
        return functools.partial(vqd, U=solver, n_roots=len(solver))
    if callable(solver):
        return solver
    if solver.lower() in SOLVERS:
        return SOLVERS[solver.lower()]
    if ":" in solver:
        path, name = solver.rsplit(":", 1)
        spec = importlib.util.spec_from_file_location("sunrise_custom_solver", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, name)
    raise ValueError(
        f"unknown solver {solver}, available: {list(SOLVERS)}, a callable or 'file.py:function'"
    )
