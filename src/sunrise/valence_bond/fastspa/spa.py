"""Orbital-optimized SPA (separable pair approximation) workflow: ``run_spa`` and the ``SPASolver`` used by it."""

from __future__ import annotations

import warnings

import numpy
import tequila as tq
from tequila import TequilaWarning
from tequila.optimizers.optimizer_base import OptimizerResults

from sunrise import FCircuit, optimize_orbitals

from ...expval.orbital_optimizer import OptimizeOrbitalsResult
from ...molecules.qubit_base.chemistry_tools import CholeskyTensor
from .decompose import decompose, make_decomposed_clusters
from .fast_qtensor import fast_qtensor
from .fast_rdm import fast_rdm
from .spa_classical_solver import spa_rdms, spa_solve_graph


def run_spa(
    mol,
    edges,
    initial_guess=None,
    decompose=True,
    silent=True,
    grouping: int | list[int] | None = None,
    backend: str = "qulacs",
    fast_rdm=True,
    **kwargs,
) -> OptimizeOrbitalsResult:
    """Optimize an SPA circuit together with the orbitals of a molecule.

    Wraps ``sunrise.optimize_orbitals`` with an ``SPASolver`` that
    exploits the separability of the SPA circuit. If ``mol`` stores Cholesky vectors
    (``cholesky_tolerance``) and ``edges`` is a list of pairs, the orbitals are optimized
    classically with L-BFGS instead, from the pair integrals (pp|qq) and (pq|qp) only, so
    nothing of size n**4 is built; the other keyword arguments are then ignored.

    Parameters
    ----------
    mol : QuantumChemistryBase
        Molecule to optimize the orbitals of.
    edges : list of tuple of int, tq.QCircuit or FCircuit, optional
        Pairing of orbitals, e.g. ``[(0, 1), (2, 3)]``. A circuit is used directly;
        None builds the default ``"HCB-SPA"`` ansatz.
    initial_guess : numpy.ndarray or bool, optional
        Initial orbital rotation. If None or True, a guess built from ``edges``
        is used together with the native orbitals of ``mol``; if False, none.
    decompose : bool, optional
        Factorize expectation values over circuit clusters. Default is True.
    silent : bool, optional
        Suppress optimizer output. Default is True.
    grouping : int or list of int, optional
        Cluster size or explicit qubit clusters, see ``make_decomposed_clusters``.
    backend : str, optional
        Simulation backend. Default is ``"qulacs"``.
    fast_rdm : bool, optional
        Compute RDMs with ``fast_rdm``. Default is True.
    **kwargs
        Passed to ``sunrise.optimize_orbitals``.

    Returns
    -------
    OptimizeOrbitalsResult
        Optimized energy, orbitals and circuit variables.

    Examples
    --------
    >>> opt = sun.SPAFP.run_spa(mol=mol, edges=edges, initial_guess=False, grouping=12)
    >>> opt.energy
    """
    mol.is_closed_shell(verify=True)  # pairs of electrons
    if edges is None:
        U = mol.make_ansatz(name="HCB-SPA")
    elif isinstance(edges, (tq.QCircuit, FCircuit)):
        U = edges
    else:
        U = mol.make_ansatz(name="HCB-SPA", edges=edges)
    if initial_guess is None:
        initial_guess = make_initial_orbital_guess(edges)
        mol = mol.use_native_orbitals()
    if isinstance(initial_guess, bool):
        if initial_guess:
            initial_guess = make_initial_orbital_guess(edges)
            mol = mol.use_native_orbitals()
        else:
            initial_guess = None
    if (
        isinstance(mol.integral_manager.two_body_integrals, CholeskyTensor)
        and isinstance(edges, (list, tuple))
        and all(len(e) in (1, 2) for e in edges)
    ):
        # Cholesky vectors: CASSCF would build n**4 tensors, the pair energy needs only n**2
        return _optimize_spa_orbitals(mol, edges, U, initial_guess)
    grouping = make_decomposed_clusters(U, grouping)

    vqe_solver = SPASolver(
        decompose=decompose,
        grouping=grouping,
        backend=backend,
        fast_rdm=fast_rdm,
        edges=edges,
    )
    opt = optimize_orbitals(
        circuit=U,
        molecule=mol,
        initial_guess=initial_guess,
        vqe_solver=vqe_solver,
        silent=silent,
        use_hcb=True,
        vqe_solver_arguments={"optimizer_arguments": {"backend": backend}},
        **kwargs,
    )
    return opt


class SPASolver:
    """VQE-like solver for SPA circuits, to be used as ``vqe_solver`` in orbital optimization.

    Calling the solver minimizes the energy of a circuit, and ``compute_rdms``
    returns the RDMs of the current state. For plain graphs (lists of
    pairs) the classical SPA solution is used and no circuit is simulated.

    Parameters
    ----------
    decompose : bool, optional
        Factorize expectation values over circuit clusters. Default is False.
    grouping : int or list of int, optional
        Cluster size or explicit qubit clusters.
    backend : str, optional
        Simulation backend. Default is ``"qulacs"``.
    fast_rdm : bool, optional
        Compute RDMs with ``fast_rdm``. Default is True.
    restrict_to_hcb : bool, optional
        Warn if circuit or Hamiltonian use more qubits than orbitals (hard-core boson
        encoding). Default is True.
    edges : list of tuple of int, optional
        Orbital pairs of the SPA graph; enables the classical solver if given as pairs.
    """

    def __init__(
        self,
        decompose=False,
        grouping: int | list[int] | None = None,
        backend: str = "qulacs",
        fast_rdm=True,
        restrict_to_hcb=True,
        edges: list[tuple[int]] | None = None,
    ):
        self.decompose = decompose
        self.rdm_qtensors = None
        self.variables = None
        self.grouping = grouping
        self.backend = backend
        self.restart_from_previous_runs = True
        self.restrict_to_hcb = restrict_to_hcb  # need to change to "use_hcb" for consistency, but also needs to be changted in tequila
        self.fast_rdm = fast_rdm
        self.edges = edges

    def __call__(self, *args, **kwargs):
        return self.vqe(*args, **kwargs)

    def vqe(self, H, circuit, molecule, *args, **kwargs) -> OptimizerResults:
        """Minimize the energy of ``circuit`` for the Hamiltonian ``H``.

        Parameters
        ----------
        H : tq.QubitHamiltonian
            Hamiltonian in the current orbital basis.
        circuit : tq.QCircuit
            Parametrized SPA circuit (ignored if ``edges`` is a plain graph).
        molecule : QuantumChemistryBase
            Molecule providing the integrals.
        *args, **kwargs
            Passed to ``tq.minimize``.
            ``restrict_to_hcb`` (bool) overrides the setting of the solver.

        Returns
        -------
        OptimizerResults
            Energy and optimal variables. Variables are reused as initial values
            in later calls.
        """
        if (
            self.edges is not None
            and isinstance(self.edges, list)
            and isinstance(self.edges[0], (tuple, list))
            and isinstance(self.edges[0][0], int)
            and all(len(edge) < 3 for edge in self.edges)
        ):
            variables, energy = spa_solve_graph(mol=molecule, graph=self.edges)
            return OptimizerResults(energy=energy, history=None, variables=variables)

        if "restrict_to_hcb" in kwargs:
            self.restrict_to_hcb = kwargs.pop("restrict_to_hcb")
        # failsave:
        if self.restrict_to_hcb:
            n = molecule.n_orbitals
            if len(circuit.qubits) > n:
                warnings.warn(
                    f"VQE: restrict_to_hcb is True but more than {n} qubits in the circuit: {circuit.qubits}",
                    TequilaWarning,
                )
            if len(H.qubits) > n:
                warnings.warn(
                    f"VQE: restrict_to_hcb is True but more than {n} qubits in the Hamiltonian: {circuit.qubits}",
                    TequilaWarning,
                )

        if len(circuit.qubits) != len(H.qubits):
            warnings.warn(
                f"VQE: Hamiltonian with {H.qubits} qubits and circuit with {circuit.qubits} qubits?!? restrict_to_hcb={self.restrict_to_hcb}",
                TequilaWarning,
            )

        if self.decompose:
            E = decompose(H=H, U=circuit, grouping=self.grouping)
            result = tq.minimize(
                E,
                *args,
                silent=True,
                initial_values=self.variables,
                gradient="2-point",
                method_options={"finite_diff_rel_step": 1.0e-4},
                backend=self.backend,
                **kwargs,
            )
        else:
            E = tq.ExpectationValue(H=H, U=circuit)
            result = tq.minimize(
                E,
                *args,
                silent=True,
                initial_values=self.variables,
                backend=self.backend,
                **kwargs,
            )
        if self.restart_from_previous_runs:
            self.variables = result.variables
        # analyse()
        return result

    def compute_rdms(self, U, variables, molecule, use_hcb=False):
        """Compute the spin-free 1- and 2-RDM of the state ``U(variables)``.

        Parameters
        ----------
        U : tq.QCircuit
            Circuit preparing the state.
        variables : dict
            Values of the circuit variables.
        molecule : QuantumChemistryBase
            Molecule defining the RDM operators.
        use_hcb : bool, optional
            Use hard-core boson RDM operators. Default is False.

        Returns
        -------
        tuple of numpy.ndarray
            ``(rdm1, rdm2)``, the 2-RDM in the physics (Dirac) ordering.
        """
        # start = time.time()
        if self.fast_rdm:
            if (
                self.edges is not None
                and isinstance(self.edges, list)
                and isinstance(self.edges[0], (tuple, list))
                and isinstance(self.edges[0][0], int)
                and all(len(edge) < 3 for edge in self.edges)
            ):
                return spa_rdms(
                    edges=self.edges,
                    variables=variables,
                    n_orbitals=molecule.n_orbitals,
                )
            # the RDM operators depend only on the circuit: build them once per circuit
            if self.rdm_qtensors is None or str(U) != self.rdm_qtensors[-1]:
                rdms = fast_rdm(
                    U=U,
                    mol=molecule,
                    clusters=self.grouping,
                    backend=self.backend,
                    evaluate=False,
                )
                self.rdm_qtensors = (rdms, str(U))
            rdm1, rdm2 = self.rdm_qtensors[0](variables)
        else:
            if self.rdm_qtensors is None or str(U) != self.rdm_qtensors[-1]:
                rdm1, rdm2 = molecule.compute_rdms(U=U, evaluate=False, use_hcb=use_hcb)
                rdm1, shape1 = fast_qtensor(
                    rdm1,
                    variables=variables,
                    do_decompose=self.decompose,
                    evaluate=False,
                    grouping=self.grouping,
                    backend=self.backend,
                )
                rdm2, shape2 = fast_qtensor(
                    rdm2,
                    variables=variables,
                    do_decompose=self.decompose,
                    evaluate=False,
                    grouping=self.grouping,
                    backend=self.backend,
                )
                self.rdm_qtensors = ((rdm1, shape1), (rdm2, shape2), str(U))

            else:
                rdm1, rdm2, _checksum = self.rdm_qtensors
                rdm1, shape1 = rdm1
                rdm2, shape2 = rdm2

            rdm1 = [x(variables) for x in rdm1]
            rdm1 = numpy.asarray(rdm1).reshape(shape1)
            rdm2 = [x(variables) for x in rdm2]
            rdm2 = numpy.asarray(rdm2).reshape(shape2)

        # print("RDMs took {}s".format(time.time()-start))

        return rdm1, rdm2


def _optimize_spa_orbitals(
    mol, graph, circuit, initial_guess=None, sweeps=20, maxiter=1000, tol=1e-6
):
    """Optimize orbitals and SPA angles from Cholesky vectors, never building n**4 objects.

    The SPA energy needs only h_pp, J_pq = (pp|qq) and K_pq = (pq|qp). For fixed angles,
    with occupations o_p, amplitudes c_p, s_pq = 1 on the same edge and P_pq = o_p o_q (1 - s_pq),

        E = c + sum_p 2 o_p h_pp + sum_pq (s_pq c_p c_q - P_pq) K_pq + 2 sum_pq P_pq J_pq.

    The orbitals C exp(kappa) are optimized with L-BFGS; the angles are re-solved at every
    step, so the orbital gradient is the partial derivative (envelope theorem).
    """
    from scipy.linalg import expm, expm_frechet
    from scipy.optimize import minimize as scipy_minimize

    from .spa_classical_solver import (
        _readout,
        _to_variables,
        spa_energy,
        spa_occupations,
        split_graph,
    )

    manager = mol.integral_manager
    edges, lone = split_graph(graph)
    active = (
        list(manager.active_space.active_orbitals)
        if manager.active_space is not None
        else list(range(manager.orbital_coefficients.shape[1]))
    )
    n = len(active)
    U0 = numpy.eye(n)
    if initial_guess is not None:
        u, _s, vt = numpy.linalg.svd(numpy.asarray(initial_guess, dtype=float))
        U0 = u @ vt  # nearest orthogonal matrix
    upper = numpy.triu_indices(n, 1)
    same = numpy.zeros((n, n), dtype=bool)
    for e in graph:
        same[numpy.ix_(e, e)] = True
    state = {}

    def energy_and_gradient(x):
        K = numpy.zeros((n, n))
        K[upper] = x
        K -= K.T
        U = U0 @ expm(K)
        C = manager.orbital_coefficients.copy()
        C[:, active] = C[:, active] @ U
        c, h, L = manager.get_cholesky_integrals(orbital_coefficients=C)
        J, Kx = L.pair_integrals()
        L = L.vectors
        d = numpy.einsum("Ppp->Pp", L)
        eps = numpy.diag(J) + 2.0 * numpy.diag(h)
        Uhcb = 2.0 * (2.0 * J - Kx)
        numpy.fill_diagonal(Uhcb, 0.0)
        hop = Kx.copy()
        numpy.fill_diagonal(hop, 0.0)
        theta = _readout(eps, Uhcb, hop, edges, lone, sweeps)
        E = spa_energy(eps, Uhcb, hop, c, edges, theta, lone)
        # gradient for C -> C (1 + kappa) in the current orbitals
        o = spa_occupations(edges, theta, n, lone)
        amp = numpy.sqrt(o)
        for (i, j), th in zip(edges, theta):
            amp[i], amp[j] = numpy.cos(0.5 * th), numpy.sin(0.5 * th)
        P = numpy.where(same, 0.0, numpy.outer(o, o))
        W = numpy.where(same, numpy.outer(amp, amp), 0.0) - P
        G = 4.0 * h * o[None, :]
        V = d @ P.T
        # in blocks of vectors with matrix products: no temporary of the size of L
        for b in range(0, len(L), 128):
            Lb = L[b : b + 128]
            G += 4.0 * numpy.matmul(Lb, (Lb * W).transpose(0, 2, 1)).sum(0)
            G += 8.0 * (Lb * V[b : b + 128, None, :]).sum(0)
        # chain rule through U0 exp(K)
        GK = expm_frechet(K.T, U0.T @ U @ G, compute_expm=False)
        GK = GK - GK.T
        state.update(U=U, theta=theta, energy=E)
        return E, GK[upper]

    opt = scipy_minimize(
        energy_and_gradient,
        numpy.zeros(len(upper[0])),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "gtol": tol},
    )
    energy_and_gradient(opt.x)
    result = OptimizeOrbitalsResult()
    result.old_molecule = mol
    result.mo_coeff = state["U"]
    result.molecule = mol.transform_orbitals(
        orbital_coefficients=state["U"], name="optimized"
    )
    result.energy = state["energy"]
    result.U = circuit
    result.variables = _to_variables(edges, state["theta"], None)
    result.iterations = opt.nit
    return result


def make_initial_orbital_guess(edges):
    """Return an orbital rotation matrix mixing the two orbitals of each edge (single-orbital entries stay fixed).

    Parameters
    ----------
    edges : list of tuple of int
        SPA edges; length-2 edges mix their two orbitals.
    """

    result = numpy.eye(2 * len(edges))
    for edge in edges:
        if len(edge) - 1:
            result[edge[0]][edge[1]] = 1.0
            result[edge[1]][edge[0]] = -1.0
    return result.T
