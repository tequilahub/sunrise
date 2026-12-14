"""Several SPA circuits (one per graph) with classically read-out angles, mixed and refined by exact coordinate descent.

Each graph gets an SPA circuit with its own optimized orbitals. The diagonal of the
generalized eigenvalue problem comes from the O(N^2) hard-core boson model of
``fastspa.spa_classical_solver``; only the cross terms between graphs are simulated.
"""

import numpy as np
import tequila as tq

from sunrise.expval.orbital_optimizer import optimize_orbitals
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase
from sunrise.valence_bond.fastspa.spa_classical_solver import (
    hcb_model,
    spa_angles_for_graph,
    spa_energy,
)


class _QulacsBraKet:
    """Transition element ``<bra|H|ket>`` (or overlap if ``H`` acts on no qubit) simulated with qulacs.

    Faster than ``tq.BraKet``: the qulacs circuits are compiled once and the transition amplitude
    is taken directly from the two state vectors. Not differentiable.
    """

    def __init__(self, bra, ket, H):
        E1 = tq.compile(tq.ExpectationValue(U=bra, H=H), backend="qulacs")
        E2 = tq.compile(tq.ExpectationValue(U=ket, H=H), backend="qulacs")
        self.bra = E1.get_expectationvalues()[0]._U
        self.ket = E2.get_expectationvalues()[0]._U
        self.H = E1.get_expectationvalues()[0]._H[0]
        self.n_qubits = ket.n_qubits
        self.is_overlap = H.n_qubits == 0

    def __call__(self, variables):
        self.ket.update_variables(variables)
        self.bra.update_variables(variables)
        state_bra = self.bra.initialize_state(self.n_qubits)
        state_ket = self.ket.initialize_state(self.n_qubits)
        self.bra.circuit.update_quantum_state(state_bra)
        self.ket.circuit.update_quantum_state(state_ket)
        if self.is_overlap:
            result = state_bra.get_vector().conj() @ state_ket.get_vector()
        else:
            result = self.H.get_transition_amplitude(state_bra, state_ket)
        return result.real


def _block(model, edges, theta, m):
    """Return the 2x2 matrix ``[[E_A, V], [V, E_B]]`` of edge ``m``, the other edges held at ``theta``.

    ``|A>`` has the pair of edge ``m = (i, j)`` on ``i`` (``theta_m = 0``), ``|B>`` on ``j``
    (``theta_m = pi``). Only the hop inside the edge connects them, so ``V = hop[i, j]`` exactly.
    """
    eps, U, hop, shift = model
    i, j = edges[m]
    E = []
    for pin in (0.0, np.pi):
        th = np.array(theta, dtype=float)
        th[m] = pin
        E.append(spa_energy(eps, U, hop, shift, edges, th))
    return np.array([[E[0], hop[i, j]], [hop[i, j], E[1]]])


def _gem(Hm, Sm, s_thresh=1e-8):
    """Lowest root of ``H c = E S c`` by canonical orthogonalization.

    A plain ``eigh(Hm, Sm)`` on a near-singular overlap returns a spuriously low, non-variational
    energy, so the overlap eigenvectors below ``s_thresh`` are dropped.
    """
    sv, X = np.linalg.eigh(Sm)
    keep = sv > s_thresh
    Xr = X[:, keep] / np.sqrt(sv[keep])
    w, V = np.linalg.eigh(Xr.T @ Hm @ Xr)
    c = Xr @ V[:, 0]
    return float(w[0]), c / np.linalg.norm(c)


def _solve_edge(A, b, s, cg, K, L, grid, u):
    """Global minimizer over ``theta`` of the Rayleigh quotient with one angle free.

    ::

        E(theta) = (cg^2 u'A u + 2 cg u'b + K) / (cg^2 + 2 cg u's + L),
        u = (cos(theta/2), sin(theta/2))

    evaluated on a grid, followed by one parabolic step for the precision. Returns None if the
    denominator vanishes everywhere.
    """
    num = cg**2 * np.einsum("an,ab,bn->n", u, A, u) + 2.0 * cg * (b @ u) + K
    den = cg**2 + 2.0 * cg * (s @ u) + L
    ok = den > 1e-10
    if not ok.any():
        return None
    E = np.where(ok, num / np.where(ok, den, 1.0), np.inf)
    k = int(np.argmin(E))
    if 0 < k < len(grid) - 1:
        y0, y1, y2 = E[k - 1], E[k], E[k + 1]
        curv = y0 - 2.0 * y1 + y2
        if abs(curv) > 1e-14:
            step = 0.5 * (y0 - y2) / curv * (grid[1] - grid[0])
            return float(np.clip(grid[k] + step, -np.pi, np.pi))
    return float(grid[k])


def multi_spa_readout(
    mol: QuantumChemistryBase,
    graphs: list,
    iterations: int = 20,
    sweeps: int = 2,
    n_grid: int = 2001,
    tol: float = 1e-10,
    c_min: float = 1e-3,
    silent: bool = False,
):
    r"""Ground state in the span of several SPA circuits with classically read-out angles, refined by coordinate descent.

    For each graph ``k`` the orbitals are optimized for an HCB-SPA circuit, whose angles are
    read out classically (``spa_angles_for_graph``) instead of being optimized. The circuit
    :math:`U_k` is the SPA circuit followed by the Givens rotation to these orbitals. The
    wavefunction :math:`|\Psi\rangle = \sum_k c_k U_k|0\rangle` is then found from the
    generalized eigenvalue problem :math:`H c = E S c`. The diagonal of :math:`H` comes from the
    O(N^2) hard-core boson model, only the elements between different graphs are simulated
    (with qulacs).

    Afterwards, the angles are improved by coordinate descent: each angle in turn is set to
    the global minimum of the energy with all other angles and the coefficients fixed, then
    the coefficients are updated (Gauss-Seidel over the graphs).

    Parameters
    ----------
    mol : QuantumChemistryBase
        Qubit molecule.
    graphs : list
        One list of edges ``[(i, j), ...]`` (spatial orbital pairs) per circuit.
    iterations : int, optional
        Maximum number of coordinate-descent sweeps over all angles. 0 returns the plain
        read-out. Default is 20.
    sweeps : int, optional
        Dressed sweeps of the SPA read-out, see ``spa_angles_for_graph``. Default is 2.
    n_grid : int, optional
        Number of grid points in :math:`[-\pi, \pi]` for the one-angle minimization.
        Default is 2001.
    tol : float, optional
        Stop when the energy changes by less than ``tol`` in one iteration. Default is 1e-10.
    c_min : float, optional
        Skip the angles of a graph whose coefficient is below ``c_min`` in absolute value,
        since the energy hardly depends on them. Default is 1e-3.
    silent : bool, optional
        Suppress printing. Default is False.

    Returns
    -------
    variables : dict
        Angles of all circuits in :math:`[-\pi, \pi)`, keyed by ``((i, j), "D", f"G{k}")``.
    energy : float
        Lowest energy found.
    coeffs : numpy.ndarray
        Normalized coefficients :math:`c_k` of the graphs.

    See Also
    --------
    mcvbt : Same wavefunction form, with variationally optimized circuits (MCVBT).

    Examples
    --------
    >>> graphs = [[(0, 1), (2, 3), (4, 5)], [(0, 5), (1, 2), (3, 4)]]  # benzene, Kekule
    >>> variables, energy, coeffs = sun.multi_spa_readout(mol, graphs, iterations=1)
    """
    n = mol.n_orbitals
    H = mol.make_hamiltonian()

    graphs = [[tuple(sorted(e)) for e in g] for g in graphs]
    n_g = len(graphs)

    circuits = []
    variables = {}
    keys = []
    models = []
    thetas = []

    for g, edges in enumerate(graphs):
        label = f"G{g}"
        # initial orbitals: bonding/antibonding pair on each edge (UR with pi/2)
        guess = np.eye(n)
        for i, j in edges:
            guess[i, j] = 1.0
            guess[j, i] = -1.0
        guess = guess.T * np.sqrt(2) / 2

        U = mol.make_ansatz(name="HCB-SPA", edges=edges, label=label)
        # optimize the orbitals twice, each time around the angles read out in the current orbitals
        mo_coeff = guess
        for _ in range(2):
            angles = spa_angles_for_graph(
                mol.transform_orbitals(mo_coeff), edges, sweeps=sweeps, label=label
            )
            opt = optimize_orbitals(
                mol,
                circuit=U.map_variables(angles),
                use_hcb=True,
                initial_guess=mo_coeff,
                silent=True,
            )
            mo_coeff = opt.mo_coeff

        M = np.asarray(mo_coeff, dtype=float)
        circuits.append(
            mol.make_ansatz(name="SPA", edges=edges, label=label)
            + mol.get_givens_circuit(unitary=M)
        )

        molM = mol.transform_orbitals(M)
        angles = spa_angles_for_graph(molM, edges, sweeps=sweeps, label=label)
        variables.update(angles)
        keys.append(list(angles))
        thetas.append(np.array(list(angles.values()), dtype=float))
        models.append(hcb_model(molM))

        if not silent:
            print(f"{label} {edges}   orbital-opt E = {opt.energy:+.10f}")

    # cross terms only: the diagonal comes from the O(N^2) model
    pairs = [(a, b) for a in range(n_g) for b in range(a + 1, n_g)]
    braH = {p: _QulacsBraKet(circuits[p[0]], circuits[p[1]], H) for p in pairs}
    braS = {
        p: _QulacsBraKet(circuits[p[0]], circuits[p[1]], tq.paulis.I()) for p in pairs
    }

    def assemble(v):
        Hm = np.diag([spa_energy(*models[g], graphs[g], thetas[g]) for g in range(n_g)])
        Sm = np.eye(n_g)
        for a, b in pairs:
            Hm[a, b] = Hm[b, a] = braH[(a, b)](v)
            Sm[a, b] = Sm[b, a] = braS[(a, b)](v)
        return Hm, Sm

    Hm, Sm = assemble(variables)
    energy, coeffs = _gem(Hm, Sm)
    best = (dict(variables), energy, coeffs.copy())
    if not silent:
        print(f"read-out   E = {energy:+.10f}   c = {np.round(coeffs, 4)}")

    grid = np.linspace(-np.pi, np.pi, n_grid)
    u = np.stack([np.cos(grid / 2.0), np.sin(grid / 2.0)])

    # coordinate descent: one exact angle at a time
    for it in range(iterations):
        previous = energy

        for g in range(n_g):
            cg = coeffs[g]
            if abs(cg) < c_min:  # flat direction
                continue
            others = [h for h in range(n_g) if h != g]
            cc = coeffs[others]
            K = float(cc @ Hm[np.ix_(others, others)] @ cc)
            L = float(cc @ Sm[np.ix_(others, others)] @ cc)

            for m in range(len(graphs[g])):
                A = _block(models[g], graphs[g], thetas[g], m)
                b = np.zeros(2)
                s = np.zeros(2)
                for slot, pin in enumerate((0.0, np.pi)):
                    pv = {**variables, keys[g][m]: pin}
                    for h in others:
                        key = (min(g, h), max(g, h))
                        b[slot] += coeffs[h] * braH[key](pv)
                        s[slot] += coeffs[h] * braS[key](pv)

                th = _solve_edge(A, b, s, cg, K, L, grid, u)
                if th is not None:
                    thetas[g][m] = th
                    variables[keys[g][m]] = th

            Hm, Sm = assemble(variables)  # Gauss-Seidel across graphs
            energy, coeffs = _gem(Hm, Sm)

        if energy < best[1]:
            best = (dict(variables), energy, coeffs.copy())
        if not silent:
            print(
                f"iter {it:3d}   E = {energy:+.10f}   dE = {abs(energy - previous):.2e}   c = {np.round(coeffs, 4)}"
            )
        if abs(energy - previous) < tol:
            break

    variables, energy, coeffs = best
    variables = {
        k: float((v + np.pi) % (2 * np.pi) - np.pi) for k, v in variables.items()
    }
    return variables, energy, coeffs
