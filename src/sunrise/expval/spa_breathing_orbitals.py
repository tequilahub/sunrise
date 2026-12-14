r"""SPA energy of one structure with read-out angles and breathing orbitals.

One structure (graph) of electron pairs gives one SPA state in the orbitals ``U``; the pair
of the bond ``e = (i, j)`` is :math:`\cos(\theta_e/2)|ii\rangle + \sin(\theta_e/2)|jj\rangle`.
Angles and orbitals follow from read-outs alone: nothing is optimized numerically and no
circuit is simulated. One iteration is

1. angles: :math:`\theta_e = -\mathrm{atan2}(2 t_{ij}, \Delta E_e)`, bond by bond until converged;
2. pairs: at fixed angles, the energy of a rotation of two orbitals ``(p, q)`` by ``x`` is exactly
   :math:`E_{pq}(x) = a_0 + a_2 \cos 2x + b_2 \sin 2x + a_4 \cos 4x + b_4 \sin 4x`.
   Five read-outs per pair give its slope :math:`G_{pq} = 2 b_2 + 4 b_4` and curvature
   :math:`H_{pq} = -4 a_2 - 16 a_4` at ``x = 0``;
3. step: :math:`\kappa_{pq} = -t G_{pq} / H_{pq}` and :math:`U \leftarrow U \exp(\kappa)`, every
   rotation aims at the minimum of its own parabola;
4. factor ``t``: 1 at the start, after every step the minimum of the parabola through the energy
   before, its slope and the energy after the step. An uphill step is discarded.

The iterations stop when the largest slope :math:`|G_{pq}|` is below ``gtol``. With ``memory > 0``
the step also uses how the slopes changed in the last ``memory`` steps (L-BFGS started from the
pair curvatures), which helps when several rotations have to move together.

The two-electron integrals are kept as Cholesky vectors,
:math:`(pq|rs) = \sum_L B_{Lpq} B_{Lrs}`, rotated in every step in :math:`O(N_L N^3)`
without a four-index transformation. Large molecules come with Cholesky vectors from
``sun.Molecule`` (automatic above 2 GB of integrals, or ``cholesky_tolerance``), which are
used directly; no four-index tensor is built then.

Examples
--------
>>> mol, edges = sun.CLPO.generate_CLPO_molecule_edges(mol)
>>> res = sun.spa_breathing_orbitals(mol, edges)
>>> res.energy, res.angles, res.U, res.steps
>>> U = res.molecule.make_ansatz(name="SPA", edges=edges)  # the circuit of the result
>>> sun.simulate(sun.ExpectationValue(U=U, mol=res.molecule), variables=res.variables)
"""

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm

from sunrise.molecules.qubit_base.chemistry_tools import CholeskyTensor


class Structure:
    """Bonds ``(i, j)`` and lone pairs ``(i,)`` of one structure; orbitals in no edge are empty."""

    def __init__(self, edges, n):
        self.n = n
        self.edges = [tuple(int(p) for p in e) for e in edges]
        if any(len(e) > 2 for e in self.edges):
            raise ValueError("only edges with one or two orbitals")
        self.bonds = np.array([e for e in self.edges if len(e) == 2], int).reshape(
            -1, 2
        )
        self.lone = np.array([e[0] for e in self.edges if len(e) == 1], int)
        self.partner = np.full(n, -1)  # the other orbital of a bond
        self.partner[self.bonds[:, 0]] = self.bonds[:, 1]
        self.partner[self.bonds[:, 1]] = self.bonds[:, 0]
        self.w = 1.0 - np.eye(n)  # 0 inside an orbital or a bond
        self.w[self.bonds[:, 0], self.bonds[:, 1]] = 0.0
        self.w[self.bonds[:, 1], self.bonds[:, 0]] = 0.0

    def occupations(self, theta):
        """Return the pair occupation of every orbital and sin(theta) of its bond."""
        occ, hop = np.zeros(self.n), np.zeros(self.n)
        occ[self.lone] = 1.0
        i, j = self.bonds.T
        occ[i], occ[j] = np.cos(theta / 2) ** 2, np.sin(theta / 2) ** 2
        hop[i] = hop[j] = np.sin(theta)
        return occ, hop


def bond_frame(edges, n):
    """Return the bond frame: ``(phi_i + phi_j)/sqrt(2)`` in column i, ``(phi_j - phi_i)/sqrt(2)`` in column j."""
    B, r = np.eye(n), np.sqrt(0.5)
    for e in edges:
        if len(e) == 2:
            B[np.ix_(e, e)] = [[r, -r], [r, r]]
    return B


# =============================================================================
#  integrals: Cholesky vectors
# =============================================================================


def cholesky(M, tol):
    """Return the pivoted Cholesky vectors ``L`` of a symmetric positive matrix, ``M = L^T L`` to ``tol``."""
    d = np.diag(M).copy()
    L = np.zeros((min(len(d), int(25 * np.sqrt(2 * len(d))) + 10), len(d)))
    k = 0
    while d.max() > tol:
        i = int(np.argmax(d))
        v = (M[i] - L[:k].T @ L[:k, i]) / np.sqrt(d[i])
        L[k] = v
        d -= v * v
        k += 1
    return L[:k].copy()


_BLOCK = 256  # Cholesky vectors per block: bounds the temporary arrays to a block


class Integrals:
    """Integrals in the start orbitals.

    Holds the constant (nuclear repulsion and frozen core), the one-electron matrix ``h`` and the
    Cholesky vectors ``B[L, p, q]`` of the two-electron integrals.
    """

    def __init__(self, const, h, B):
        self.const, self.h, self.B, self.n = float(const), np.asarray(h), B, len(h)

    @classmethod
    def from_tensor(cls, const, h, g, tol=1e-8):
        """Build from the two-electron integrals ``g[p, q, r, s] = (pq|rs)`` (small systems)."""
        n = len(h)
        return cls(
            const,
            h,
            cholesky(np.asarray(g).reshape(n * n, n * n), tol).reshape(-1, n, n),
        )

    @classmethod
    def from_pyscf(cls, pm, C_core, C_act, tol=1e-8, eri=None):
        """Build from a PySCF molecule and the frozen-core and active orbital coefficients.

        ``eri`` are the AO integrals if they exist already (e.g. ``mf._eri`` of an RHF run). The
        Cholesky decomposition runs in memory, up to about 170 basis functions.
        """
        from pyscf import ao2mo, scf
        from pyscf.ao2mo import _ao2mo

        if eri is None:
            eri = pm.intor("int2e", aosym="s8")
        Dc = C_core @ C_core.T
        hcore = scf.hf.get_hcore(pm)
        vj, vk = (
            scf.hf.dot_eri_dm(eri, Dc, hermi=1)
            if C_core.shape[1]
            else (0 * hcore, 0 * hcore)
        )
        h_eff = hcore + 2 * vj - vk  # core electrons folded in
        const = pm.energy_nuc() + np.einsum("ab,ab", Dc, hcore + h_eff)
        L = cholesky(ao2mo.restore(4, eri, pm.nao), tol)  # AO pairs mu >= nu
        n = C_act.shape[1]
        B = _ao2mo.nr_e2(
            L, np.asarray(C_act, order="F"), (0, n, 0, n), aosym="s2", mosym="s1"
        )
        return cls(const, C_act.T @ h_eff @ C_act, B.reshape(-1, n, n))

    @classmethod
    def from_tequila(cls, mol, tol=1e-8, source="auto"):
        """Build from a molecule, in its current active orbitals.

        ``source`` is ``"auto"`` for the Cholesky vectors the molecule stores (large molecules, see
        ``cholesky_tolerance`` of ``sun.Molecule``; ``tol`` is not used) or else its integrals,
        ``"tensor"`` for its integrals (memory :math:`N^4`), or ``"pyscf"`` to recompute them with
        PySCF from geometry and basis.
        """
        im = mol.integral_manager
        if source == "auto" and isinstance(im.two_body_integrals, CholeskyTensor):
            c, h, L = im.get_cholesky_integrals()
            return cls(c, h, L.vectors)
        if source in ("auto", "tensor"):
            c, h, g = mol.get_integrals(ordering="mulliken")
            return cls.from_tensor(c, h, getattr(g, "elems", g), tol)
        from pyscf import gto

        p = mol.parameters
        pm = gto.M(
            atom=p.get_geometry(),
            basis=p.basis_set,
            charge=p.charge,
            unit="angstrom",
            verbose=0,
        )
        C = np.asarray(im.orbital_coefficients, float)
        act, core = (
            list(im.active_space.active_orbitals),
            list(im.active_space.frozen_reference_orbitals),
        )
        return cls.from_pyscf(pm, C[:, core], C[:, act], tol)

    def in_orbitals(self, U):
        """Return the integrals rotated to the orbitals ``U`` (columns)."""
        Bp = np.empty((self.n, len(self.B), self.n))
        for c in range(0, len(self.B), _BLOCK):
            Bp[:, c : c + _BLOCK] = (U.T @ self.B[c : c + _BLOCK] @ U).transpose(
                1, 0, 2
            )
        return Rotated(self.const, U.T @ self.h @ U, Bp)


class Rotated:
    """Integrals in the current orbitals, as far as the method needs them.

    ``h``, ``J[p, q] = (pp|qq)``, ``K[p, q] = (pq|qp)`` and contractions of the Cholesky vectors
    ``Bp[p, L, q]`` (vector ``L``, element ``p q``).
    """

    def __init__(self, const, h, Bp):
        self.const, self.h, self.Bp, self.n = const, h, Bp, len(h)
        self.d = np.einsum("pLp->Lp", Bp).copy()  # (L|pp)
        self.J = self.d.T @ self.d
        self.K = np.einsum("pLq,pLq->pq", Bp, Bp)

    def coulomb(self, v):
        """Return ``sum_r v_r (pq|rr)``."""
        return np.einsum("pLq,L->pq", self.Bp, self.d @ v)

    def exchange(self, v):
        """Return ``sum_r v_r (pr|rq)``."""
        X = np.zeros((self.n, self.n))
        for c in range(0, self.Bp.shape[1], _BLOCK):
            b = self.Bp[:, c : c + _BLOCK]
            X += (b * v).reshape(self.n, -1) @ b.reshape(self.n, -1).T
        return X

    def _column(self, rows, V):
        rows = np.arange(self.n)[
            rows
        ]  # Bp[r] one at a time: Bp[rows] would copy all vectors
        return np.array([V[:, k] @ self.Bp[r] for k, r in enumerate(rows)]).T

    def column_coulomb(self, idx):
        """Return ``(pq|rr)`` with ``r = idx[q]``, zero where ``idx[q] < 0``."""
        r = np.where(idx >= 0, idx, 0)
        return self._column(slice(None), self.d[:, r]) * (idx >= 0)[None, :]

    def column_exchange(self, idx):
        """Return ``(pr|rq)`` with ``r = idx[q]``, zero where ``idx[q] < 0``."""
        r = np.where(idx >= 0, idx, 0)
        return self._column(r, self.Bp[r, :, np.arange(self.n)].T) * (idx >= 0)[None, :]


# =============================================================================
#  read-out of the angles and energy
# =============================================================================


def pair_model(I, st):
    """Return the pair energies, pair-pair interactions (0 inside a bond) and hoppings."""
    return 2 * np.diag(I.h) + np.diag(I.J), (4 * I.J - 2 * I.K) * st.w, I.K


def readout(I, st, tol=1e-10, max_sweeps=100):
    """Return the read-out angles, one per bond, iterated bond by bond until converged."""
    eps, U, t = pair_model(I, st)
    occ = np.zeros(st.n)
    occ[st.lone] = 1.0
    theta = np.zeros(len(st.bonds))
    for _ in range(max_sweeps):
        old = theta.copy()
        for m, (i, j) in enumerate(st.bonds):
            theta[m] = -np.arctan2(2 * t[i, j], eps[j] - eps[i] + (U[j] - U[i]) @ occ)
            occ[i], occ[j] = np.cos(theta[m] / 2) ** 2, np.sin(theta[m] / 2) ** 2
        if np.abs(theta - old).max() < tol:
            break
    return theta


def spa_energy(I, st, theta):
    """Return the SPA energy at the angles ``theta``."""
    eps, U, t = pair_model(I, st)
    occ, hop = st.occupations(theta)
    i, j = st.bonds.T
    return I.const + eps @ occ + 0.5 * occ @ U @ occ + t[i, j] @ hop[i]


# =============================================================================
#  read-out of the pair rotations
# =============================================================================


def pair_readouts(I, st, theta):
    """Return ``p, q, E`` with ``E(x)[k]`` the energy terms that contain orbital ``p[k]`` or ``q[k]``.

    ``E`` is evaluated after the rotation ``p -> c p - s q``, ``q -> s p + c q`` (``c, s = cos x, sin x``)
    at fixed angles, exactly for every ``x``. Only integrals with ``p`` or ``q`` change, e.g.
    ``(p'p'|rr) = c^2 (pp|rr) - 2cs (pq|rr) + s^2 (qq|rr)``; the integrals of ``p`` and ``q`` alone
    are rotated directly.
    """
    n = st.n
    occ, hop = st.occupations(theta)
    h, J, K, par = I.h, I.J, I.K, st.partner
    # pair-local columns: the orbital itself, and its bond partner q'
    cJs, cJp, cXp = (
        I.column_coulomb(np.arange(n)),
        I.column_coulomb(par),
        I.column_exchange(par),
    )
    occ_par = np.where(par >= 0, occ[np.maximum(par, 0)], 0.0)
    # sums over all other pairs r (not q, not q'):  sum_r n_r (pq|rr),  sum_r n_r (pr|rq)
    SA = I.coulomb(occ) - occ[None, :] * cJs - occ_par[None, :] * cJp
    SX = I.exchange(occ) - occ[None, :] * cJs - occ_par[None, :] * cXp

    W = st.w * occ[None, :]
    p, q = np.triu_indices(n, 1)
    Wpq, Wqp = W[p, q], W[q, p]
    WJ, WK, WJx, WKx = (W * J).sum(1), (W * K).sum(1), W @ J, W @ K
    Jpp, Jqq, Jpq, Kpq = J[p, p], J[q, q], J[p, q], K[p, q]
    Apqp, Apqq = cJs[q, p], cJs[p, q]  # (pp|pq), (qq|pq)
    sJp = (
        WJ[p] - Wpq * Jpq,
        SA[q, p] - Wpq * Apqq,
        WJx[p, q] - Wpq * Jqq,
    )  # c^2, -2cs, s^2
    sKp = (WK[p] - Wpq * Kpq, SX[q, p] - Wpq * Apqq, WKx[p, q] - Wpq * Jqq)
    sJq = (
        WJx[q, p] - Wqp * Jpp,
        SA[p, q] - Wqp * Apqp,
        WJ[q] - Wqp * Jpq,
    )  # s^2, +2cs, c^2
    sKq = (WKx[q, p] - Wqp * Jpp, SX[p, q] - Wqp * Apqp, WK[q] - Wqp * Kpq)

    val = {
        (0, 0): Jpp,
        (2, 2): Jqq,
        (0, 2): Jpq,
        (2, 0): Jpq,
        (1, 1): Kpq,
        (0, 1): Apqp,
        (1, 0): Apqp,
        (2, 1): Apqq,
        (1, 2): Apqq,
    }
    blk = np.empty((len(p), 2, 2, 2, 2))  # integrals of p and q alone
    for a, b, c, d in itertools.product((0, 1), repeat=4):
        blk[:, a, b, c, d] = val[(a + b, c + d)]
    rp, rq = par[p], par[q]
    same = rp == q  # p, q are one bond
    vp, vq = (rp >= 0) & ~same, (rq >= 0) & ~same  # p (q) has another partner
    rp, rq = np.where(vp, rp, 0), np.where(vq, rq, 0)
    n_p, n_q = occ[p], occ[q]
    Xp, Xq = cXp[q, p], cXp[p, q]  # (pp'|p'q), (pq'|q'q)

    def E(x):
        c, s = np.cos(x), np.sin(x)
        R = np.array([[c, s], [-s, c]])
        b = np.einsum("ka,lb,mc,nd,Pklmn->Pabcd", R, R, R, R, blk, optimize=True)
        hp = c * c * h[p, p] - 2 * c * s * h[p, q] + s * s * h[q, q]
        hq = s * s * h[p, p] + 2 * c * s * h[p, q] + c * c * h[q, q]
        Jp = c * c * sJp[0] - 2 * c * s * sJp[1] + s * s * sJp[2]
        Kp = c * c * sKp[0] - 2 * c * s * sKp[1] + s * s * sKp[2]
        Jq = s * s * sJq[0] + 2 * c * s * sJq[1] + c * c * sJq[2]
        Kq = s * s * sKq[0] + 2 * c * s * sKq[1] + c * c * sKq[2]
        e = n_p * (2 * hp + b[:, 0, 0, 0, 0] + 4 * Jp - 2 * Kp)  # pair on p
        e += n_q * (2 * hq + b[:, 1, 1, 1, 1] + 4 * Jq - 2 * Kq)  # pair on q
        e += (
            Wpq * n_p * (4 * b[:, 0, 0, 1, 1] - 2 * b[:, 0, 1, 1, 0])
        )  # pairs on p and q
        e += same * hop[p] * b[:, 0, 1, 1, 0]  # hopping inside the bonds
        e += vp * hop[p] * (c * c * K[p, rp] - 2 * c * s * Xp + s * s * K[q, rp])
        e += vq * hop[q] * (s * s * K[p, rq] + 2 * c * s * Xq + c * c * K[q, rq])
        return e

    return p, q, E


_X5 = np.arange(5) * np.pi / 5
_FOURIER = np.linalg.inv(
    np.array(
        [[1, np.cos(2 * x), np.sin(2 * x), np.cos(4 * x), np.sin(4 * x)] for x in _X5]
    )
)


def pair_slopes(I, st, theta):
    """Return ``p, q``, the slope ``G`` and the curvature ``H`` of every pair rotation from five read-outs."""
    p, q, E = pair_readouts(I, st, theta)
    _, a2, b2, a4, b4 = _FOURIER @ np.array([E(x) for x in _X5])
    return p, q, 2 * b2 + 4 * b4, -4 * a2 - 16 * a4


# =============================================================================
#  the method
# =============================================================================


def _direction(G, Hc, S, Y):
    """Return ``-G/Hc``, or with stored steps ``S`` and slope changes ``Y`` the L-BFGS direction from ``Hc``."""
    q, alphas = G.copy(), []
    for s, y in zip(reversed(S), reversed(Y)):
        a = (s @ q) / (y @ s)
        alphas.append(a)
        q -= a * y
    q = q / Hc * ((S[-1] @ Y[-1]) / (Y[-1] @ (Y[-1] / Hc)) if S else 1.0)
    for s, y, a in zip(S, Y, reversed(alphas)):
        q += s * (a - (y @ q) / (y @ s))
    return -q


@dataclass
class Result:
    """Result of ``spa_breathing_orbitals``.

    Attributes
    ----------
    energy : float
        SPA energy with breathing orbitals.
    energy_start : float
        SPA energy in the start orbitals.
    angles : numpy.ndarray
        Read-out angles, one per bond, in the order of the edges.
    U : numpy.ndarray
        Final orbitals (columns) in the orbitals of the input molecule.
    edges : list of tuple
        The edges of the structure.
    steps : int
        Energy evaluations after the start.
    slope : float
        Largest slope :math:`|G_{pq}|` at the end.
    history : list of tuple
        ``(step, t, energy, accepted)`` of every step.
    time : float
        Wall time in seconds.
    time_integrals : float
        Wall time of the Cholesky decomposition, part of ``time``.
    mol : QuantumChemistryBase, optional
        Input molecule, None if an ``Integrals`` object was passed.
    """

    energy: float
    energy_start: float
    angles: np.ndarray
    U: np.ndarray
    edges: list
    steps: int
    slope: float
    history: list = field(default_factory=list)
    time: float = 0.0
    time_integrals: float = 0.0
    mol: object = None

    @property
    def molecule(self):
        """QuantumChemistryBase: the input molecule in the final orbitals."""
        return self.mol.transform_orbitals(self.U)

    @property
    def variables(self):
        """dict: the angles as variables of ``mol.make_ansatz(name="SPA", edges=edges)``."""
        import tequila as tq

        bonds = [e for e in self.edges if len(e) == 2]
        return {
            tq.assign_variable((e, "D", None)): float(t)
            for e, t in zip(bonds, self.angles)
        }


def spa_breathing_orbitals(
    mol,
    edges,
    frame=None,
    tol=1e-8,
    gtol=1e-5,
    max_steps=500,
    memory=0,
    cap=0.35,
    h_min=0.02,
    verbose=False,
):
    """Compute the SPA energy of one structure with read-out angles and breathing orbitals.

    See the module docstring for the method.

    Parameters
    ----------
    mol : QuantumChemistryBase or Integrals
        Molecule whose active orbitals the edges refer to (e.g. from
        ``sun.CLPO.generate_CLPO_molecule_edges``), or an ``Integrals`` object.
    edges : list of tuple
        ``(i, j)`` is a bond, ``(i,)`` a lone pair; orbitals in no edge stay empty.
    frame : None, str or numpy.ndarray, optional
        Start orbitals: None for the orbitals of ``mol``, ``"bond"`` for the bond frame of the edges
        (atom-centred orbitals), or an orthogonal matrix. Default is None.
    tol : float, optional
        Threshold of the Cholesky decomposition of the integrals. Default is 1e-8.
    gtol : float, optional
        Stop when the largest slope :math:`|G_{pq}|` is below ``gtol`` (Hartree/rad). Default is 1e-5.
    max_steps : int, optional
        Largest number of energy evaluations. Default is 500.
    memory : int, optional
        0 for the step :math:`-t G_{pq} / H_{pq}`, ``m > 0`` for L-BFGS with the last ``m`` steps on
        top of it. Default is 0.
    cap : float, optional
        Largest rotation angle of one step (rad). Default is 0.35.
    h_min : float, optional
        Smallest curvature used for the step. Default is 0.02.
    verbose : bool, optional
        Print the energy of every step. Default is False.

    Returns
    -------
    Result
        Energy, angles, orbitals and convergence data.

    Raises
    ------
    ValueError
        If the edges do not hold all the electrons of ``mol``, or an edge has more than two orbitals.

    See Also
    --------
    optimize_orbitals : Orbital optimization around a general circuit with PySCF CASSCF.

    Examples
    --------
    >>> mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="pyscf")
    >>> mol, edges = sun.CLPO.generate_CLPO_molecule_edges(mol)
    >>> res = sun.spa_breathing_orbitals(mol, edges)
    >>> print(res.energy_start, res.energy)
    """
    t0 = time.perf_counter()
    ints = mol if isinstance(mol, Integrals) else Integrals.from_tequila(mol, tol)
    t_int = time.perf_counter() - t0
    n = ints.n
    st = Structure(edges, n)
    if (
        not isinstance(mol, Integrals)
        and 2 * (len(st.bonds) + len(st.lone)) != mol.n_electrons
    ):
        raise ValueError(f"{len(st.edges)} edges for {mol.n_electrons} electrons")
    U = (
        bond_frame(st.edges, n)
        if isinstance(frame, str)
        else (np.eye(n) if frame is None else np.asarray(frame, float))
    )

    def evaluate(U):
        I = ints.in_orbitals(U)
        theta = readout(I, st)
        return I, theta, spa_energy(I, st, theta)

    I, theta, E = evaluate(U)
    res = Result(
        E,
        E,
        theta,
        U,
        st.edges,
        0,
        0.0,
        mol=None if isinstance(mol, Integrals) else mol,
    )
    p, q, G, H = pair_slopes(I, st, theta)
    del I  # G and H hold all a step needs: one set of rotated vectors at a time
    t, fails, k, retry, S, Y = 1.0, 0, 0, False, [], []
    if verbose:
        print(
            f"  start      E = {E:.8f}  largest slope {np.abs(G).max():.1e}", flush=True
        )
    while k < max_steps and np.abs(G).max() >= gtol and fails < 12:
        k += 1
        Hc = np.maximum(np.abs(H), h_min)
        d = _direction(G, Hc, S, Y)  # -G/H: every rotation to its own minimum
        if G @ d >= 0:  # memory misleads: forget it
            S, Y, d = [], [], -G / Hc
        slope = G @ d
        if S and not retry:
            t = 1.0
        t = min(t, cap / np.abs(d).max())
        kappa = np.zeros((n, n))
        kappa[p, q] = t * d
        U_new = U @ expm(kappa - kappa.T)
        I_new, th_new, E_new = evaluate(U_new)
        curv = (E_new - E - slope * t) / t**2  # parabola through E, slope, E_new
        t_best = -slope / (2 * curv) if curv > 0 else 3 * t
        ok = E_new < E
        res.history.append((k, t, E_new, ok))
        if ok:
            G_old = G
            U, theta, E = U_new, th_new, E_new
            p, q, G, H = pair_slopes(I_new, st, theta)
            if memory and (t * d) @ (G - G_old) > 1e-14:
                S, Y = (S + [t * d])[-memory:], (Y + [G - G_old])[-memory:]
            t, fails, retry = float(np.clip(t_best, 0.3 * t, 3 * t)), 0, False
        else:
            t, fails, retry = max(min(t_best, 0.5 * t), 0.1 * t), fails + 1, True
            if fails >= 4:
                S, Y = [], []
        del I_new
        if verbose:
            status = "" if ok else "(uphill, discarded)"
            print(
                f"  step {k:3d}  t = {res.history[-1][1]:.3f}  E = {E_new:.8f}"
                f"  largest slope {np.abs(G).max():.1e}  {status}",
                flush=True,
            )
    res.energy, res.angles, res.U, res.steps, res.slope = (
        E,
        theta,
        U,
        k,
        float(np.abs(G).max()),
    )
    res.time, res.time_integrals = time.perf_counter() - t0, t_int
    return res
