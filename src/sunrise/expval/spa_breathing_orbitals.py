"""
spa_breathing_orbitals.py -- SPA with read-out angles and breathing orbitals

One structure (graph) of electron pairs, one SPA state in the orbitals U.
Pair of the bond e = (i, j):  cos(theta_e/2) |ii> + sin(theta_e/2) |jj>.
Angles and orbitals follow from read-outs alone; nothing is optimised
numerically and no circuit is evaluated.

    1. angles     theta_e = -atan2(2 t_ij, dE_e), bond by bond until converged
    2. pairs      the energy of a rotation of two orbitals (p, q) by x, at fixed
                  angles, is exactly
                      E_pq(x) = a0 + a2 cos 2x + b2 sin 2x + a4 cos 4x + b4 sin 4x .
                  Five read-outs per pair give its slope and curvature at x = 0:
                      G_pq = 2 b2 + 4 b4 ,      H_pq = -4 a2 - 16 a4
    3. step       kappa_pq = -t G_pq / H_pq ,   U <- U exp(kappa)
                  every rotation aims at the minimum of its own parabola
                  (step length lambda_pq = t / H_pq)
    4. factor t   t = 1 at the start; after every step t becomes the minimum of
                  the parabola through the energy before, its slope and the
                  energy after the step.  An uphill step is discarded.
    repeat 1-4 until the largest slope |G_pq| is below gtol

Option memory > 0: the step also uses how the slopes changed in the last
`memory` steps (L-BFGS started from the pair curvatures).  This helps when
several rotations have to move together, which single-pair curvatures cannot
see (2a-2b_end: 33 instead of about 200 evaluations).

Integrals: Cholesky vectors, (pq|rs) = sum_L B[L,p,q] B[L,r,s].  They are
rotated in every step, O(N_L N^3); no four-index transformation.

    from spa_breathing_orbitals import spa_breathing_orbitals
    res = spa_breathing_orbitals(mol, edges)             # mol: tequila molecule
    res = spa_breathing_orbitals(mol, edges, frame="bond")   # atom-centred start orbitals
    res.energy, res.angles, res.U, res.steps

    U_c = res.molecule.make_ansatz(name="SPA", edges=edges)   # the circuit of the result
    tq.simulate(tq.ExpectationValue(U_c, res.molecule.make_hamiltonian()), res.variables)

Needs numpy and scipy; pyscf for molecules with more than 60 orbitals.
"""

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm


class Structure:
    """edges: (i, j) a bond, (i,) a lone pair; orbitals in no edge are empty"""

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
        """pair occupation n_p of every orbital and sin(theta) of its bond"""
        occ, hop = np.zeros(self.n), np.zeros(self.n)
        occ[self.lone] = 1.0
        i, j = self.bonds.T
        occ[i], occ[j] = np.cos(theta / 2) ** 2, np.sin(theta / 2) ** 2
        hop[i] = hop[j] = np.sin(theta)
        return occ, hop


def bond_frame(edges, n):
    """(phi_i + phi_j)/sqrt2 in column i, (phi_j - phi_i)/sqrt2 in column j"""
    B, r = np.eye(n), np.sqrt(0.5)
    for e in edges:
        if len(e) == 2:
            B[np.ix_(e, e)] = [[r, -r], [r, r]]
    return B


# =============================================================================
#  integrals: Cholesky vectors
# =============================================================================


def cholesky(M, tol):
    """pivoted Cholesky decomposition of a symmetric positive matrix:
    M = L^T L with every element exact to tol.  -> L (vectors, dimension)"""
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


class Integrals:
    """Integrals in the start orbitals: constant (nuclear repulsion and frozen
    core), one-electron matrix h and Cholesky vectors B[L, p, q]."""

    def __init__(self, const, h, B):
        self.const, self.h, self.B, self.n = float(const), np.asarray(h), B, len(h)

    @classmethod
    def from_tensor(cls, const, h, g, tol=1e-8):
        """from the two-electron integrals g[p,q,r,s] = (pq|rs) (small systems)"""
        n = len(h)
        return cls(
            const,
            h,
            cholesky(np.asarray(g).reshape(n * n, n * n), tol).reshape(-1, n, n),
        )

    @classmethod
    def from_pyscf(cls, pm, C_core, C_act, tol=1e-8, eri=None):
        """from a pyscf molecule and orbital coefficients (frozen core, active).
        eri: AO integrals if they exist already (e.g. mf._eri of an RHF run).
        The Cholesky decomposition runs in memory: up to about 170 basis functions."""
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
        """from a tequila molecule, in its current (active) orbitals.
        source "tensor": integrals from tequila (any molecule, memory N^4);
        "pyscf": recomputed with pyscf from geometry and basis (large molecules);
        "auto": tensor up to 60 orbitals, else pyscf."""
        if source == "tensor" or (source == "auto" and mol.n_orbitals <= 60):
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
        im = mol.integral_manager
        C = np.asarray(im.orbital_coefficients, float)
        act, core = (
            list(im.active_space.active_orbitals),
            list(im.active_space.frozen_reference_orbitals),
        )
        return cls.from_pyscf(pm, C[:, core], C[:, act], tol)

    def in_orbitals(self, U):
        """rotate h and the vectors to the orbitals U (columns)"""
        n = self.n
        T = (self.B.reshape(-1, n) @ U).reshape(-1, n, n)
        Bp = (U.T @ T.transpose(1, 0, 2).reshape(n, -1)).reshape(n, -1, n)
        return Rotated(self.const, U.T @ self.h @ U, Bp)


class Rotated:
    """All the method needs in the current orbitals, each an N x N matrix:
    h, J_pq = (pp|qq), K_pq = (pq|qp), and four contractions of the vectors
    Bp[p, L, q] (= vector L, element p q)."""

    def __init__(self, const, h, Bp):
        self.const, self.h, self.Bp, self.n = const, h, Bp, len(h)
        self.d = np.einsum("pLp->Lp", Bp).copy()  # (L|pp)
        self.J = self.d.T @ self.d
        self.K = np.einsum("pLq,pLq->pq", Bp, Bp)

    def coulomb(self, v):
        """sum_r v_r (pq|rr)"""
        return np.einsum("pLq,L->pq", self.Bp, self.d @ v)

    def exchange(self, v):
        """sum_r v_r (pr|rq)"""
        return (self.Bp * v).reshape(self.n, -1) @ self.Bp.reshape(self.n, -1).T

    def _column(self, rows, V):
        return np.matmul(V.T[:, None, :], self.Bp[rows])[:, 0, :].T

    def column_coulomb(self, idx):
        """(pq|rr) with r = idx[q]; zero where idx[q] < 0"""
        r = np.where(idx >= 0, idx, 0)
        return self._column(slice(None), self.d[:, r]) * (idx >= 0)[None, :]

    def column_exchange(self, idx):
        """(pr|rq) with r = idx[q]; zero where idx[q] < 0"""
        r = np.where(idx >= 0, idx, 0)
        return self._column(r, self.Bp[r, :, np.arange(self.n)].T) * (idx >= 0)[None, :]


# =============================================================================
#  read-out of the angles and energy
# =============================================================================


def pair_model(I, st):
    """pair energy eps_p, pair-pair interaction U_pq (0 inside a bond), hopping t_pq"""
    return 2 * np.diag(I.h) + np.diag(I.J), (4 * I.J - 2 * I.K) * st.w, I.K


def readout(I, st, tol=1e-10, max_sweeps=100):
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
    eps, U, t = pair_model(I, st)
    occ, hop = st.occupations(theta)
    i, j = st.bonds.T
    return I.const + eps @ occ + 0.5 * occ @ U @ occ + t[i, j] @ hop[i]


# =============================================================================
#  read-out of the pair rotations
# =============================================================================


def pair_readouts(I, st, theta):
    """-> p, q, E:  E(x)[k] = all energy terms that contain orbital p[k] or q[k]
    after the rotation p -> c p - s q, q -> s p + c q (c, s = cos x, sin x) at
    fixed angles, exact for every x.  Only integrals with p or q change:
        (p'p'|rr) = c^2 (pp|rr) - 2cs (pq|rr) + s^2 (qq|rr)
        (p'r|rp') = c^2 (pr|rp) - 2cs (pr|rq) + s^2 (qr|rq)        (q' likewise)
    and the integrals of p and q alone are rotated directly."""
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
    """slope G_pq and curvature H_pq of every pair rotation from five read-outs"""
    p, q, E = pair_readouts(I, st, theta)
    _, a2, b2, a4, b4 = _FOURIER @ np.array([E(x) for x in _X5])
    return p, q, 2 * b2 + 4 * b4, -4 * a2 - 16 * a4


# =============================================================================
#  the method
# =============================================================================


def _direction(G, Hc, S, Y):
    """-G/Hc; with stored steps S and slope changes Y the L-BFGS direction that
    starts from the pair curvatures Hc"""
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
    energy: float  # SPA energy with breathing orbitals
    energy_start: float  # SPA energy in the start orbitals
    angles: np.ndarray  # read-out angles, one per bond (edge order)
    U: np.ndarray  # orbitals (columns) in the orbitals of the input
    edges: list
    steps: int  # energy evaluations after the start
    slope: float  # largest |G_pq| at the end
    history: list = field(default_factory=list)  # (step, t, energy, accepted)
    time: float = 0.0
    time_integrals: float = 0.0  # Cholesky decomposition, part of time
    mol: object = None

    @property
    def molecule(self):
        """the tequila molecule in the final orbitals"""
        return self.mol.transform_orbitals(self.U)

    @property
    def variables(self):
        """angles as variables of mol.make_ansatz(name="SPA", edges=edges)"""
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
    """SPA energy of one structure with read-out angles and breathing orbitals.

    mol        tequila molecule (edges in its active orbitals) or an Integrals object
    frame      None: orbitals of mol (e.g. CLPO); "bond": bond frame of the edges
               (atom-centred orbitals); or an orthogonal matrix
    tol        threshold of the Cholesky decomposition of the integrals
    gtol       stop when the largest slope |G_pq| is below gtol (Eh/rad)
    max_steps  energy evaluations at most (max_steps=1: a single step)
    memory     0: kappa_pq = -t G_pq / H_pq (the method as described);
               m > 0: L-BFGS with the last m steps on top of it
    cap        largest rotation angle of one step (rad)
    h_min      smallest curvature used for the step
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
            U, I, theta, E = U_new, I_new, th_new, E_new
            p, q, G, H = pair_slopes(I, st, theta)
            if memory and (t * d) @ (G - G_old) > 1e-14:
                S, Y = (S + [t * d])[-memory:], (Y + [G - G_old])[-memory:]
            t, fails, retry = float(np.clip(t_best, 0.3 * t, 3 * t)), 0, False
        else:
            t, fails, retry = max(min(t_best, 0.5 * t), 0.1 * t), fails + 1, True
            if fails >= 4:
                S, Y = [], []
        if verbose:
            print(
                "  step {:3d}  t = {:.3f}  E = {:.8f}  largest slope {:.1e}  {}".format(
                    k,
                    res.history[-1][1],
                    E_new,
                    np.abs(G).max(),
                    "" if ok else "(uphill, discarded)",
                ),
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
