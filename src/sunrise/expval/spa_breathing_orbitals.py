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

The integrals come from ``mol.get_stored_integrals`` in the form the molecule stores them (for
large molecules Cholesky vectors, chosen automatically when the molecule is created) and are
handled only through the integral functions of ``IntegralManager``. The angles and the SPA
energy are those of ``sunrise.valence_bond.fastspa``.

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

from sunrise.molecules.qubit_base.chemistry_tools import IntegralManager
from sunrise.valence_bond.fastspa.spa_classical_solver import _readout, spa_energy


class Structure:
    """Electron pairs of one structure: bonds ``(i, j)`` and lone pairs ``(i,)``.

    Orbitals in no edge stay empty.

    Parameters
    ----------
    edges : list of tuple of int
        Bonds ``(i, j)`` and lone pairs ``(i,)``.
    n : int
        Number of orbitals.

    Attributes
    ----------
    edges : list of tuple of int
        The edges, as given.
    bonds : numpy.ndarray
        Bonds, shape (n_bonds, 2).
    lone : numpy.ndarray
        Lone-pair orbitals, shape (n_lone,).
    partner : numpy.ndarray
        Other orbital of the bond of every orbital, -1 if it is in no bond, shape (n,).
    w : numpy.ndarray
        1 for two orbitals in different pairs, 0 for the same orbital or the same bond,
        shape (n, n).

    Raises
    ------
    ValueError
        If an edge has more than two orbitals.
    """

    def __init__(self, edges, n):
        """See the class docstring."""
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
        """Return the pair occupation of every orbital and the hopping weight of its bond.

        Parameters
        ----------
        theta : numpy.ndarray
            Angle of every bond, shape (n_bonds,).

        Returns
        -------
        occ : numpy.ndarray
            Pair occupation of every orbital, shape (n,).
        hop : numpy.ndarray
            ``sin(theta)`` of the bond of every orbital, 0 outside bonds, shape (n,).
        """
        occ, hop = np.zeros(self.n), np.zeros(self.n)
        occ[self.lone] = 1.0
        i, j = self.bonds.T
        occ[i], occ[j] = np.cos(theta / 2) ** 2, np.sin(theta / 2) ** 2
        hop[i] = hop[j] = np.sin(theta)
        return occ, hop


def bond_frame(edges, n):
    """Return the bond frame of the edges as orthogonal matrix.

    Column i is ``(phi_i + phi_j)/sqrt(2)`` and column j is ``(phi_j - phi_i)/sqrt(2)`` for every
    bond ``(i, j)``; the other orbitals are unchanged.

    Parameters
    ----------
    edges : list of tuple of int
        Bonds ``(i, j)`` and lone pairs ``(i,)``.
    n : int
        Number of orbitals.

    Returns
    -------
    numpy.ndarray
        Orbitals (columns) in the orbitals of the molecule, shape (n, n).
    """
    B, r = np.eye(n), np.sqrt(0.5)
    for e in edges:
        if len(e) == 2:
            B[np.ix_(e, e)] = [[r, -r], [r, r]]
    return B


class Rotated:
    """Integrals in the current orbitals.

    Parameters
    ----------
    const : float
        Constant term (nuclear repulsion and frozen core).
    h : numpy.ndarray
        One-body integrals, shape (n, n).
    g : NBodyTensor or CholeskyTensor
        Two-body integrals, as ``mol.get_stored_integrals`` gives them.

    Attributes
    ----------
    J, K : numpy.ndarray
        ``J[p, q] = (pp|qq)`` and ``K[p, q] = (pq|qp)``, see ``IntegralManager.pair_integrals``.
    """

    def __init__(self, const, h, g):
        """See the class docstring."""
        self.const, self.h, self.g = const, h, g
        self.J, self.K = IntegralManager.pair_integrals(g)


# =============================================================================
#  read-out of the angles and energy
# =============================================================================


def pair_model(I):
    """Return the hard-core boson model of the integrals.

    The same model as ``sunrise.valence_bond.fastspa.spa_classical_solver.hcb_model``, from
    integrals in any orbitals instead of those of a molecule.

    Parameters
    ----------
    I : Rotated
        Integrals in the current orbitals.

    Returns
    -------
    eps : numpy.ndarray
        On-site energies, shape (n,).
    U : numpy.ndarray
        Density-density interaction, zero diagonal, shape (n, n).
    hop : numpy.ndarray
        Pair hopping, zero diagonal, shape (n, n).
    """
    U, hop = 2 * (2 * I.J - I.K), I.K.copy()
    np.fill_diagonal(U, 0.0)
    np.fill_diagonal(hop, 0.0)
    return np.diag(I.J) + 2 * np.diag(I.h), U, hop


# =============================================================================
#  read-out of the pair rotations
# =============================================================================


def pair_readouts(I, st, theta):
    """Return the energy of every pair rotation as a function of its angle.

    For every orbital pair ``(p, q)``, ``E(x)`` holds the energy terms that contain ``p`` or ``q``
    after the rotation ``p -> c p - s q``, ``q -> s p + c q`` (``c, s = cos x, sin x``) at fixed
    pair angles, exactly for every ``x``. Only integrals with ``p`` or ``q`` change, e.g.
    ``(p'p'|rr) = c^2 (pp|rr) - 2cs (pq|rr) + s^2 (qq|rr)``; the integrals of ``p`` and ``q``
    alone are rotated directly.

    Parameters
    ----------
    I : Rotated
        Integrals in the current orbitals.
    st : Structure
        Electron pairs.
    theta : numpy.ndarray
        Angle of every bond, shape (n_bonds,).

    Returns
    -------
    p, q : numpy.ndarray
        Orbital pairs ``p < q``, shape (n_pairs,).
    E : callable
        ``E(x)`` returns the energy terms of every pair after its rotation by ``x``,
        shape (n_pairs,).
    """
    n = st.n
    occ, hop = st.occupations(theta)
    h, J, K, par = I.h, I.J, I.K, st.partner
    # pair-local columns: the orbital itself, and its bond partner q'; orbitals without a
    # partner take orbital 0, and every term with such a column is multiplied by 0
    cJs, cJp, cXp = (
        IntegralManager.column_coulomb(I.g, np.arange(n)),
        IntegralManager.column_coulomb(I.g, np.maximum(par, 0)),
        IntegralManager.column_exchange(I.g, np.maximum(par, 0)),
    )
    occ_par = np.where(par >= 0, occ[np.maximum(par, 0)], 0.0)
    # sums over all other pairs r (not q, not q'):  sum_r n_r (pq|rr),  sum_r n_r (pr|rq)
    SA = IntegralManager.coulomb(I.g, occ) - occ[None, :] * cJs - occ_par[None, :] * cJp
    SX = (
        IntegralManager.exchange(I.g, occ) - occ[None, :] * cJs - occ_par[None, :] * cXp
    )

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
    """Return the slope and curvature of every pair rotation from five read-outs.

    ``E(x)`` of ``pair_readouts`` is a Fourier series up to ``cos 4x, sin 4x``, so five angles fix
    it; slope and curvature at ``x = 0`` follow from its coefficients.

    Parameters
    ----------
    I : Rotated
        Integrals in the current orbitals.
    st : Structure
        Electron pairs.
    theta : numpy.ndarray
        Angle of every bond, shape (n_bonds,).

    Returns
    -------
    p, q : numpy.ndarray
        Orbital pairs ``p < q``, shape (n_pairs,).
    G, H : numpy.ndarray
        Slope and curvature of every pair rotation at ``x = 0``, shape (n_pairs,).
    """
    p, q, E = pair_readouts(I, st, theta)
    _, a2, b2, a4, b4 = _FOURIER @ np.array([E(x) for x in _X5])
    return p, q, 2 * b2 + 4 * b4, -4 * a2 - 16 * a4


# =============================================================================
#  the method
# =============================================================================


def _direction(G, Hc, S, Y):
    """Return the step direction.

    Without stored steps this is ``-G / Hc``, every rotation to the minimum of its own parabola;
    with stored steps it is the L-BFGS direction started from the pair curvatures ``Hc``.

    Parameters
    ----------
    G : numpy.ndarray
        Slopes, shape (n_pairs,).
    Hc : numpy.ndarray
        Pair curvatures, positive, shape (n_pairs,).
    S, Y : list of numpy.ndarray
        Last steps and the slope changes they caused, oldest first.

    Returns
    -------
    numpy.ndarray
        Step direction, shape (n_pairs,).
    """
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
        Wall time of ``mol.get_stored_integrals``, part of ``time``.
    mol : QuantumChemistryBase
        Input molecule.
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
    mol : QuantumChemistryBase
        Molecule whose active orbitals the edges refer to (e.g. from
        ``sun.CLPO.generate_CLPO_molecule_edges``). Its integrals come from
        ``mol.get_stored_integrals``.
    edges : list of tuple
        ``(i, j)`` is a bond, ``(i,)`` a lone pair; orbitals in no edge stay empty.
    frame : None, str or numpy.ndarray, optional
        Start orbitals: None for the orbitals of ``mol``, ``"bond"`` for the bond frame of the edges
        (atom-centred orbitals), or an orthogonal matrix. Default is None.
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
    c, h, g = mol.get_stored_integrals()
    t_int = time.perf_counter() - t0
    n = len(h)
    st = Structure(edges, n)
    bonds = [tuple(b) for b in st.bonds]
    if 2 * (len(st.bonds) + len(st.lone)) != mol.n_electrons:
        raise ValueError(f"{len(st.edges)} edges for {mol.n_electrons} electrons")
    U = (
        bond_frame(st.edges, n)
        if isinstance(frame, str)
        else (np.eye(n) if frame is None else np.asarray(frame, float))
    )

    def evaluate(U):
        I = Rotated(c, U.T @ h @ U, IntegralManager.transform_two_body_integrals(g, U))
        model = pair_model(I)
        theta = _readout(*model, bonds, st.lone, sweeps=100)
        return I, theta, spa_energy(*model, c, bonds, theta, st.lone)

    I, theta, E = evaluate(U)
    res = Result(
        energy=E,
        energy_start=E,
        angles=theta,
        U=U,
        edges=st.edges,
        steps=0,
        slope=0.0,
        mol=mol,
    )
    p, q, G, H = pair_slopes(I, st, theta)
    del I  # G and H hold all a step needs: one set of rotated integrals at a time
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
    res.energy, res.angles, res.U, res.steps = E, theta, U, k
    res.slope = float(np.abs(G).max())
    res.time, res.time_integrals = time.perf_counter() - t0, t_int
    return res
