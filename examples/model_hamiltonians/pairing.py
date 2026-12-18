"""Reduced BCS (Richardson) pairing model from one- and two-body integrals.

H = sum_p eps_p n_p - g sum_pq P+_p P_q, with eps_p = p * d and P+_p = a+_p,up a+_p,down,
for M levels at half filling. H only moves whole pairs, so every orbital can be a hard-core
boson in a hybrid molecule: M qubits for M levels instead of 2M. The script prints the energy
and the pair occupation of each level: the pairing interaction spreads the pairs over the
levels around the Fermi level, instead of filling the lowest M/2 levels.
"""

from itertools import combinations

import numpy as np
import tequila as tq

import sunrise as sun

M, d, g = 8, 1.0, 0.5
eps = d * np.arange(M)
G = np.zeros((M, M, M, M))
for p in range(M):
    for q in range(M):
        G[p, q, p, q] = -g  # (pq|pq) in chemist ordering gives -g P+_p P_q


def exact():
    """Ground state energy and pair occupations by diagonalization in the space of pair configurations."""
    states = list(combinations(range(M), M // 2))  # occupied levels
    index = {s: i for i, s in enumerate(states)}
    H = np.diag([sum(2 * eps[p] - g for p in s) for s in states])
    for s in states:
        for p in s:
            for q in set(range(M)) - set(s):  # move the pair from p to q
                H[index[tuple(sorted(set(s) - {p} | {q}))], index[s]] -= g
    e, v = np.linalg.eigh(H)
    return e[0], [
        sum(v[i, 0] ** 2 for s, i in index.items() if p in s) for p in range(M)
    ]


mol = sun.Molecule(
    one_body_integrals=np.diag(eps),
    two_body_integrals=G,
    ordering="chem",
    n_electrons=M,
    nature="h",
    select="B" * M,
)
H = mol.make_hamiltonian()
circuit = mol.make_ansatz("UpCCGD")
result = tq.minimize(tq.ExpectationValue(H=H, U=circuit), silent=True)
mol.compute_rdms(U=circuit, variables=result.variables)
pairs = np.diag(mol.rdm1) / 2  # spin-free 1-RDM: 2 particles per occupied level

e_exact, pairs_exact = exact()
e_unpaired = sum(2 * eps[: M // 2]) - g * M // 2  # lowest M/2 levels filled
print(
    f"pairing model, {M} levels, g/d = {g / d}, {M // 2} pairs: {H.n_qubits} qubits ({2 * M} with Jordan-Wigner)"
)
print(
    f"energy        UpCCGD {result.energy:.6f}   exact {e_exact:.6f}   lowest levels filled {e_unpaired:.6f}"
)
print("pairs per level  UpCCGD " + " ".join(f"{n:.3f}" for n in pairs))
print("                 exact  " + " ".join(f"{n:.3f}" for n in pairs_exact))
print(
    "                 g = 0  " + " ".join(f"{float(p < M // 2):.3f}" for p in range(M))
)
