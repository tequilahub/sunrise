"""Fermi-Hubbard chain from one- and two-body integrals, no geometry needed.

H = -t sum_<ij>,s (a+_is a_js + h.c.) + U sum_i n_i,up n_i,down
on an open chain of L sites at half filling, as a fermionic sunrise molecule.
SPA with orbital optimization pairs neighbouring sites; the script prints the energy and the
double occupancy per site, which the repulsion U lowers from 1/4 (uncorrelated) towards 0.
The same Hamiltonian and the double occupancy are also written with creation and annihilation
operators (OpenFermion) and evaluated on the optimized circuit.
"""

import numpy as np
import openfermion as of

import sunrise as sun

L, t, U = 6, 1.0, 4.0


def molecule(U):
    """Hubbard chain as a fermionic molecule: h_ij = -t for neighbours, (ii|ii) = U."""
    h = np.zeros((L, L))
    for i in range(L - 1):
        h[i, i + 1] = h[i + 1, i] = -t
    g = np.zeros((L, L, L, L))
    for i in range(L):
        g[i, i, i, i] = U  # chemist ordering
    return sun.Molecule(
        one_body_integrals=h,
        two_body_integrals=g,
        ordering="chem",
        n_electrons=L,
        nature="f",
    )


mol = molecule(U)
circuit = mol.make_ansatz("SPA", edges=[(0, 1), (2, 3), (4, 5)])
result = sun.optimize_orbitals(molecule=mol, circuit=circuit, silent=True)

e_hf, e_exact = mol.compute_energy("hf"), mol.compute_energy("fci")


def expectation(op):
    """<op> in the optimized state, for an operator on site spin orbitals (0up, 0down, 1up, ...)."""
    rotated = of.get_interaction_operator(op, n_qubits=2 * L)
    # sites -> optimized orbitals, each spin rotated alike
    C = np.kron(result.mo_coeff, np.eye(2))
    rotated.rotate_basis(C, transpose=True)
    E = sun.ExpectationValue(
        U=result.U, H=of.get_fermion_operator(rotated), mol=result.molecule
    )
    return sun.simulate(E, variables=result.variables)


H_op = of.fermi_hubbard(1, L, t, U, periodic=False)
docc_op = sum(
    of.FermionOperator(f"{2 * i}^ {2 * i} {2 * i + 1}^ {2 * i + 1}") for i in range(L)
)
e_op, docc = expectation(H_op), expectation(docc_op) / L
# exact double occupancy dE/dU (Hellmann-Feynman), by finite differences of FCI
docc_exact = (
    (
        molecule(U + 1e-4).compute_energy("fci")
        - molecule(U - 1e-4).compute_energy("fci")
    )
    / 2e-4
    / L
)

print(f"{L}-site Hubbard chain, U/t = {U / t:.0f}, half filling, {2 * L} spin orbitals")
print(
    f"energy        SPA {result.energy:.5f}   exact {e_exact:.5f}   Hartree-Fock {e_hf:.5f}"
)
print(
    f"correlation energy recovered by SPA: {(result.energy - e_hf) / (e_exact - e_hf):.0%}"
)
print(f"energy from the operator Hamiltonian {e_op:.5f}")
print(
    f"double occupancy per site   SPA {docc:.3f}   exact {docc_exact:.3f}   uncorrelated 0.250"
)
