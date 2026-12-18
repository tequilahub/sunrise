"""Real-time evolution e^{-iHt} of the Hartree-Fock state, exact on the fermionic simulators.

GenericFermionicOperation(G, theta) is the gate exp(-i * theta / 2 * G), so G = H and
theta = 2 t give e^{-iHt} (atomic units). The terms of H do not commute, which is fine:
the simulators exponentiate the whole H, not term by term.

What to expect: Hartree-Fock is a superposition of eigenstates of H, each picking up a
phase e^{-i E_k t}. The energy stays constant, but an observable that does not commute with H,
like the occupation of orbital 0, oscillates with the gaps E_k - E_l.
"""

import numpy as np
import scipy.sparse.linalg as spla
from openfermion import FermionOperator, get_sparse_operator

import sunrise as sun
from sunrise.expval import Braket

mol = sun.Molecule(
    geometry="H 0 0 0\nH 0 0 1.5\nH 0 0 3\nH 0 0 4.5",
    basis_set="sto-3g",
    nature="f",
    units="a",
)
H = mol.make_hamiltonian()
n0 = FermionOperator("0^ 0") + FermionOperator("1^ 1")  # electrons in orbital 0

# Hartree-Fock followed by e^{-iHt}, with theta = 2t
U = mol.prepare_reference() + sun.gates.GenericFermionicOperation(H, "theta")

# Dense reference: 2^8 Fock space, mode 0 is the most significant bit
hf = np.zeros(2**8)
hf[0b11110000] = 1.0

print("   t      <n0>   exact")
for t in range(0, 13, 2):
    E = Braket(ket=U, mol=mol, operator=n0)
    value = sun.simulate(E, {"theta": 2 * t}, backend="spex")
    psi = spla.expm_multiply(-1j * t * get_sparse_operator(H, 8), hf)
    exact = (psi.conj() @ get_sparse_operator(n0, 8) @ psi).real
    print(f"{t:4d}  {value:8.5f}  {exact:8.5f}")
