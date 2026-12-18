# fermionic_operations – fermionic circuits

Circuits written directly in terms of **fermionic gates** on spatial/spin orbitals, without fixing a qubit encoding. This keeps circuits compact and lets them run on fermionic simulators (see [`expval`](../expval)).

**Gates**
- `FermionicExcitation` – generic excitation $e^{-i\frac{\theta}{2} G}$ with $G = i(\prod_k a^\dagger_{q_k} a_{p_k} - \mathrm{h.c.})$ for the pairs $(p_k, q_k)$
- `UR(i, j)` – orbital rotation between spatial orbitals *i, j* (a Givens rotation)
- `UC(i, j)` – pair (electron-pair) excitation between *i, j*
- `UX`, `Givens`, `Phase`
- `FSwap(i, j)`, `PairFSwap(i, j)` – fermionic SWAP of two spin orbitals, or of two spatial orbitals with both spins
- `GenericFermionicOperation(G, theta)` – $e^{-i\frac{\theta}{2} G}$ for a custom generator $G$, see below
- `FCircuit` – container; `FCircuit.from_edges(n_orb, edges)` builds an SPA-type circuit.

An `FCircuit` has an `initial_state` (a tequila `QubitWaveFunction`, checked to conserve the particle number) and its gates.
The initial state can be given as a string such as `"1*|11001100>"`, an array, an `FCircuit` or `QCircuit` without free variables, or anything `QubitWaveFunction.convert_from` accepts.
**It must be in up-then-down ordering (reordered Jordan-Wigner)**, the format of the fermionic backends.
Without one, the backends start from Hartree-Fock. `U.to_qcircuit(mol)` compiles the circuit to a tequila `QCircuit` in the encoding and qubit ordering of a qubit or hybrid molecule, starting from Hartree-Fock too; the molecule is not changed.

```python
import sunrise as sun
from sunrise import gates

U = sun.FCircuit()
U.initial_state = "1*|11001100>"  # up-then-down: orbitals 0 and 1 doubly occupied
U += gates.UR(0, 1, "a") + gates.UR(2, 3, "b")
U += gates.UC(1, 2, "c") + gates.UC(0, 3, "d")
U += gates.FermionicExcitation(
    [(0, 4), (1, 5)], "e"
)  # interleaved indices: pair from orbital 0 to 2
U += gates.PairFSwap(0, 3)  # swap orbitals 0 and 3, both spins
```

**Custom generators**

`GenericFermionicOperation(G, theta)` takes an openfermion `FermionOperator` $G$ on interleaved spin orbitals (even up, odd down).
$G$ must be Hermitian, conserve the up and down electrons, and its terms (each with its Hermitian conjugate) must commute. Not on `tcc`.

```python
from openfermion import FermionOperator

G = FermionOperator("0^ 2") + FermionOperator("2^ 0")  # hopping of 0 up and 1 up
U += gates.GenericFermionicOperation(G, "f")
# the same without openfermion: [coefficient, [created modes, annihilated modes]]
U += gates.GenericFermionicOperation([[1.0, [0, 2]], [1.0, [2, 0]]], "f")
```

**Controlled gates**

`control=` and `anti_control=` (or `U.add_controls` on a circuit) make a gate act only if those modes are occupied or empty.
They take the indices of the gate: spatial orbitals (doubly occupied or empty) for `UR`, `UC`, `PairFSwap` and `Givens`, spin orbitals for the others. Not on `tcc`.

```python
U += gates.UR(1, 2, "g", control=0, anti_control=3)  # orbital 0 full, 3 empty
U += gates.Phase(2, "h", control=7)  # if 3 down is occupied
```

Orbital rotations can be compiled into Givens-rotation networks (`givens_rotations.py`), following [Kivlichan et al., PRL 2018](https://doi.org/10.1103/PhysRevLett.120.110501).

```python
import sunrise as sun
from sunrise.fermionic_operations import UR, UC

U = sun.FCircuit.from_edges(n_orb=4, edges=[(0, 1), (2, 3)])
U += UR(1, 2, "a") + UC(1, 2, "b")
print(U)
```

<p align="center"><img src="example_circuit.png" width="360" alt="Example circuit"/></p>

*Circuit from the snippet, drawn with [`sunrise.graphical`](../graphical): SPA pair excitations on (0,1) and (2,3), then an orbital rotation `UR(1, 2)` (circles) and a pair excitation `UC(1, 2)` (hexagons).*

**Operators**

`operators.py` builds fermionic operators (OpenFermion `FermionOperator`) on interleaved spin orbitals (`2*i` up, `2*i+1` down):
`sun.creation_op(p)`, `sun.annihilation_op(p)`, `sun.number_op(p)` and the spin operators `sun.operators.sz_op(n)`, `sp_op`, `sm_op`, `s2_op` for `n` orbitals.
`operator_from_integrals(c, h, g)` and `integrals_from_operator(H)` convert between a Hamiltonian and its spin-independent one- and two-body coefficients (OpenFermion ordering); the latter raises if the operator is not spin-adapted, not hermitian, complex or beyond two-body.
`jordan_wigner(H)` maps an operator to qubits (qubit `k` is spin orbital `k`), matching `FCircuit.to_qcircuit()` without a molecule.
`exact_energy(H, n_particles)` gives the exact ground-state energy with `n_particles` particles (PySCF's Davidson solver, or sparse diagonalization if the coefficients of `H` depend on the spin).
A Hamiltonian written this way needs no molecule: `sun.ExpectationValue(U=U, H=H)` takes the orbitals from `H` and the particles from `U.initial_state`, and `sun.Molecule(hamiltonian=H, n_electrons=N)` gives the full molecule toolbox.

```python
mol = sun.Molecule(
    geometry="H 0 0 0\nH 0 0 0.75", basis_set="sto-3g", nature="fermionic"
)
c, h, g = mol.get_integrals(ordering="openfermion")
H = sun.operators.operator_from_integrals(
    c, h, g.elems
)  # or term by term with sun.creation_op
print(sun.operators.exact_energy(H, n_particles=2))
U = mol.make_ansatz("UpCCGSD")
E = sun.ExpectationValue(U=U, H=H)  # no mol
```

**See also:** [Givens rotation example](../../../examples/givens_rotation/givens_rotation.py) · [orbital rotator tests](../../../tests/test_Orbital_Rotator.py)
