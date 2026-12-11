# fermionic_operations – fermionic circuits

Circuits written directly in terms of **fermionic gates** on spatial/spin orbitals, without fixing a qubit encoding. This keeps circuits compact and lets them run on fermionic simulators (see [`expval`](../expval)).

**Gates**
- `FermionicExcitation` – generic excitation $e^{-i\frac{\theta}{2} G}$ with $G = i(\prod_k a^\dagger_{q_k} a_{p_k} - \mathrm{h.c.})$ for the pairs $(p_k, q_k)$
- `UR(i, j)` – orbital rotation between spatial orbitals *i, j* (a Givens rotation)
- `UC(i, j)` – pair (electron-pair) excitation between *i, j*
- `UX`, `Givens`, `Phase`
- `FSwap(i, j)`, `PairFSwap(i, j)` – fermionic SWAP of two spin orbitals, or of two spatial orbitals with both spins (one gate, drawn as a cross on each orbital, as the qubit SWAP, and as one `FSwap` per spin in the spin view)
- `GenericFermionicOperation(G, theta)` – $e^{-i\frac{\theta}{2} G}$ for a custom openfermion `FermionOperator` $G$ (interleaved spin orbitals: even up, odd down).
  $G$ must be Hermitian, conserve the up and down electrons, and its terms (each with its Hermitian conjugate) must commute.
  Not on `tcc`; gradients of $\theta$ take the shift rule term by term.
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

A custom generator, here the hopping of the up electrons between orbitals 0 and 1:

```python
from openfermion import FermionOperator

G = FermionOperator("0^ 2") + FermionOperator("2^ 0")
U += gates.GenericFermionicOperation(G, "f")  # exp(-i f/2 G)
# the same without openfermion: [coefficient, [created modes, annihilated modes]]
U += gates.GenericFermionicOperation([[1.0, [0, 2]], [1.0, [2, 0]]], "f")
```

**Controlled gates**

`control=` and `anti_control=` (or `U.add_controls` on a circuit) make a gate act only if those modes are occupied or empty: $e^{-i\frac{\theta}{2} G}$ becomes $e^{-i\frac{\theta}{2} P G}$, with $P$ the product of $n_c$ and $1 - n_c$.
Controls take the indices of the gate: spatial orbitals, doubly occupied or empty, for `UR`, `UC`, `PairFSwap` and `Givens`; spin orbitals for the others. Not on `tcc`.

```python
U = gates.UR(1, 2, "a", control=0)  # if orbital 0 is doubly occupied
U += gates.Phase(2, "c", control=7, anti_control=4)  # if 3 down is occupied and 2 up empty
U += gates.UX([(0, 4)], "d", control=1)  # if 0 down is occupied
```

<p align="center"><img src="controlled_circuit.png" width="700" alt="Controlled gates in the orbital and spin view"/></p>

*The [controlled gates example](../../../examples/circuit_visualizer/controlled_gates/controlled_gates.py) in the orbital view (left) and spin view (right). Black is occupied, white empty; in the orbital view a half dot is one spin (top up, bottom down).*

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

**See also:** [Givens rotation example](../../../examples/givens_rotation/givens_rotation.py) · [orbital rotator tests](../../../tests/test_Orbital_Rotator.py)
