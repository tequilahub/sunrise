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

Controls: `control=` of every gate (or `add_controls` on a whole circuit) turns each gate $e^{-i\frac{\theta}{2} G}$ into $e^{-i\frac{\theta}{2} P G}$, with $P$ the product of $n_c$ for the occupied controls and $1 - n_c$ for the empty ones (`anti_control`).
Controls use the indices of the gate: spin orbitals for gates on spin orbitals (`FermionicExcitation`, `UX`, `Phase`, `FSwap`, `GenericFermionicOperation`, and `add_controls`), spatial orbitals for gates on spatial orbitals (`UR`, `UC`, `PairFSwap`, `Givens`), which then must be doubly occupied (or empty).
The controlled gates are `GenericFermionicOperation`s: every fermionic backend but `tcc` runs them, with gradients. A gate may not act on its own control.
In drawings a controlled gate keeps its usual shapes, joined by a line to its controls: in the spin view a dot for an occupied spin orbital and an open circle for an empty one. In the orbital view a control on one spin is a half dot, the top half for spin up and the bottom half for spin down, black for occupied and white for empty: a full black dot is a doubly occupied orbital. A control on the other spin of a target orbital hangs its half dot on the target's shape. The spin view numbers the wires interleaved for every gate.

```python
# if orbital 0 is doubly occupied and orbital 3 empty
V = gates.UR(1, 2, "g", control=0, anti_control=3)
# if spin orbital 7 (orbital 3 down) is occupied
V += gates.Phase(2, "h", control=7)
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

**See also:** [Givens rotation example](../../../examples/givens_rotation/givens_rotation.py) · [orbital rotator tests](../../../tests/test_Orbital_Rotator.py)
