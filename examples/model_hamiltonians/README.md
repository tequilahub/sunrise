# Model Hamiltonians

sunrise is not limited to molecules. A Hamiltonian written with creation and annihilation
operators runs in circuits and expectation values directly, without a `Molecule`:

```python
import sunrise as sun
from sunrise.fermionic_operations.gates import UC, UR
from sunrise.fermionic_operations.operators import exact_energy

a, c, n = sun.annihilation_op, sun.creation_op, sun.number_op

# 1. Hamiltonian: any sum of products of a, c and n (spin orbital 2i: orbital i up, 2i+1: down)
H = n(2) + n(3) - 0.5 * (c(0) * a(2) + c(2) * a(0) + c(1) * a(3) + c(3) * a(1))
H += 2.0 * n(0) * n(1) + 2.0 * n(2) * n(3)

# 2. circuit: a start state (all spin-up orbitals first, then spin down) and gates
circuit = sun.FCircuit(initial_state="1*|1010>")  # both electrons in orbital 0
circuit += UC(0, 1, "y") + UR(0, 1, "x")  # move the pair, move one electron

# 3. expectation value, minimized over the gate angles, and the exact answer
E = sun.ExpectationValue(U=circuit, H=H)
result = sun.minimize(E)
print(result.energy, exact_energy(H, n_particles=2))
```

Spin orbital `2i` is orbital `i` with spin up, `2i+1` with spin down. Initial states of circuits
list all spin-up orbitals first, then all spin-down ones (`"1*|1010>"`: orbital 0 holds one
electron of each spin).

## `double_well.py`

One electron hopping between two sites; a single orbital rotation reaches the exact ground state.

![double well](double_well.svg)

```
energy  circuit -0.780776   exact -0.780776
```

## `hubbard.py`

Fermi-Hubbard chain of 6 sites (open boundaries, U/t = 4, half filling). The repulsion
suppresses doubly occupied sites.

![Hubbard chain](hubbard.svg)

```
energy            circuit -2.94525   exact -3.09257
double occupancy  circuit 0.091   uncorrelated 0.250
```

## `pairing.py`

Reduced BCS (Richardson) pairing model with 8 equally spaced levels (g/d = 0.5, half filling).
The pairing interaction spreads the pairs over the levels around the Fermi level:

![pairing model](pairing.svg)

```
energy  circuit 8.889175   exact 8.889170
pairs per level  0.974 0.958 0.922 0.814 0.186 0.078 0.042 0.026
```

Each script runs in under a minute on a laptop.
