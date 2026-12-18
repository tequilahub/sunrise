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
circuit += UC(0, 1, "y") + UR(0, 1, "x")  # pair hopping, then hopping

# 3. expectation value, minimized over the gate angles, and the exact answer
E = sun.ExpectationValue(U=circuit, H=H)
result = sun.minimize(E)
print(result.energy, exact_energy(H, n_particles=2))
```

Spin orbital `2i` is orbital `i` with spin up, `2i+1` with spin down. Initial states of circuits
list all spin-up orbitals first, then all spin-down ones (`"1*|1010>"`: orbital 0 holds one
electron of each spin).

The gates are exponentials of fermionic operators, with the gate variable $\theta$ as angle:

| gate | what it does | unitary |
|---|---|---|
| `UR(i, j, θ)` | hopping: moves one particle between orbitals `i` and `j`, alike for both spins (a Givens rotation per spin) | $\exp\big(\tfrac{\theta}{2}\sum_\sigma (a^\dagger_{j\sigma} a_{i\sigma} - a^\dagger_{i\sigma} a_{j\sigma})\big)$ |
| `UC(i, j, θ)` | pair hopping: moves a spin-up, spin-down pair from orbital `i` to `j` | $\exp\big(\tfrac{\theta}{2}(a^\dagger_{j\uparrow} a^\dagger_{j\downarrow} a_{i\downarrow} a_{i\uparrow} - \mathrm{h.c.})\big)$ |
| `FermionicExcitation([(p, q), ...], θ)` | any excitation between spin orbitals, `p` to `q` | $\exp\big(\tfrac{\theta}{2}(\prod_k a^\dagger_{q_k} a_{p_k} - \mathrm{h.c.})\big)$ |

All of them are in `sunrise.fermionic_operations.gates`.

The circuits are simulated as fermionic circuits, without any qubits. The same expectation value
also runs on a qubit simulator, which maps the circuit and `H` to qubits with the Jordan-Wigner
encoding: `sun.minimize(E, backend="qulacs")`, or with `samples=...` and a noise model for
measurements on a noisy device. The qubit circuit and qubit Hamiltonian themselves (qubit `k` is
spin orbital `k`) are

```python
import tequila as tq

Q = circuit.to_qcircuit()  # tequila QCircuit
H_qubits = sun.operators.jordan_wigner(H)  # tequila QubitHamiltonian
E_qubits = tq.ExpectationValue(U=Q, H=H_qubits)  # same value as E
```

## `double_well.py`

One electron hopping between two sites; a single hopping gate reaches the exact ground state.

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
