# Model Hamiltonians

sunrise is not limited to molecules. A Hamiltonian written with creation and annihilation
operators runs in circuits and expectation values directly, without a `Molecule`:

```python
a, c, n = sun.annihilation_op, sun.creation_op, sun.number_op
H = ...  # any sum of products of a, c and n
E = sun.ExpectationValue(U=circuit, H=H)
result = sun.minimize(E)
exact = fci_energy(H, n_electrons=N)  # from sunrise.fermionic_operations.operators
```

Spin orbital `2i` is orbital `i` with spin up, `2i+1` with spin down. Initial states of circuits
list all spin-up orbitals first, then all spin-down ones (`"1*|1000>"`: one spin-up electron in
orbital 0 of two).

`double_well.py`: one electron hopping between two sites; a single orbital rotation reaches the
exact ground state.

```
energy  circuit -0.780776   exact -0.780776
```

`hubbard.py`: Fermi-Hubbard chain of 6 sites (open boundaries, U/t = 4, half filling). The
repulsion suppresses doubly occupied sites.

```
energy            circuit -2.94525   exact -3.09257
double occupancy  circuit 0.091   uncorrelated 0.250
```

`pairing.py`: reduced BCS (Richardson) pairing model with 8 equally spaced levels (g/d = 0.5,
half filling). The pairing interaction spreads the pairs over the levels around the Fermi level:

```
energy  circuit 8.889175   exact 8.889170
pairs per level  0.974 0.958 0.922 0.814 0.186 0.078 0.042 0.026
```

Each script runs in under a minute on a laptop.
