# Model Hamiltonians

sunrise is not limited to molecules: any particle- and spin-conserving fermionic Hamiltonian,
given as one- and two-body integrals, can be used with every nature, ansatz and backend, without
a geometry or basis set:

```python
mol = sun.Molecule(
    one_body_integrals=h, two_body_integrals=g, ordering="chem", n_electrons=N
)
```

The two scripts demonstrate this interface on two textbook models; they are not benchmarks of
the circuits. Each runs in about 15 seconds on a laptop.

`hubbard.py`: Fermi-Hubbard chain of 6 sites (open boundaries, U/t = 4, half filling) as a
fermionic molecule, SPA with orbital optimization. The repulsion suppresses doubly occupied sites.
The script also writes the Hamiltonian and the double occupancy with creation and annihilation
operators (`openfermion.fermi_hubbard`, `FermionOperator`) and evaluates them on the optimized
circuit with `sun.ExpectationValue(U=..., H=operator, mol=...)`; the energies agree:

```
6-site Hubbard chain, U/t = 4, half filling, 12 spin orbitals
energy        SPA -2.87693   exact -3.09257   Hartree-Fock -0.98792
correlation energy recovered by SPA: 90%
energy from the operator Hamiltonian -2.87693
double occupancy per site   SPA 0.098   exact 0.090   uncorrelated 0.250
```

`pairing.py`: reduced BCS (Richardson) pairing model with 8 equally spaced levels (g/d = 0.5,
half filling) as a hybrid molecule with all orbitals bosonic, UpCCGD with tequila. The pairing
interaction spreads the pairs over the levels around the Fermi level:

```
pairing model, 8 levels, g/d = 0.5, 4 pairs: 8 qubits (16 with Jordan-Wigner)
energy        UpCCGD 8.889175   exact 8.889170   lowest levels filled 10.000000
pairs per level  UpCCGD 0.974 0.958 0.922 0.814 0.186 0.078 0.042 0.026
                 exact  0.974 0.958 0.922 0.814 0.186 0.078 0.042 0.026
                 g = 0  1.000 1.000 1.000 1.000 0.000 0.000 0.000 0.000
```

`pairing.py` diagonalizes the Hamiltonian in the space of pair configurations itself, to get
the exact pair occupations; its energy agrees with `mol.compute_energy("fci")`.
