# molecules – the `Molecule` object

Entry point of sunrise. `sun.Molecule(...)` returns a molecule holding the integrals and orbitals; its **nature** decides how circuits are represented:

| `nature` | base class | circuits are |
|---|---|---|
| `"qubit"` (default) | `qubit_base` | tequila qubit circuits (JW, BK, … encodings) |
| `"fermionic"` / `"f"` | `fermionic_base` | `FCircuit` fermionic gates |
| `"hybrid"` / `"h"` | `hybrid_base` | mixed: some orbitals as hard-core bosons, others as fermions (`select=`), see [del Arco Santos et al., QST 2025](https://doi.org/10.1088/2058-9565/adbdee) |

<p align="center"><img src="hybrid_circuit.png" width="520" alt="Hybrid circuit"/></p>

*A hybrid circuit drawn with [`sunrise.graphical`](../graphical): red wires (0, 3) are bosonic (paired) orbitals, black wires (1, 2) are fermionic.*

Integrals come from [PySCF](https://pyscf.org/), [Psi4](https://psicode.org/), [NWChem](https://nwchemgit.github.io/) or [MADNESS](https://github.com/m-a-d-n-e-s-s/madness) (PNO-based basis-set-free orbitals, [Kottmann et al., JPCL 2021](https://doi.org/10.1021/acs.jpclett.0c03410)).

The geometry is given in xyz format (`"O 0 0 0\nH 0 0 0.96\n..."`, or an `.xyz` file) or as a Z-matrix: each row is an element followed by pairs of (earlier atom, value), counted from 1, giving the bond length, then the angle, then the dihedral (lengths in `units`, angles in degrees):

```python
geometry = "O\nO 1 1.45\nH 1 0.97 2 100.0\nH 2 0.97 1 100.0 3 120.0"  # H2O2
```

A file ending in `.zmat` holding only these rows works as well. `mol.get_zmatrix()` returns the geometry as a Z-matrix, `mol.get_xyz()` in Cartesian coordinates.

Above 2 GB of two-body integrals, PySCF and Psi4 store Cholesky vectors instead (tolerance 1e-8); `cholesky_tolerance=False` keeps the exact ones.

Any fermionic Hamiltonian can be given by its integrals instead, e.g. a Hubbard chain or a nuclear pairing model.
No geometry is needed then, but `n_electrons` is; features that need atoms (`plot_MO`, `MoleculeToPyscf`, core orbitals, Psi4 and PySCF methods other than FCI) raise an error.
Given integrals keep all their orbitals: no core is frozen automatically (freeze orbitals with `frozen_orbitals=[...]`, or pass `frozen_core=True` together with a geometry).
With a geometry as well, the atoms set the number of electrons unless `n_electrons` is given. An error is raised if the electrons do not fit into the orbitals of the integrals, or if the integrals have more orbitals than the geometry has basis functions in `basis_set`.

```python
import numpy

h = numpy.diag([-1.0] * 3, 1) + numpy.diag([-1.0] * 3, -1)  # hopping t=1 on 4 sites
g = numpy.zeros((4, 4, 4, 4))
for i in range(4):
    g[i, i, i, i] = 4.0  # on-site U=4, (pq|rs) ordering
mol = sun.Molecule(
    one_body_integrals=h, two_body_integrals=g, n_electrons=4, ordering="chem"
)
```

A Hamiltonian can also be given with creation and annihilation operators (`sun.creation_op`, `sun.annihilation_op`, see [operators](../fermionic_operations)) in interleaved spin orbitals (`2*i` up, `2*i+1` down).
It is converted to spatial integrals and a constant; an error is raised if it has no such form (not spin-adapted, not hermitian, complex, or beyond two-body particle-conserving terms).

Here the H2 Hamiltonian is built term by term from its integrals (`sun.operators.operator_from_integrals` does the same):

```python
import itertools

h2 = sun.Molecule(geometry="H 0 0 0\nH 0 0 0.75", basis_set="sto-3g")
c, h, g = h2.get_integrals(ordering="openfermion")
a, ad = sun.annihilation_op, sun.creation_op
n = h2.n_orbitals
H = c
for p, q, s in itertools.product(range(n), range(n), range(2)):
    H += ad(2 * p + s, h[p, q]) * a(2 * q + s)
for p, q, r, t, s, u in itertools.product(*[range(n)] * 4, range(2), range(2)):
    H += (
        ad(2 * p + s, 0.5 * g.elems[p, q, r, t])
        * ad(2 * q + u)
        * a(2 * r + u)
        * a(2 * t + s)
    )
mol = sun.Molecule(hamiltonian=H, n_electrons=2)
```

Useful methods: `make_ansatz("SPA", edges=...)`, `make_hamiltonian()`, `compute_energy("fci")`, `use_native_orbitals()`, `use_CLPO_orbitals_and_edges()`, `save()`.

```python
import sunrise as sun

mol = sun.Molecule(
    geometry="H 0 0 0\nLi 0 0 1.5", basis_set="sto-3g", nature="h", select="BBFBF"
)
U = mol.make_ansatz("SPA", edges=[(0, 1)])
mol.save("lih.h5")
mol2 = sun.load_molecule("lih.h5")
```

The qubit nature is the quantum chemistry module formerly in tequila (`tequila.quantumchemistry`), also available as `sun.chemistry`.
A hybrid molecule can also be created with `HyMolecule(geometry=..., basis_set=..., select={2: "F", 4: "F"})` (unlisted orbitals are bosonic).
Its circuits can be built gate by gate with `mol.UR`, `mol.UC` and `mol.make_excitation_gate`, which follow the encoding of each orbital.
`mol.compute_rdms(U, variables)` gives the spin-free RDMs, `spin_free=False` the ones in spin orbitals, as for the qubit molecules.

Converters: `MoleculeFromPyscf`, `MoleculeToPyscf`, `MoleculeFromOpenFermion`, `MoleculeFromSunrise`.

## NWChem

[NWChem](https://nwchemgit.github.io/) is a program, not a Python package, and is not installed with sunrise. Install it from conda-forge into the environment of sunrise and it is found automatically (the `mpi_ts` builds run without `mpirun`); any other installation is found if `nwchem` is in the `PATH`:
```bash
conda install -c conda-forge "nwchem=*=*mpi_ts*"
```

Choose it with `backend="nwchem"`:
```python
mol = sun.Molecule(geometry="Li 0 0 0\nH 0 0 1.6", basis_set="sto-3g", backend="nwchem")
print(mol.compute_energy("ccsd(t)"))
```

`compute_energy` gives its MP2 to MP4, CISD, CISDT, CCSD, CCSD(T) and CCSDT energies; FCI is computed from the NWChem integrals, as NWChem has no module for it (only workarounds for few orbitals, e.g. through MCSCF). The exact integrals are always computed, Cholesky vectors are stored only with `cholesky_tolerance`.

**See also:** [hybrid example](../../../examples/hybrid_molecule/README_example.py) · [backends example](../../../examples/chemistry_backends/compare_backends.py) · [tests](../../../tests/test_chemistry.py), [hybrid tests](../../../tests/test_hybrid_molecule.py)
