# molecules – the `Molecule` object

Entry point of sunrise. `sun.Molecule(...)` returns a molecule holding the integrals and orbitals; its **nature** decides how circuits are represented:

| `nature` | base class | circuits are |
|---|---|---|
| `"qubit"` (default) | `qubit_base` | tequila qubit circuits (JW, BK, … encodings) |
| `"fermionic"` / `"f"` | `fermionic_base` | `FCircuit` fermionic gates |
| `"hybrid"` / `"h"` | `hybrid_base` | mixed: some orbitals as hard-core bosons, others as fermions (`select=`), see [del Arco Santos et al., QST 2025](https://doi.org/10.1088/2058-9565/adbdee) |

<p align="center"><img src="hybrid_circuit.png" width="520" alt="Hybrid circuit"/></p>

*A hybrid circuit drawn with [`sunrise.graphical`](../graphical): red wires (0, 3) are bosonic (paired) orbitals, black wires (1, 2) are fermionic.*

Integrals come from [PySCF](https://pyscf.org/), [Psi4](https://psicode.org/) or [MADNESS](https://github.com/m-a-d-n-e-s-s/madness) (PNO-based basis-set-free orbitals, [Kottmann et al., JPCL 2021](https://doi.org/10.1021/acs.jpclett.0c03410)).

Large basis sets: the exact two-body integrals take N⁴ × 8 bytes (117 GB for C₆H₁₂/cc-pVTZ). Above 2 GB (about 126 basis functions), PySCF and Psi4 store pivoted Cholesky vectors with tolerance 1e-8 instead and warn (C₆H₁₂/cc-pVDZ: 0.34 instead of 3.4 GB, HF energy off by 1e-7 Ha). Set the accuracy with `cholesky_tolerance=1e-10`, or keep the exact integrals with `cholesky_tolerance=False`.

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

Converters: `MoleculeFromPyscf`, `MoleculeToPyscf`, `MoleculeFromOpenFermion`, `MoleculeFromSunrise`.

**See also:** [hybrid example](../../../examples/hybrid_molecule/README_example.py) · [tests](../../../tests/test_chemistry.py), [hybrid tests](../../../tests/test_hybrid_molecule.py)
