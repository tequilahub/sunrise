"""Compute the same molecule with every installed quantum chemistry backend."""

import sunrise as sun
from sunrise.molecules.qubit_base import INSTALLED_QCHEMISTRY_BACKENDS

geometry = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.6"

for backend in ["pyscf", "psi4", "nwchem"]:
    # NWChem is a program: conda install -c conda-forge "nwchem=*=*mpi_ts*"
    if backend not in INSTALLED_QCHEMISTRY_BACKENDS:
        print(f"{backend} is not installed")
        continue
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend=backend)

    # classical methods of the backend (FCI with NWChem integrals is computed by PySCF)
    for method in ["hf", "mp2", "ccsd(t)", "fci"]:
        print(f"{backend:7} {method:8} {mol.compute_energy(method):.6f}")

    # the rest of sunrise does not depend on the backend: SPA on the bond orbitals
    mol, edges = mol.use_CLPO_orbitals_and_edges()
    _, energy = sun.SPAFP.spa_solve_graph(mol, edges)
    print(f"{backend:7} {'SPA':8} {energy:.6f}")
