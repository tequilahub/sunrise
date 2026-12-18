"""
State averaged excited states with DMRG and orbital refinement, as examples/excited_states/h2_mra_dmrg.py of FrayedEnds,
with the sunrise interface.

1. HF orbitals of a gaussian basis (pyscf here, backend="nwchem" works the same) are projected on the MRA (madness) AOs
2. state_average_refinement alternates, in the frayedends worker,
    - a block2 DMRG of n_roots states -> state averaged rdms
    - a refinement of the MRA orbitals with these rdms
   until the state averaged energy changes less than econv

Run: python h2_mra_dmrg.py (needs pyscf, frayedends and block2)
"""

import numpy

import sunrise as sun

GEOMETRY = "H 0.0 0.0 1.0\nH 0.0 0.0 -1.0"
N_ROOTS = 3  # ground state, 1. and 2. excited state

gaussian = sun.Molecule(geometry=GEOMETRY, basis_set="6-31g", backend="pyscf")
mol = sun.Molecule(
    geometry=GEOMETRY,
    basis_set="6-31g",
    backend="frayedends",
    L=50.0,  # size of the simulation box
    k=7,  # order of the wavelets
    thresh=1.0e-4,  # numerical precision of the MRA functions
).transform_orbitals(source=gaussian)

refined, energies = mol.state_average_refinement(
    n_roots=N_ROOTS,
    solver="dmrg",
    solver_kwargs={"bond_dim": 100, "n_sweeps": 10, "n_threads": 4},
    refinement_kwargs={"opt_thresh": 1.0e-3, "occ_thresh": 1.0e-3},
    maxiter=10,
    econv=1.0e-4,
)

# energies: one row per iteration, one column per root
print(f"{'iter':<6}" + "".join(f"{f'E_{k}':<14}" for k in range(N_ROOTS)) + "E_SA")
for i, row in enumerate(energies):
    print(f"{i:<6}" + "".join(f"{e:<14.8f}" for e in row) + f"{numpy.mean(row):.8f}")

refined.save("h2_mra_dmrg.h5")  # sun.load_molecule("h2_mra_dmrg.h5") to continue
