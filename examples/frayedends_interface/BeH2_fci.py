"""
FCI orbital refinement of BeH2 MRA-PNOs and the nuclear gradient, as examples/gradient/BeH2_fci.py of FrayedEnds,
with the sunrise interface.

1. sun.Molecule(backend="frayedends", n_pno=2): occupied HF orbitals + 2 PNOs as MRA functions, Be 1s frozen core
2. refine_orbitals(solver="fci"): FCI <-> refinement of the active orbitals until the energy is converged
3. the gradient dE/dR (Hellmann-Feynman, valid for converged orbitals and FCI) with frayedends directly, on the
   refined MRA orbitals of the molecule

Run: python BeH2_fci.py (needs pyscf and frayedends)
"""

import frayedends as fe
import numpy

import sunrise as sun
from sunrise.molecules.qubit_base.frayed_solvers import fci_solver
from sunrise.molecules.qubit_base.frayedends_interface import mra_from_bytes

BOHR = 0.52917721092  # angstrom
WORLD = {
    "L": 50.0,
    "k": 7,
    "thresh": 1.0e-6,
}  # the same for the molecules and the MadWorld of this process

# the MRA functions of the molecules are rebuilt in this world (same parameters), for the gradient
world = fe.MadWorld(ndims=3, **WORLD)


def nuclear_gradient(mol, rdm1):
    """dE/dR in Hartree/bohr, one row per atom, from the MRA orbitals of mol (refined: MRA functions = orbitals)"""
    orbitals = mra_from_bytes(mol.mra_orbitals)
    core = [
        orbitals[i] for i in mol.integral_manager.active_space.frozen_reference_orbitals
    ]
    active = [orbitals[o.idx_total] for o in mol.integral_manager.active_orbitals]
    molgeom = fe.MolecularGeometry(
        geometry=mol.parameters.get_geometry_string(), units="angstrom", silent=True
    )
    return numpy.array(molgeom.compute_dR_dE(world, rdm1, active, core))


distances = [1.5 + 1.5 * i for i in range(2)]  # Be-H in bohr
energies, gradients = [], []
for distance in distances:
    d = distance * BOHR
    geometry = f"H 0.0 0.0 {-d}\nBe 0.0 0.0 0.0\nH 0.0 0.0 {d}"
    mol = sun.Molecule(geometry=geometry, backend="frayedends", n_pno=2, **WORLD)
    refined = mol.refine_orbitals(
        solver="fci",
        maxiter=5,
        econv=1.0e-6,
        refinement_kwargs={"maxiter": 1, "opt_thresh": 1.0e-4, "occ_thresh": 1.0e-4},
    )
    energy, rdm1, _ = fci_solver(refined)
    gradient = nuclear_gradient(refined, rdm1)
    print(
        f"distance {distance} bohr: energy {energy:+2.7f}\ngradient (Hartree/bohr)\n{gradient}"
    )
    energies.append(energy)
    gradients.append(
        gradient[2, 2] - gradient[0, 2]
    )  # d/dz of the right minus the left H

print("distance_list =", distances)
print("Energy_list =", energies)
print("Gradient_list =", gradients)

fe.cleanup(globals())
