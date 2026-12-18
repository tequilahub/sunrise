"""
Geometry optimization with geomeTRIC on refined MRA orbitals, as examples/gradient/Geom_optimizer.py of FrayedEnds,
with the sunrise interface.

energy_and_gradient(pyscf_mol):
    1. sun.Molecule(backend="frayedends", n_pno=...): HF orbitals + PNOs as MRA functions
    2. refine_orbitals(solver="fci"): FCI <-> orbital refinement until the energy is converged
    3. the gradient dE/dR with frayedends directly (Hellmann-Feynman: orbitals and FCI are variational)
It is wrapped as a pyscf method, so geomeTRIC (through pyscf) can optimize the geometry.

Run: python geom_optimizer.py (needs pyscf, geomeTRIC and frayedends)
"""

from time import time

import frayedends as fe
import numpy
from pyscf import gto
from pyscf.geomopt import as_pyscf_method, geometric_solver

import sunrise as sun
from sunrise.molecules.qubit_base.frayed_solvers import fci_solver
from sunrise.molecules.qubit_base.frayedends_interface import mra_from_bytes

WORLD = {
    "L": 50.0,
    "k": 7,
    "thresh": 1.0e-6,
}  # the same for the molecules and the MadWorld of this process

# the MRA functions of the molecules are rebuilt in this world (same parameters), for the gradient
world = fe.MadWorld(ndims=3, **WORLD)


def energy_and_gradient(pyscf_mol, n_pno=1, maxiter=30, econv=1.0e-6):
    start = time()
    geometry = pyscf_mol.tostring()  # angstrom
    mol = sun.Molecule(geometry=geometry, backend="frayedends", n_pno=n_pno, **WORLD)
    refined = mol.refine_orbitals(
        solver="fci", maxiter=maxiter, econv=econv, refinement_kwargs={"maxiter": 1}
    )
    energy, rdm1, _ = fci_solver(refined)

    # refined: the MRA functions are the orbitals
    orbitals = mra_from_bytes(refined.mra_orbitals)
    core = [
        orbitals[i]
        for i in refined.integral_manager.active_space.frozen_reference_orbitals
    ]
    active = [orbitals[o.idx_total] for o in refined.integral_manager.active_orbitals]
    molgeom = fe.MolecularGeometry(geometry=geometry, units="angstrom", silent=True)
    gradient = numpy.array(molgeom.compute_dR_dE(world, rdm1, active, core))
    print(f"energy {energy:+2.7f}, total time {time() - start:.1f} s")
    return energy, gradient  # Hartree, Hartree/bohr as pyscf expects


if __name__ == "__main__":
    start = time()
    pyscf_mol = gto.M(
        atom="H 0.0 0.0 -2.5\nH 0.0 0.0 2.5", unit="bohr"
    )  # initial guess
    method = as_pyscf_method(pyscf_mol, energy_and_gradient)
    new_mol = geometric_solver.optimize(method)
    print("New geometry (bohr)")
    print(new_mol.atom_coords())
    print("New geometry (angstrom)")
    print(new_mol.tostring())
    print(f"Geometry optimization time: {time() - start:.1f} s")

    fe.cleanup(globals())
