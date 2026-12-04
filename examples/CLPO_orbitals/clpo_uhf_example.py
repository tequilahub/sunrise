import numpy
from pyscf import scf

import sunrise as sun
from sunrise.orbital_transformations.CLPO import (
    generate_CLPO_molecule_edges,
    generate_HAO_molecule,
)

# Sunrise molecules are closed shell, so the OH radical (9 electrons) is described with the geometry and the basis of
# a sunrise molecule, and the open-shell UHF calculation is done with PySCF on the same atomic orbitals.
mol = sun.Molecule(
    geometry="O 0. 0. 0. \n H 0. 0. 0.97", basis_set="6-31g", backend="pyscf", charge=-1
)
pfmol = sun.MoleculeToPyscf(mol)
pfmol.charge, pfmol.spin = 0, 1
pfmol.build()
uhf = scf.UHF(pfmol).run()
print("<S^2> of the UHF reference: ", uhf.spin_square()[0])

# UHF gives different alpha and beta orbitals, but a sunrise molecule holds a single set of orbitals.
# Without spin_average=True a NotImplementedError is raised.
try:
    generate_CLPO_molecule_edges(mol, pyscf_object=uhf)
except NotImplementedError as e:
    print("Without spin_average: ", e)

# With spin_average=True the CLPOs are built from the spin-averaged density (alpha + beta)/2.
# The singly occupied orbital has an occupation of 1 there, exactly at the limit between lone pair and empty orbital,
# so JANPA warns about it: the edges of the radical orbital should be taken with care.
clpo_mol, edges = generate_CLPO_molecule_edges(mol, pyscf_object=uhf, spin_average=True)
print("OH Edges ", edges)
sun.plot_MO(clpo_mol, filename="OH_UHF_CLPO")

# The orbitals are orthonormal in the atomic orbital basis of the molecule
c = clpo_mol.integral_manager.orbital_coefficients
s = clpo_mol.integral_manager.overlap_integrals
print("Orthonormal: ", numpy.allclose(c.T @ s @ c, numpy.eye(c.shape[1])))

# The same for the hybrid atomic orbitals
hao_mol = generate_HAO_molecule(mol, pyscf_object=uhf, spin_average=True)
sun.plot_MO(hao_mol, filename="OH_UHF_HAO")
