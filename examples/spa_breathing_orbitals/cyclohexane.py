"""SPA with breathing orbitals for cyclohexane (chair) in cc-pVTZ.

CLPO orbitals give the edges (C-C and C-H bonds) and the start orbitals; the angles and the
orbital rotations then follow from read-outs, without simulating a circuit. With 348 basis
functions the molecule stores its integrals as Cholesky vectors, which the method uses directly.
The run takes about 13 minutes and 13 GB of memory (75 steps, -234.210299 -> -234.560252).
Use basis_set="cc-pvdz" (about 30 s, 2 GB) or "sto-3g" (a few seconds) for a quick run.
"""

import sunrise as sun

geometry = """
C +0.000 -1.459 +0.229
C -1.264 +0.730 +0.229
C +1.264 +0.730 +0.229
C +0.000 +1.459 -0.229
C -1.264 -0.730 -0.229
C +1.264 -0.730 -0.229
H +0.000 -1.522 +1.325
H -1.319 +0.761 +1.325
H +1.319 +0.761 +1.325
H +0.000 +1.522 -1.325
H -1.319 -0.761 -1.325
H +1.319 -0.761 -1.325
H +0.000 -2.493 -0.140
H -2.159 +1.246 -0.140
H +2.159 +1.246 -0.140
H +0.000 +2.493 +0.140
H -2.159 -1.246 +0.140
H +2.159 -1.246 +0.140
"""
mol = sun.Molecule(
    geometry=geometry, basis_set="cc-pvtz", backend="pyscf", units="angstrom"
)
mol, edges = sun.CLPO.generate_CLPO_molecule_edges(mol)

res = sun.spa_breathing_orbitals(mol, edges, verbose=True)
print(f"SPA in CLPO orbitals:      {res.energy_start:.6f}")
print(
    f"SPA in breathing orbitals: {res.energy:.6f} ({res.steps} steps, {res.time:.0f} s)"
)

# the optimized orbitals and angles define an SPA circuit for further use, e.g.
# U = res.molecule.make_ansatz(name="SPA", edges=edges) with variables=res.variables
