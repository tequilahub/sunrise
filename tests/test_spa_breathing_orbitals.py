import pytest
from numpy import isclose

import sunrise as sun

CYCLOHEXANE = """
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


@pytest.mark.parametrize("nature", ["qubit", "fermionic"])
def test_spa_breathing_orbitals_circuit(nature):
    # the read-out energies are those of the SPA circuit, before and after the orbitals breathe
    geom = "O 0.00000 0.00000 0.11779\nH 0.00000 0.75545 -0.47116\nH 0.00000 -0.75545 -0.47116"
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", backend="pyscf", units="a", nature=nature
    )
    mol, edges = sun.CLPO.generate_CLPO_molecule_edges(mol)

    start = sun.spa_breathing_orbitals(mol, edges, max_steps=0)
    res = sun.spa_breathing_orbitals(mol, edges)
    assert res.energy < res.energy_start
    assert isclose(start.energy, res.energy_start)

    for r, m in [(start, mol), (res, res.molecule)]:
        U = m.make_ansatz(name="SPA", edges=edges)
        E = sun.simulate(sun.ExpectationValue(U=U, mol=m), variables=r.variables)
        assert isclose(E, r.energy)


def test_spa_breathing_orbitals_cyclohexane():
    mol = sun.Molecule(
        geometry=CYCLOHEXANE, basis_set="sto-3g", backend="pyscf", units="angstrom"
    )
    mol, edges = sun.CLPO.generate_CLPO_molecule_edges(mol)
    res = sun.spa_breathing_orbitals(mol, edges)
    assert res.slope < 1e-5
    assert res.energy < res.energy_start
    assert isclose(res.energy, -231.742409, atol=1e-5)


def test_spa_breathing_orbitals_edges():
    mol = sun.Molecule(geometry="H 0 0 0\nH 0 0 0.75", basis_set="sto-3g")
    with pytest.raises(ValueError):
        sun.spa_breathing_orbitals(mol, [(0, 1), (0,)])  # 4 electrons on 2


def test_spa_breathing_orbitals_cholesky():
    # stored Cholesky vectors (used for large molecules) give the result of the exact integrals
    geom = "O 0.00000 0.00000 0.11779\nH 0.00000 0.75545 -0.47116\nH 0.00000 -0.75545 -0.47116"
    res = []
    for tolerance in [False, 1e-10]:
        mol = sun.Molecule(
            geometry=geom,
            basis_set="6-31g",
            backend="pyscf",
            units="a",
            cholesky_tolerance=tolerance,
        )
        mol, edges = sun.CLPO.generate_CLPO_molecule_edges(mol)
        res.append(sun.spa_breathing_orbitals(mol, edges))
    assert isclose(res[0].energy_start, res[1].energy_start, atol=1e-7)
    assert isclose(res[0].energy, res[1].energy, atol=1e-6)
