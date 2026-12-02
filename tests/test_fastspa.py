import pytest
import tequila as tq
from numpy import isclose

import sunrise as sun
from sunrise.valence_bond.fastspa.spa_classical_solver import spa_energy_for_graph


@pytest.mark.parametrize(
    "geom",
    [
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
        "O 0.00000 0.00000 0.11779\nH 0.00000 0.75545 -0.47116\nH 0.00000 -0.75545 -0.47116",
    ],
)
@pytest.mark.parametrize("nature", ["qubit", "hybrid"])
def test_fast_spa_opt(geom, nature):
    tqmol = sun.Molecule(geometry=geom, basis_set="sto-3g", units="a", backend="pyscf")
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", units="a", nature=nature, backend="pyscf"
    )

    tqmol, tqedges = sun.CLPO.generate_CLPO_molecule_edges(mol=tqmol)
    snmol, snedges = sun.CLPO.generate_CLPO_molecule_edges(mol=snmol)

    tqU = tqmol.make_ansatz("SPA", edges=tqedges) + tqmol.UC(1, 2, "a")
    snU = snmol.make_ansatz("SPA", edges=snedges) + snmol.UC(1, 2, "a")

    tqres = tq.minimize(
        tq.ExpectationValue(H=tqmol.make_hamiltonian(), U=tqU), silent=True
    )
    snres = sun.minimize(
        sun.SPAFP.decompose(H=snmol.make_hamiltonian(), U=snU, grouping=4),
        silent=True,
        gradient="2-point",
        method_options={"finite_diff_rel_step": 1.0e-4},
    )

    assert isclose(tqres.energy, snres.energy)


@pytest.mark.parametrize(
    "geom",
    [
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
        "O 0.00000 0.00000 0.11779\nH 0.00000 0.75545 -0.47116\nH 0.00000 -0.75545 -0.47116",
    ],
)
@pytest.mark.parametrize("nature", ["qubit", "hybrid"])
def test_fast_spa_opt_orb(geom, nature):
    tqmol = sun.Molecule(geometry=geom, basis_set="sto-3g", units="a", backend="pyscf")
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", units="a", nature=nature, backend="pyscf"
    )

    tqmol, tqedges = sun.CLPO.generate_CLPO_molecule_edges(mol=tqmol)
    snmol, snedges = sun.CLPO.generate_CLPO_molecule_edges(mol=snmol)

    tqopt = sun.optimize_orbitals(
        molecule=tqmol,
        circuit=tqmol.make_ansatz("HCB-SPA", edges=tqedges),
        silent=True,
        use_hcb=True,
    )
    snopt = sun.SPAFP.run_spa(
        mol=snmol, edges=snedges, silent=True, initial_guess=False, grouping=4
    )

    assert isclose(tqopt.energy, snopt.energy)


def test_run_spa_cholesky():
    # with Cholesky vectors the orbitals are optimized without four-index tensors
    geom = "H 0 0 0\nH 0 0 1.5\nH 0 0 3.0\nH 0 0 4.5\nH 0 0 6.0\nH 0 0 7.5"
    edges = [(0, 1), (2, 3), (4, 5)]
    exact = sun.Molecule(geometry=geom, basis_set="sto-3g", backend="pyscf")
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", backend="pyscf", cholesky_tolerance=1e-10
    )
    reference = sun.SPAFP.run_spa(mol=exact, edges=edges)
    opt = sun.SPAFP.run_spa(mol=mol, edges=edges)
    assert isclose(opt.energy, reference.energy, atol=1e-6)
    # the returned molecule and angles give the returned energy
    theta = list(opt.variables.values())
    energy = spa_energy_for_graph(opt.molecule, edges, theta)
    assert isclose(energy, opt.energy, atol=1e-8)
